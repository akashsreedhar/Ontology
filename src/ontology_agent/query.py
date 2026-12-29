"""Turn a request made in business terms into SQL.

The model never writes SQL here. It names metrics, properties and rules, and
this module works out the tables, joins and definitions from the ontology.

Joins can repeat rows (an order with three items appears three times when it is
joined to its seller). Each metric is therefore reduced to one row per object
and group before it is aggregated, so joins cannot inflate a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .ontology import PLACEHOLDER, Metric, Ontology, Op, Threshold

MAX_ROWS = 50


class QueryError(ValueError):
    """The request does not fit the ontology. The message is written for the model."""


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    property: str
    op: Op = "="
    value: str | int | float


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: list[str] = Field(min_length=1, max_length=5)
    group_by: list[str] = Field(default=[], max_length=3)
    filters: list[Filter] = []
    rules: list[str] = []
    not_rules: list[str] = []
    having: list[Threshold] = []
    sort_by: str | None = None
    order: Literal["desc", "asc"] = "desc"
    limit: int = Field(default=10, ge=1, le=MAX_ROWS)


@dataclass
class Result:
    columns: list[str]
    rows: list[tuple]
    sql: str
    params: list[Any]
    definitions: dict[str, str] = field(default_factory=dict)

    def records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, map(_plain, row))) for row in self.rows]


def _column(ref: str) -> str:
    """'Order.state' as SQL. The object name is quoted because ORDER is a keyword."""
    obj, _, name = ref.partition(".")
    return f'"{obj}".{name}'


def _plain(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


class Compiler:
    def __init__(self, ontology: Ontology):
        self.o = ontology

    # ---- small pieces ----------------------------------------------------

    def _expr(self, obj: str, template: str) -> str:
        """Fill {property} placeholders with that property's SQL, read from the object's alias."""
        return PLACEHOLDER.sub(lambda m: _column(f"{obj}.{m[1]}"), template)

    def _source(self, obj: str) -> str:
        spec = self.o.objects[obj]
        columns = ", ".join(f"{p.expr} AS {name}" for name, p in spec.properties.items())
        return f"(SELECT {columns} FROM ({spec.source_sql.strip()})) AS \"{obj}\""

    def _joins(self, home: str, needed: set[str]) -> str:
        joined, sql = {home}, [f"FROM {self._source(home)}"]
        for target in sorted(needed):
            here = home
            for link, there in self.o.path(home, target):
                if there not in joined:
                    joined.add(there)
                    left, right = _column(f"{here}.{link.via}"), _column(f"{there}.{link.via}")
                    sql.append(f"JOIN {self._source(there)} ON {left} = {right}")
                here = there
        return "\n".join(sql)

    def _rule(self, ref: str, params: list[Any]) -> str:
        rule, obj = self.o.rules[ref], ref.partition(".")[0]
        if rule.expr is not None:
            return f"({self._expr(obj, rule.expr)})"
        key = self.o.objects[obj].key
        inner = Query(metrics=[t.metric for t in rule.all_of], group_by=[f"{obj}.{key}"], having=rule.all_of)
        return f"{_column(f'{obj}.{key}')} IN (SELECT g0 FROM ({self._grouped(inner, params)}))"

    def _filter(self, item: Filter, params: list[Any]) -> str:
        obj, name, prop = self.o.property(item.property)
        value: Any = item.value
        if prop.type in ("integer", "number"):
            try:
                value = float(value)
            except ValueError:
                raise QueryError(f"{item.property} is a number, so '{value}' cannot be compared with it") from None
        elif prop.type in ("date", "timestamp"):
            try:
                value = date.fromisoformat(str(value))
            except ValueError:
                raise QueryError(f"{item.property} needs a date like 2018-01-31, not '{value}'") from None
        elif prop.values and value not in prop.values:
            raise QueryError(f"{item.property} is one of {prop.values}, not '{value}'")
        params.append(value)
        # Compare whole days, so that "= 2018-05-01" matches any time on that day.
        column = _column(item.property)
        if prop.type == "timestamp":
            column = f"CAST({column} AS DATE)"
        return f"{column} {item.op} ?"

    # ---- queries ----------------------------------------------------------

    def _metric(self, metric: Metric, query: Query, params: list[Any]) -> str:
        home = metric.object
        key = self.o.objects[home].key
        groups = [f"{_column(ref)} AS g{i}" for i, ref in enumerate(query.group_by)]

        if metric.agg == "rate":
            measure = f"CASE WHEN {self._rule(metric.numerator, params)} THEN 1.0 ELSE 0.0 END"
        elif metric.expr:
            measure = self._expr(home, metric.expr)
        else:
            measure = "1"

        rules = [*metric.where, *query.rules]
        conditions = [self._rule(ref, params) for ref in rules]
        conditions += [f"NOT coalesce({self._rule(ref, params)}, false)" for ref in query.not_rules]
        # One property cannot equal two values at once, so "= SP" and "= RJ" means either.
        choices: dict[str, list[Filter]] = {}
        for item in query.filters:
            choices.setdefault(item.property if item.op == "=" else f"{item}", []).append(item)
        for items in choices.values():
            conditions.append(f"({' OR '.join(self._filter(item, params) for item in items)})")

        refs = [*query.group_by, *rules, *query.not_rules, *(f.property for f in query.filters)]
        joins = self._joins(home, {ref.partition(".")[0] for ref in refs})
        where = f"\nWHERE {' AND '.join(conditions)}" if conditions else ""
        names = "".join(f"g{i}, " for i in range(len(groups)))
        aggregate = {"count": "count(*)", "sum": "sum(v)"}.get(metric.agg, "avg(v)")
        by = f"\nGROUP BY {names.rstrip(', ')}" if groups else ""
        select = ", ".join([*groups, f"{_column(f'{home}.{key}')} AS k", f"{measure} AS v"])
        return f"SELECT {names}{aggregate} AS m\nFROM (SELECT DISTINCT {select}\n{joins}{where}){by}"

    def _grouped(self, query: Query, params: list[Any]) -> str:
        """One row per group, with columns g0.. for the groups and one per metric."""
        # Filters on counts need a zero, not a gap, where a group has no matches.
        wanted = list(dict.fromkeys([*query.metrics, *(h.metric for h in query.having)]))
        parts = [self._metric(self.o.metrics[name], query, params) for name in wanted]
        groups = [f"g{i}" for i in range(len(query.group_by))]

        sql = f"({parts[0]}) AS t0"
        for i, part in enumerate(parts[1:], start=1):
            if groups:
                sql += f"\nFULL JOIN ({part}) AS t{i} USING ({', '.join(groups)})"
            else:
                sql += f"\nCROSS JOIN ({part}) AS t{i}"
        columns = list(groups)
        for i, name in enumerate(wanted):
            is_count = self.o.metrics[name].agg == "count"
            columns.append(f"coalesce(t{i}.m, 0) AS {name}" if is_count else f"t{i}.m AS {name}")
        sql = f"SELECT {', '.join(columns)}\nFROM {sql}"
        if query.having:
            tests = []
            for threshold in query.having:
                params.append(threshold.value)
                tests.append(f"{threshold.metric} {threshold.op} ?")
            sql = f"SELECT * FROM ({sql})\nWHERE {' AND '.join(tests)}"
        return sql

    def _check(self, query: Query) -> None:
        metrics = [*query.metrics, *(h.metric for h in query.having)]
        for name in metrics:
            if name not in self.o.metrics:
                raise QueryError(f"Unknown metric '{name}'. Choose from: {', '.join(self.o.metrics)}")
        for ref in [*query.group_by, *(f.property for f in query.filters)]:
            try:
                self.o.property(ref)
            except KeyError:
                obj = ref.partition(".")[0]
                known = self.o.objects.get(obj)
                options = [f"{obj}.{p}" for p in known.properties] if known else list(self.o.objects)
                raise QueryError(f"Unknown property '{ref}'. Choose from: {', '.join(options)}") from None
        for ref in query.group_by:
            if self.o.property(ref)[2].untrusted:
                raise QueryError(f"{ref} is free text and cannot be grouped. Read one object with get_object")
        for ref in [*query.rules, *query.not_rules]:
            if ref not in self.o.rules:
                raise QueryError(f"Unknown rule '{ref}'. Choose from: {', '.join(self.o.rules)}")
        if query.sort_by and query.sort_by not in [*query.metrics, *query.group_by]:
            raise QueryError("sort_by must be one of the metrics or group_by properties in this query")

    def compile(self, query: Query) -> tuple[str, list[Any], list[str]]:
        self._check(query)
        params: list[Any] = []
        inner = self._grouped(query, params)
        labels = [*query.group_by, *query.metrics]
        columns = [f"g{i}" for i in range(len(query.group_by))] + query.metrics
        sort = query.sort_by or query.metrics[0]
        ties = "".join(f", g{i}" for i in range(len(query.group_by)))
        sql = (
            f"SELECT {', '.join(columns)}\nFROM ({inner})\n"
            f"ORDER BY {columns[labels.index(sort)]} {query.order.upper()} NULLS LAST{ties}\n"
            f"LIMIT {query.limit}"
        )
        return sql, params, labels


class Engine:
    """Runs ontology queries against the warehouse."""

    def __init__(self, ontology: Ontology, con: duckdb.DuckDBPyConnection):
        self.o = ontology
        self.con = con
        self.compiler = Compiler(ontology)

    def query(self, request: Query | dict[str, Any]) -> Result:
        if not isinstance(request, Query):
            try:
                request = Query.model_validate(request)
            except ValidationError as error:
                raise QueryError(describe(error)) from None
        sql, params, labels = self.compiler.compile(request)
        rows = self.con.cursor().execute(sql, params).fetchall()
        return Result(labels, rows, sql, params, self._definitions(request))

    def get(self, obj: str, key: str) -> dict[str, Any] | None:
        """One object with its properties and which rules hold for it."""
        if obj not in self.o.objects:
            raise QueryError(f"Unknown object '{obj}'. Choose from: {', '.join(self.o.objects)}")
        spec, params = self.o.objects[obj], []
        rules = [ref for ref in self.o.rules if ref.partition(".")[0] == obj]
        checks = [f"coalesce({self.compiler._rule(ref, params)}, false)" for ref in rules]
        columns = [_column(f"{obj}.{name}") for name in spec.properties] + checks
        sql = f"SELECT {', '.join(columns)} FROM {self.compiler._source(obj)} WHERE {_column(f'{obj}.{spec.key}')} = ?"
        row = self.con.cursor().execute(sql, [*params, key]).fetchone()
        if row is None:
            return None
        split = len(spec.properties)
        return {
            "object": obj,
            "properties": dict(zip(spec.properties, map(_plain, row[:split]))),
            "rules": dict(zip(rules, row[split:])),
        }

    def _definitions(self, query: Query) -> dict[str, str]:
        """The plain-English meaning of everything used, to show beside the answer."""
        found: dict[str, str] = {}
        for name in [*query.metrics, *(h.metric for h in query.having)]:
            metric = self.o.metrics[name]
            found[name] = metric.description
            for ref in [*metric.where, *([metric.numerator] if metric.numerator else [])]:
                found[ref] = self.o.rules[ref].description.strip()
        for ref in query.rules:
            found[ref] = self.o.rules[ref].description.strip()
        for ref in query.not_rules:
            found[f"not {ref}"] = f"Leaves these out: {self.o.rules[ref].description.strip()}"
        return found


def describe(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'request'}: {e['msg']}" for e in error.errors())
