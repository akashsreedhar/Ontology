"""Load the ontology file and refuse to start if it is inconsistent.

Mistakes in an ontology are enforced as faithfully as correct rules are, so
every reference is checked here, before anything can query or act on it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import sqlglot
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "ontology" / "marketplace.yaml"
PLACEHOLDER = re.compile(r"\{(\w+)\}")
NAME = re.compile(r"^[A-Za-z_]\w*$")

Op = Literal["=", "!=", ">", ">=", "<", "<="]


class OntologyError(ValueError):
    """The ontology file contradicts itself."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Property(Strict):
    type: Literal["string", "integer", "number", "date", "timestamp"]
    expr: str
    description: str = ""
    values: list[str] | None = None
    untrusted: bool = False  # written by outsiders, so it may contain instructions


class ObjectType(Strict):
    description: str
    source_sql: str
    key: str
    properties: dict[str, Property]


class Link(Strict):
    from_: str = Field(alias="from")
    to: str
    via: str
    description: str = ""


class Threshold(Strict):
    metric: str
    op: Op
    value: float


class Rule(Strict):
    description: str
    expr: str | None = None
    all_of: list[Threshold] | None = None

    @model_validator(mode="after")
    def one_kind(self) -> Rule:
        if (self.expr is None) == (self.all_of is None):
            raise ValueError("a rule needs exactly one of 'expr' or 'all_of'")
        return self


class Metric(Strict):
    object: str
    agg: Literal["count", "sum", "avg", "rate"]
    description: str
    expr: str | None = None
    numerator: str | None = None
    where: list[str] = []
    unit: str = "count"

    @model_validator(mode="after")
    def has_inputs(self) -> Metric:
        if (self.agg in ("sum", "avg")) != (self.expr is not None):
            raise ValueError("'expr' is required for sum and avg, and only for those")
        if (self.agg == "rate") != (self.numerator is not None):
            raise ValueError("'numerator' is required for rate, and only for rate")
        return self


class Param(Strict):
    type: Literal["string", "number"]
    description: str = ""
    min: float | None = None
    max: float | None = None
    min_length: int | None = None
    max_length: int | None = None


class Target(Strict):
    object: str
    param: str


class Action(Strict):
    description: str
    target: Target
    params: dict[str, Param]
    requires: list[str]
    once_per_target: bool = True
    approver_roles: list[str] = Field(min_length=1)


class Ontology(Strict):
    name: str
    version: str
    description: str
    currency: str
    objects: dict[str, ObjectType]
    links: dict[str, Link]
    rules: dict[str, Rule]
    metrics: dict[str, Metric]
    actions: dict[str, Action]

    # ---- lookups -------------------------------------------------------

    def property(self, ref: str) -> tuple[str, str, Property]:
        """Resolve 'Order.status' to its object name, property name and definition."""
        obj, _, prop = ref.partition(".")
        if obj not in self.objects or prop not in self.objects[obj].properties:
            raise KeyError(ref)
        return obj, prop, self.objects[obj].properties[prop]

    def path(self, start: str, end: str) -> list[tuple[Link, str]]:
        """Links to follow between two objects, each with the object it leads to.

        The links form a tree (checked on load), so there is only ever one path.
        """
        queue: list[tuple[str, list[tuple[Link, str]]]] = [(start, [])]
        seen = {start}
        while queue:
            here, path = queue.pop(0)
            if here == end:
                return path
            for link in self.links.values():
                if here in (link.from_, link.to):
                    there = link.to if here == link.from_ else link.from_
                    if there not in seen:
                        seen.add(there)
                        queue.append((there, [*path, (link, there)]))
        raise KeyError(f"{start} is not linked to {end}")

    # ---- consistency checks ---------------------------------------------

    @model_validator(mode="after")
    def check(self) -> Ontology:
        problems: list[str] = []

        def check_expr(where: str, obj: str, expr: str) -> None:
            for name in PLACEHOLDER.findall(expr):
                if name not in self.objects[obj].properties:
                    problems.append(f"{where}: {obj} has no property '{name}'")
            try:
                sqlglot.parse_one(PLACEHOLDER.sub(r"\1", expr), dialect="duckdb")
            except sqlglot.errors.ParseError:
                problems.append(f"{where}: '{expr}' is not valid SQL")

        def check_rule_ref(where: str, ref: str) -> None:
            if ref not in self.rules:
                problems.append(f"{where}: unknown rule '{ref}'")

        for name, obj in self.objects.items():
            if obj.key not in obj.properties:
                problems.append(f"object {name}: key '{obj.key}' is not a property")

        for name in [*self.objects, *self.links, *self.metrics, *self.actions]:
            if not NAME.match(name):
                problems.append(f"'{name}' is not a valid name")

        parent = {name: name for name in self.objects}

        def root(name: str) -> str:
            while parent[name] != name:
                name = parent[name]
            return name

        for name, link in self.links.items():
            missing = [o for o in (link.from_, link.to) if o not in self.objects]
            if missing:
                problems.append(f"link {name}: unknown object {missing}")
                continue
            for obj in (link.from_, link.to):
                if link.via not in self.objects[obj].properties:
                    problems.append(f"link {name}: {obj} has no property '{link.via}'")
            if link.via != self.objects[link.to].key:
                problems.append(f"link {name}: must join on the key of {link.to}")
            if root(link.from_) == root(link.to):
                problems.append(f"link {name}: creates a second path between objects")
            parent[root(link.from_)] = root(link.to)
        if len({root(name) for name in self.objects}) > 1:
            problems.append("links: some objects are not connected to the rest")

        for name, rule in self.rules.items():
            obj, _, short = name.partition(".")
            if obj not in self.objects or not NAME.match(short):
                problems.append(f"rule {name}: must be named Object.rule_name")
                continue
            if rule.expr is not None:
                check_expr(f"rule {name}", obj, rule.expr)
            for threshold in rule.all_of or []:
                if threshold.metric not in self.metrics:
                    problems.append(f"rule {name}: unknown metric '{threshold.metric}'")

        for name, metric in self.metrics.items():
            if metric.object not in self.objects:
                problems.append(f"metric {name}: unknown object '{metric.object}'")
                continue
            if metric.expr is not None:
                check_expr(f"metric {name}", metric.object, metric.expr)
            for ref in [*metric.where, *([metric.numerator] if metric.numerator else [])]:
                check_rule_ref(f"metric {name}", ref)
                # A rule built on metrics here could refer back to this metric.
                if ref in self.rules and self.rules[ref].all_of is not None:
                    problems.append(f"metric {name}: cannot depend on metric-based rule '{ref}'")
            if metric.numerator and metric.numerator.partition(".")[0] != metric.object:
                problems.append(f"metric {name}: numerator must be a rule on {metric.object}")

        for name, action in self.actions.items():
            target = action.target
            if target.object not in self.objects:
                problems.append(f"action {name}: unknown object '{target.object}'")
            if target.param not in action.params:
                problems.append(f"action {name}: target '{target.param}' is not a parameter")
            for ref in action.requires:
                check_rule_ref(f"action {name}", ref)
                if ref.partition(".")[0] != target.object:
                    problems.append(f"action {name}: '{ref}' is not a rule on {target.object}")

        if problems:
            raise OntologyError("; ".join(problems))
        return self


def load(path: Path | str = DEFAULT_PATH) -> Ontology:
    return Ontology.model_validate(yaml.safe_load(Path(path).read_text()))
