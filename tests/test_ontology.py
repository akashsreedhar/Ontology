import copy

import duckdb
import pytest
import yaml
from pydantic import ValidationError

from ontology_agent.ontology import DEFAULT_PATH, Ontology

RAW = yaml.safe_load(DEFAULT_PATH.read_text())


def broken(change):
    spec = copy.deepcopy(RAW)
    change(spec)
    with pytest.raises(ValidationError) as error:
        Ontology.model_validate(spec)
    return str(error.value)


def test_shipped_ontology_is_valid(onto):
    assert "Order.is_late" in onto.rules


def test_rule_with_unknown_property_is_rejected():
    def change(s):
        s["rules"]["Order.is_late"]["expr"] = "{arrived_at} IS NULL"

    assert "no property 'arrived_at'" in broken(change)


def test_metric_with_unknown_rule_is_rejected():
    def change(s):
        s["metrics"]["late_orders"]["where"] = ["Order.is_tardy"]

    assert "unknown rule 'Order.is_tardy'" in broken(change)


def test_second_path_between_objects_is_rejected():
    def change(s):
        s["links"]["again"] = {"from": "Payment", "to": "Order", "via": "order_id"}

    assert "second path" in broken(change)


def test_action_guarded_by_another_objects_rule_is_rejected():
    def change(s):
        s["actions"]["flag_seller"]["requires"] = ["Order.is_late"]

    assert "not a rule on Seller" in broken(change)


def test_action_without_an_approver_is_rejected():
    def change(s):
        s["actions"]["issue_voucher"]["approver_roles"] = []

    assert "approver_roles" in broken(change)


def test_misspelled_field_is_rejected():
    def change(s):
        s["actions"]["issue_voucher"]["require"] = ["Order.is_late"]

    assert "Extra inputs" in broken(change)


def test_path_crosses_several_links(onto):
    assert [there for _, there in onto.path("Review", "Seller")] == ["Order", "OrderItem", "Seller"]


def test_every_key_is_unique_and_every_property_runs(onto, con):
    for name, obj in onto.objects.items():
        columns = ", ".join(f"{p.expr} AS {n}" for n, p in obj.properties.items())
        rows, keys = con.execute(
            f"SELECT count(*), count(DISTINCT {obj.key}) FROM (SELECT {columns} FROM ({obj.source_sql}))"
        ).fetchone()
        assert rows == keys > 0, name


def test_listed_values_cover_the_data(onto, con):
    for name, obj in onto.objects.items():
        for prop in obj.properties.values():
            if prop.values:
                found = con.execute(f"SELECT DISTINCT {prop.expr} FROM ({obj.source_sql})").fetchall()
                assert {row[0] for row in found} <= set(prop.values), name


def test_warehouse_cannot_be_changed_or_used_to_read_files(con):
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM orders")
    with pytest.raises(duckdb.Error):
        con.execute("SELECT * FROM read_text('/etc/hosts')")
