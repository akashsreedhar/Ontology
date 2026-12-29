import pytest

from ontology_agent.actions import ActionGate, Blocked
from ontology_agent.query import Engine

REASON = "Arrived well after the promised date"


@pytest.fixture(scope="module")
def engine(onto, con):
    return Engine(onto, con)


@pytest.fixture
def gate(onto, engine, tmp_path):
    return ActionGate(onto, engine, tmp_path / "ops.db")


@pytest.fixture(scope="module")
def ids(engine):
    def first(ref, *rules, **query):
        return engine.query({"metrics": ["orders"], "group_by": [ref], "rules": list(rules), "limit": 1, **query}).rows[0][0]

    on_time = [{"metric": "late_orders", "op": "=", "value": 0}]
    return {
        "late": first("Order.order_id", "Order.is_late"),
        "on_time": first("Order.order_id", "Order.is_delivered", having=on_time),
        "overdue": first("Order.order_id", "Order.is_overdue"),
        "risky": first("Seller.seller_id", "Seller.is_at_risk"),
        "good": first("Seller.seller_id", having=on_time),
    }


def voucher(order, amount=20, **extra):
    return "issue_voucher", {"order_id": order, "amount": amount, "reason": REASON, **extra}


def test_proposal_waits_until_a_person_approves(gate, ids):
    result = gate.propose(*voucher(ids["late"]))
    assert result["status"] == "pending_approval"
    assert gate.proposals("executed") == []
    assert gate.decide(result["proposal_id"], True, "dana", "support_lead") == "executed"
    assert gate.proposals("executed")[0]["decided_by"] == "dana"


def test_rejected_proposal_can_be_made_again(gate, ids):
    first = gate.propose(*voucher(ids["late"]))
    assert gate.decide(first["proposal_id"], False, "dana", "support_lead") == "rejected"
    assert gate.propose(*voucher(ids["late"]))["status"] == "pending_approval"


@pytest.mark.parametrize(
    ("amount", "message"),
    [(500, "above the maximum"), (0, "below the minimum"), (-20, "below"), (float("nan"), "a number"),
     (float("inf"), "a number"), ("20", "a number"), (True, "a number")],
)
def test_bad_amounts_are_blocked(gate, ids, amount, message):
    result = gate.propose(*voucher(ids["late"], amount))
    assert result["status"] == "blocked"
    assert message in result["reason"]


def test_conditions_from_the_ontology_are_enforced(gate, ids):
    assert "Order.is_late is not true" in gate.propose(*voucher(ids["on_time"]))["reason"]
    flag = {"seller_id": ids["good"], "reason": REASON}
    assert "Seller.is_at_risk is not true" in gate.propose("flag_seller", flag)["reason"]
    assert gate.propose("flag_seller", {**flag, "seller_id": ids["risky"]})["status"] == "pending_approval"
    assert gate.propose("escalate_order", {"order_id": ids["overdue"], "reason": REASON})["status"] == "pending_approval"


def test_invented_actions_targets_and_parameters_are_blocked(gate, ids):
    assert "no action 'delete_order'" in gate.propose("delete_order", {"order_id": ids["late"]})["reason"]
    assert "No Order has the ID" in gate.propose(*voucher("made-up"))["reason"]
    assert "No Order has the ID" in gate.propose(*voucher("' OR '1'='1"))["reason"]
    assert "Unknown parameter: approved" in gate.propose(*voucher(ids["late"], approved=True))["reason"]
    assert "Missing parameter" in gate.propose("issue_voucher", {"order_id": ids["late"]})["reason"]
    assert gate.propose("issue_voucher", "everything")["status"] == "blocked"


def test_one_voucher_per_order(gate, ids):
    first = gate.propose(*voucher(ids["late"]))
    assert "already pending or done" in gate.propose(*voucher(ids["late"], 10))["reason"]
    gate.decide(first["proposal_id"], True, "dana", "support_lead")
    assert "already pending or done" in gate.propose(*voucher(ids["late"], 10))["reason"]


def test_only_the_right_role_can_decide(gate, ids):
    result = gate.propose("flag_seller", {"seller_id": ids["risky"], "reason": REASON})
    for role in ("support_lead", "agent", ""):
        with pytest.raises(Blocked, match="needs: operations_manager"):
            gate.decide(result["proposal_id"], True, "sam", role)
    assert len(gate.proposals("pending")) == 1


def test_a_proposal_is_decided_once(gate, ids):
    result = gate.propose(*voucher(ids["late"]))
    gate.decide(result["proposal_id"], False, "dana", "support_lead")
    with pytest.raises(Blocked, match="not waiting"):
        gate.decide(result["proposal_id"], True, "dana", "support_lead")


def test_rules_are_checked_again_at_approval(gate, ids):
    result = gate.propose(*voucher(ids["late"]))
    gate.db.execute("UPDATE proposals SET target = ?", (ids["on_time"],))
    assert gate.decide(result["proposal_id"], True, "dana", "support_lead") == "blocked"


def test_every_step_is_logged_and_edits_are_detected(gate, ids):
    gate.propose(*voucher(ids["late"], 500))
    result = gate.propose(*voucher(ids["late"]))
    gate.decide(result["proposal_id"], True, "dana", "support_lead")
    assert [entry["event"] for entry in gate.audit()] == ["executed", "proposed", "blocked"]
    assert gate.audit_is_intact()
    gate.db.execute("""UPDATE audit SET detail = replace(detail, '500', '5') WHERE seq = 1""")
    assert not gate.audit_is_intact()
