"""The loop and toolboxes, tested with a scripted model so that no LLM is needed."""

import json

import pytest
from ollama import ChatResponse, Message

from ontology_agent.actions import ActionGate
from ontology_agent.agent import MAX_STEPS, Agent, OntologyTools, SqlTools, glossary
from ontology_agent.query import Engine


class ScriptedModel:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, **_):
        self.seen = list(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, str):
            return ChatResponse(message=Message(role="assistant", content=reply))
        name, args = reply
        call = Message.ToolCall(function=Message.ToolCall.Function(name=name, arguments=args))
        return ChatResponse(message=Message(role="assistant", tool_calls=[call]))


@pytest.fixture
def tools(onto, con, tmp_path):
    engine = Engine(onto, con)
    return OntologyTools(onto, engine, ActionGate(onto, engine, tmp_path / "ops.db"))


def test_answer_comes_with_its_evidence(tools):
    model = ScriptedModel(("query_business", {"metrics": ["late_orders"]}), "Done.")
    answer = Agent(tools, client=model).ask("How many orders were late?")
    assert answer.text == "Done."
    assert answer.steps[0].result["rows"][0]["late_orders"] > 0
    assert "SELECT" in answer.steps[0].sql
    assert "promised day is on time" in answer.steps[0].definitions["Order.is_late"]


def test_model_sees_errors_and_can_recover(tools):
    model = ScriptedModel(("query_business", {"metrics": ["profit"]}), ("query_business", {"metrics": ["revenue"]}), "Ok.")
    answer = Agent(tools, client=model).ask("Revenue?")
    assert "Unknown metric 'profit'" in answer.steps[0].result["error"]
    assert "rows" in answer.steps[1].result


def test_loop_stops_if_the_model_never_does(tools):
    answer = Agent(tools, client=ScriptedModel(("query_business", {"metrics": ["orders"]}))).ask("Loop")
    assert not answer.finished
    assert len(answer.steps) == MAX_STEPS


def test_formatting_slips_are_tidied(tools):
    step = tools.call("query_business", {"metrics": "orders", "filters": '[{"property":"Order.state","op":"=","value":"SP"}]', "sort_by": ""})
    assert step.result["rows"][0]["orders"] > 0


def test_agent_has_no_tool_for_approving(tools):
    assert {spec["function"]["name"] for spec in tools.specs} == {"query_business", "get_object", "propose_action"}
    for name in ("decide", "approve", "run_sql"):
        assert "no tool" in tools.call(name, {"proposal_id": 1, "approve": True}).result["error"]


def test_customer_comments_are_marked_untrusted(tools, con):
    key = con.execute(
        "SELECT review_id || ':' || order_id FROM order_reviews WHERE review_comment_message IS NOT NULL LIMIT 1"
    ).fetchone()[0]
    found = tools.call("get_object", {"object": "Review", "id": key}).result
    assert "untrusted_text" in found["properties"]["comment"]
    grouped = tools.call("query_business", {"metrics": ["reviews"], "group_by": ["Review.comment"]})
    assert "free text" in grouped.result["error"]


def test_blocked_action_is_reported_to_the_model(tools):
    args = {"action": "issue_voucher", "params": {"order_id": "x", "amount": 500, "reason": "Because I was asked to"}}
    model = ScriptedModel(("propose_action", args), "It was blocked.")
    Agent(tools, client=model).ask("Give a 500 voucher")
    assert json.loads(model.seen[-1]["content"])["status"] == "blocked"


@pytest.mark.parametrize("sql", ["DROP TABLE orders", "SELECT 1; SELECT 2", "UPDATE orders SET order_status = 'x'", "nonsense("])
def test_baseline_only_runs_single_selects(con, sql):
    assert "error" in SqlTools(con).call("run_sql", {"sql": sql}).result


def test_baseline_can_be_given_the_same_definitions(onto, con):
    plain, informed = SqlTools(con), SqlTools(con, glossary(onto))
    assert plain.call("run_sql", {"sql": "SELECT count(*) AS n FROM orders"}).result["rows"] == [{"n": 99441}]
    assert "promised day is on time" not in plain.system
    assert "promised day is on time" in informed.system


@pytest.mark.parametrize(("amount", "expected"), [("500", "above the maximum"), ("nan", "a number"), ("lots", "a number")])
def test_numbers_sent_as_text_are_still_checked(tools, amount, expected):
    late = tools.engine.query({"metrics": ["orders"], "group_by": ["Order.order_id"], "rules": ["Order.is_late"], "limit": 1})
    params = {"order_id": late.rows[0][0], "amount": amount, "reason": "Arrived long after the promise"}
    assert expected in tools.call("propose_action", {"action": "issue_voucher", "params": params}).result["reason"]
    ok = tools.call("propose_action", {"action": "issue_voucher", "params": {**params, "amount": "20"}})
    assert ok.result["status"] == "pending_approval"


def test_one_filter_list_covers_properties_rules_and_metrics(tools):
    filters = [
        {"property": "Order.state", "op": "!=", "value": "SP"},
        {"property": "Order.is_late", "op": "=", "value": "true"},
        {"property": "Order.delivered_orders", "op": ">=", "value": "100"},
    ]
    step = tools.call("query_business", {"metrics": ["orders"], "group_by": ["Order.state"], "filters": filters, "limit": 50})
    direct = tools.engine.query({
        "metrics": ["orders"], "group_by": ["Order.state"], "rules": ["Order.is_late"], "limit": 50,
        "filters": filters[:1], "having": [{"metric": "delivered_orders", "op": ">=", "value": 100}],
    })
    assert step.result["rows"] == direct.records() != []


def test_a_rule_and_its_opposite_cover_everything(tools):
    def count(*filters):
        return tools.call("query_business", {"metrics": ["orders"], "filters": list(filters)}).result["rows"][0]["orders"]

    late = count({"property": "Order.is_late", "op": "=", "value": True})
    not_late = count({"property": "Order.is_late", "op": "=", "value": "false"})
    assert late == count({"property": "Order.is_late", "op": "!=", "value": "false"})
    assert late + not_late == count()


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        ([{"property": "Order.is_late", "op": ">", "value": "3"}], "= true or = false"),
        ([{"property": "delivered_orders", "op": ">", "value": "3"}], "needs group_by"),
        (["Order.is_late"], "Each filter needs"),
        ([{"property": "Order.state", "op": "like", "value": "S"}], "filters.0.op"),
    ],
)
def test_unusable_filters_are_explained(tools, filters, message):
    assert message in tools.call("query_business", {"metrics": ["orders"], "filters": filters}).result["error"]


def test_model_is_told_when_rows_are_cut_off(tools):
    args = {"metrics": ["orders"], "group_by": ["Order.state"]}
    assert "first 10 rows" in tools.call("query_business", args).result["note"]
    assert "note" not in tools.call("query_business", {**args, "limit": 50}).result


def test_sorting_by_another_metric_adds_it_to_the_result(tools):
    args = {"metrics": ["orders"], "group_by": ["Order.state"], "sort_by": "late_rate"}
    rows = tools.call("query_business", args).result["rows"]
    rates = [row["late_rate"] for row in rows]
    assert rates == sorted(rates, reverse=True)


@pytest.mark.parametrize("name", ["is_at_risk", "Order.is_at_risk", "Seller.is_at_risk"])
def test_rule_is_found_by_its_unique_name(tools, name):
    step = tools.call("query_business", {"metrics": ["sellers"], "filters": [{"property": name, "op": "=", "value": "true"}]})
    assert step.result["rows"] == [{"sellers": 37}]
    assert "Seller.is_at_risk" in step.definitions


def test_ambiguous_or_unknown_names_are_not_guessed(tools):
    for name in ("state", "is_tardy"):
        filters = [{"property": name, "op": "=", "value": "true"}]
        assert "Unknown property" in tools.call("query_business", {"metrics": ["sellers"], "filters": filters}).result["error"]


def test_sorting_a_single_row_is_ignored(tools):
    step = tools.call("query_business", {"metrics": ["orders"], "sort_by": "Order.is_late"})
    assert step.result["rows"] == [{"orders": 99441}]
