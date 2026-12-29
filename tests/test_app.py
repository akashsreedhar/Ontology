"""Runs the real app without a browser, with a scripted model."""

import sqlite3
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_agent import ScriptedModel

from ontology_agent import actions, agent

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def app(con, tmp_path, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.setattr(actions.ActionGate.__init__, "__defaults__", (tmp_path / "ops.db",))
    yield AppTest.from_file(APP, default_timeout=30)
    st.cache_resource.clear()


def script(monkeypatch, *replies):
    model = ScriptedModel(*replies)
    monkeypatch.setattr(agent.ollama, "Client", lambda: model)


def test_answer_shows_its_working(app, monkeypatch):
    script(monkeypatch, ("query_business", {"metrics": ["late_rate"]}), "About 7% were late.")
    app.run()
    app.chat_input[0].set_value("How many were late?").run()
    assert not app.exception
    assert "About 7% were late." in [t.value for t in app.text]
    assert any("SELECT" in c.value for c in app.code)
    assert any("promised day is on time" in m.value for m in app.markdown)


def test_action_goes_from_request_to_approval_to_log(app, monkeypatch, onto, con):
    order = con.execute(
        "SELECT order_id FROM orders WHERE order_status = 'delivered' "
        "AND order_delivered_customer_date::date > order_estimated_delivery_date::date LIMIT 1"
    ).fetchone()[0]
    params = {"order_id": order, "amount": 20, "reason": "Arrived after the promised date"}
    script(monkeypatch, ("propose_action", {"action": "issue_voucher", "params": params}), "It is waiting for approval.")
    app.run()
    app.chat_input[0].set_value("Give them a voucher").run()
    assert [b.label for b in app.button if b.label == "Approve"] == ["Approve"]
    next(b for b in app.button if b.label == "Approve").click().run()
    assert not app.exception
    assert not [b for b in app.button if b.label == "Approve"]
    assert any("2 entries. The hash chain is intact." in s.value for s in app.success)


def test_missing_ollama_is_explained(app, monkeypatch):
    class Offline:
        def chat(self, **_):
            raise ConnectionError

    monkeypatch.setattr(agent.ollama, "Client", Offline)
    app.run()
    app.chat_input[0].set_value("Hello").run()
    assert any("Ollama is not running" in e.value for e in app.error)


def test_app_still_answers_after_its_code_is_reloaded(app, monkeypatch, tmp_path):
    """Streamlit re-imports the modules when a file changes, but keeps cached objects."""
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda _, **options: connect(tmp_path / "ops.db", **options))
    script(monkeypatch, ("query_business", {"metrics": ["late_orders"]}), "6,534 orders were late.")
    app.run()
    for name in [name for name in sys.modules if name.startswith("ontology_agent")]:
        monkeypatch.delitem(sys.modules, name)
    app.chat_input[0].set_value("How many were late?").run()
    assert [e.value for e in app.error] == []
    assert "6,534 orders were late." in [t.value for t in app.text]
