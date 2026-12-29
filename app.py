"""The app: ask questions, decide on proposed actions, and inspect the ontology.

    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ontology_agent import ontology, warehouse
from ontology_agent.actions import ActionGate, Blocked
from ontology_agent.agent import MODEL, Agent, OntologyTools, Step
from ontology_agent.query import Engine

RESULTS = Path(__file__).parent / "evaluation" / "results"
EXAMPLES = [
    "What percentage of delivered orders arrived late?",
    "Which product category brings in the most revenue?",
    "What is the average review score for orders that were delivered late?",
    "How many sellers are at risk?",
]

st.set_page_config(page_title="Ontology Agent", page_icon=":material/hub:", layout="wide")


@st.cache_resource
def setup(code_version: int) -> tuple[ontology.Ontology, Engine, ActionGate]:
    """Open everything once. A new code_version rebuilds it, because objects made
    by old code do not work with modules that Streamlit has since reloaded."""
    if not warehouse.DB_PATH.exists():
        with st.spinner("Downloading the dataset and building the warehouse"):
            warehouse.build()
    onto = ontology.load()
    engine = Engine(onto, warehouse.connect())
    return onto, engine, ActionGate(onto, engine)


def show_step(step: Step) -> None:
    result = step.result
    if step.tool == "propose_action":
        if result.get("status") == "blocked":
            st.error(f"Blocked: {result['reason']}", icon=":material/block:")
        elif result.get("status") == "pending_approval":
            st.info(f"Proposal {result['proposal_id']} is waiting in Approvals.", icon=":material/pending_actions:")
    if "error" in result:
        st.warning(result["error"])
    if result.get("rows"):
        st.dataframe(pd.DataFrame(result["rows"]), hide_index=True)
    if step.definitions:
        st.markdown("**Definitions used**")
        for name, meaning in step.definitions.items():
            st.markdown(f"- `{name}`: {meaning}")
    st.markdown("**Request from the model**")
    st.json({step.tool: step.args}, expanded=False)
    if step.sql:
        st.markdown("**SQL written by the compiler**")
        st.code(step.sql, language="sql")


def show_turn(question: str, text: str, steps: list[Step]) -> None:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        st.text(text)  # plain text, since an answer can quote a customer's comment
        for step in steps:
            status = step.result.get("status")
            if status == "blocked":
                st.caption(f":red[Blocked] {step.result['reason']}")
            elif status == "pending_approval":
                st.caption(f"Proposal {step.result['proposal_id']} is waiting for a person in Approvals.")
        if steps:
            with st.expander("How this was worked out"):
                for step in steps:
                    show_step(step)


def ask_page(onto: ontology.Ontology, engine: Engine, gate: ActionGate) -> None:
    turns = st.session_state.setdefault("turns", [])
    if turns and st.button("Clear conversation"):
        turns.clear()
        st.rerun()
    if not turns:
        st.write("Ask about orders, deliveries, sellers, products or reviews.")
        for column, example in zip(st.columns(len(EXAMPLES)), EXAMPLES):
            if column.button(example, width="stretch"):
                st.session_state.question = example
    for turn in turns:
        show_turn(*turn)
    question = st.chat_input("Ask a question or request an action") or st.session_state.pop("question", None)
    if question:
        with st.spinner("Working"):
            try:
                # Each question starts fresh, which keeps a small model accurate.
                answer = Agent(OntologyTools(onto, engine, gate)).ask(question)
            except (ConnectionError, OSError):
                st.error("Ollama is not running. Start it with `ollama serve`.")
                return
            except Exception as error:  # e.g. the model has not been downloaded
                st.error(f"The model could not answer: {error}")
                return
        turns.append((question, answer.text, answer.steps))
        st.rerun()


def approvals_page(onto: ontology.Ontology, gate: ActionGate) -> None:
    roles = sorted({role for action in onto.actions.values() for role in action.approver_roles})
    left, right = st.columns(2)
    user = left.text_input("Your name", value="Demo user")
    role = right.selectbox("Your role", roles, help="There is no login in this demo, so you choose a role.")
    if notice := st.session_state.pop("notice", None):
        st.toast(notice)
    pending = gate.proposals("pending")
    if not pending:
        st.info("Nothing is waiting. Ask the agent to issue a voucher for a late order, for example.")
    for item in pending:
        with st.container(border=True):
            st.markdown(f"**{item['action']}** · proposal {item['id']}")
            for name, value in item["params"].items():
                st.text(f"{name}: {value}")
            st.caption(f"Needs: {', '.join(onto.actions[item['action']].approver_roles)}")
            yes, no, _ = st.columns([1, 1, 4])
            approve = yes.button("Approve", key=f"yes{item['id']}", type="primary", width="stretch")
            reject = no.button("Reject", key=f"no{item['id']}", width="stretch")
            if approve or reject:
                try:
                    st.session_state.notice = f"Proposal {item['id']}: {gate.decide(item['id'], approve, user, role)}"
                    st.rerun()
                except Blocked as error:
                    st.error(str(error))


def audit_page(gate: ActionGate) -> None:
    entries = gate.audit()
    if gate.audit_is_intact():
        st.success(f"{len(entries)} entries. The hash chain is intact.")
    else:
        st.error("An entry has been changed since it was written.")
    if entries:
        rows = [{"at": e["at"], "event": e["event"], **e["detail"]} for e in entries]
        for row in rows:
            row["params"] = str(row.get("params", ""))
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def ontology_page(onto: ontology.Ontology) -> None:
    edges = "\n".join(f'{link.from_} -> {link.to} [label=" {name}"]' for name, link in onto.links.items())
    st.graphviz_chart(
        'digraph { rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fillcolor="#e8f0fe" '
        f'color="#5b7fbd" fontname="Helvetica"]; edge [color="#8a8f98" fontcolor="#8a8f98" fontname="Helvetica" fontsize=10];\n{edges} }}'
    )
    st.subheader("Rules")
    st.dataframe(
        pd.DataFrame([{"rule": name, "meaning": rule.description.strip()} for name, rule in onto.rules.items()]),
        hide_index=True,
    )
    st.subheader("Metrics")
    st.dataframe(
        pd.DataFrame([{"metric": n, "meaning": m.description, "unit": m.unit} for n, m in onto.metrics.items()]),
        hide_index=True,
    )
    st.subheader("Actions")
    st.dataframe(
        pd.DataFrame(
            [
                {"action": n, "meaning": a.description, "only if": ", ".join(a.requires), "approved by": ", ".join(a.approver_roles)}
                for n, a in onto.actions.items()
            ]
        ),
        hide_index=True,
    )


def evaluation_page() -> None:
    st.write(
        "The same model answers the same questions in three setups: with a SQL tool (raw), with the SQL tool "
        "and the definitions as text (glossary), and with the ontology's tools (ontology)."
    )
    notes = {
        "round2": "Round 2: new questions, written before the agent was improved",
        "round1": "Round 1: the first version of the agent",
    }
    for column, (name, note) in zip(st.columns(2), notes.items()):
        report = RESULTS / name / "report.md"
        with column:
            st.subheader(note)
            st.markdown(report.read_text().partition("\n")[2] if report.exists() else "Not run yet.")


def main() -> None:
    st.title("Ontology Agent")
    st.caption(f"Answers and acts only through the business model. Local model: {MODEL}. Data: Olist, 2016 to 2018.")
    onto, engine, gate = setup(id(Engine))
    waiting = len(gate.proposals("pending"))
    names = ["Ask", f"Approvals ({waiting})" if waiting else "Approvals", "Audit log", "Ontology", "Evaluation"]
    ask, approvals, audit, model, evaluation = st.tabs(names)
    with ask:
        ask_page(onto, engine, gate)
    with approvals:
        approvals_page(onto, gate)
    with audit:
        audit_page(gate)
    with model:
        ontology_page(onto)
    with evaluation:
        evaluation_page()


main()
