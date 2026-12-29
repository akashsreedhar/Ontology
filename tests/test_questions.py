from pathlib import Path

import pytest
import yaml

from ontology_agent.query import Engine

QUESTIONS = yaml.safe_load((Path(__file__).parents[1] / "evaluation" / "questions.yaml").read_text())


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_ontology_agrees_with_hand_written_sql(q, onto, con):
    gold = con.execute(q["gold"]).fetchall()
    assert len(gold) == 1 and gold[0][0] is not None
    if q["group"] == "outside":
        assert "reference" not in q
        return
    found = Engine(onto, con).query(q["reference"]).rows[0]
    value = found[0] if q["kind"] == "id" else found[-1] * (100 if q["kind"] == "percent" else 1)
    assert value == (gold[0][0] if q["kind"] == "id" else pytest.approx(gold[0][0]))
