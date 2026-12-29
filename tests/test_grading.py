import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("evaluation_run", Path(__file__).parents[1] / "evaluation" / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


@pytest.mark.parametrize(
    ("kind", "value", "gold", "result"),
    [
        ("count", 6534, 6534, "correct"), ("count", 6534.0, 6534, "correct"), ("count", 6535, 6534, "wrong"),
        ("percent", 6.8, 6.77, "correct"), ("percent", 0.0677, 6.77, "correct"), ("percent", 8.1, 6.77, "wrong"),
        ("average", 4.1, 4.09, "correct"), ("average", 4.3, 4.09, "wrong"),
        ("money", 1000000, 1000300, "correct"), ("money", 1010000, 1000300, "wrong"),
        ("id", " SP ", "SP", "correct"), ("id", "RJ", "SP", "wrong"),
        ("id", "São Paulo", "sao paulo", "correct"), ("id", "null", "SP", "no answer"),
        ("count", None, 5, "no answer"), ("count", "five", 5, "wrong"), ("count", True, 1, "wrong"),
    ],
)
def test_grade(kind, value, gold, result):
    assert run.grade(kind, value, gold) == result
