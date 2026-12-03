import json

import pytest

from amlab.contracts import GoalContract
from amlab.ledger import Ledger, LedgerError, read_ledger, verify_chain


def base(**kw):
    data = dict(dataset="d.csv", target="y", task="binary", metric="roc_auc",
                success_threshold=0.8)
    data.update(kw)
    return data


def test_valid_contract_and_direction():
    c = GoalContract(**base())
    assert c.higher_is_better and c.goal_met(0.81) and not c.goal_met(0.79)
    ll = GoalContract(**base(metric="log_loss", success_threshold=0.4))
    assert not ll.higher_is_better and ll.goal_met(0.3) and not ll.goal_met(None)


@pytest.mark.parametrize("bad", [
    {"metric": "top_k_accuracy"},                                  # top_k missing
    {"metric": "top_k_accuracy", "top_k": 3},                      # top-k on binary
    {"top_k": 3},                                                  # top_k without top-k metric
    {"unavailable_columns": ["y"]},                                # target unavailable
    {"group_column": "y"},
    {"time_column": "y"},
    {"unavailable_columns": ["a"], "acceptable_features": ["a"]},  # contradictory
    {"success_threshold": 1.5},
    {"extra_field": 1},
])
def test_invalid_contracts_rejected(bad):
    with pytest.raises(ValueError):
        GoalContract(**base(**bad))


def test_contract_columns_checked():
    c = GoalContract(**base(group_column="g", unavailable_columns=["late"]))
    c.validate_against_columns(["y", "g", "late", "x"])
    with pytest.raises(ValueError, match="missing"):
        c.validate_against_columns(["y", "x"])


def test_ledger_chain_and_tamper_detection(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path, "run-1")
    led.append("a", {"x": 1})
    led.append("b", {"y": [1, 2]})
    entries = read_ledger(path)
    verify_chain(entries)
    assert [e["seq"] for e in entries] == [0, 1]
    # Appending again after reopening continues the chain.
    Ledger(path, "run-1").append("c", {})
    verify_chain(read_ledger(path))
    # Editing a past entry breaks the chain.
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    first["payload"]["x"] = 2
    lines[0] = json.dumps(first)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(LedgerError):
        verify_chain(read_ledger(path))


def test_ledger_detects_deleted_entry(tmp_path):
    path = tmp_path / "l.jsonl"
    led = Ledger(path, "r")
    for i in range(3):
        led.append("k", {"i": i})
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(LedgerError):
        verify_chain(read_ledger(path))
