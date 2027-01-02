"""Equal-complexity benchmark solves (needs Gurobi; the small models fit its free licence)."""

import pytest

pytest.importorskip("gurobipy")

from dr import constant_benchmark as cb
from dr.or_bridge import load_profiles


def task(labels, constant):
    clients = [f"c{i}" for i in range(len(labels))]
    return {"key": "1|balanced", "chunk_id": "1", "profile": "balanced", "class": constant,
            "identity": "x", "clients": clients, "clinicians": load_profiles()["balanced"],
            "labels": dict(zip(clients, labels)), "seeds": [42, 43], "benchmark_seed": 7}


def test_no_regret_when_every_client_really_has_the_constant_class():
    record = cb.solve(task([3] * 8, 3))
    assert record["parse_ok"]
    assert record["proxy_regret"] == pytest.approx(0, abs=0.011)  # study tolerance


def test_regret_is_evaluated_on_the_clinician_labels():
    record = cb.solve(task([1, 5, 1, 5, 2, 4, 5, 1], 3))
    assert record["parse_ok"] and len(record["regret_by_seed"]) == 2
    assert min(record["regret_by_seed"]) >= -0.011
    assert record["proxy_regret"] == pytest.approx(sum(record["regret_by_seed"]) / 2)


def test_a_failed_scenario_is_recorded_not_raised():
    record = cb.solve(task([3] * 500, 3))
    assert not record["parse_ok"] and "capacity" in record["error"]


def test_finished_scenarios_are_not_solved_again(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cb, "cohorts", lambda ws, model, ids: {"1": [("a", ""), ("b", "")]})
    monkeypatch.setattr(cb, "solve", lambda t: calls.append(t["key"]) or {
        **{k: t[k] for k in ("key", "chunk_id", "profile", "class", "identity")}, "parse_ok": True})
    ws, labels = cb.Workspace(tmp_path, tmp_path), {"a": 1, "b": 2}
    assert cb.run(ws, "m", 3, lambda p: labels)["solved"] == 3
    assert cb.run(ws, "m", 3, lambda p: labels) == {"solved": 0, "reused": 3, "failed": 0}
    assert cb.run(ws, "m", 3, lambda p: {**labels, "b": 4})["solved"] == 3  # labels changed
    assert len(calls) == 6
