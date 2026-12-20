"""Smoke tests. They need no API key: the LLM is mocked and the backtests run on the frozen snapshot."""
import json

import pytest

from council import evaluate as ev
from council import judge
from council.llm import parse_json, scrub
from council.roles import REVIEWERS, ROLES


def test_roles_complete():
    assert set(REVIEWERS) <= set(ROLES)
    for r in ROLES.values():
        assert f"ROLE_ID: {r.id}" in r.system()


def test_whitelist_validation():
    assert ev.validate("trend", "TREND", {"er_min": 0.3}) == {"er_min": 0.3}
    with pytest.raises(ValueError):
        ev.validate("trend", "TREND", {"er_min": 5})
    with pytest.raises(ValueError):
        ev.validate("range", "C1_risk_combo", {"x": 1})


def test_trend_baseline_matches_reference():
    m = ev.TrendEvaluator().run([({}, 1)])[0]
    assert (m["train"]["trades"], m["valid"]["trades"]) == (60, 24)
    assert m["train"]["avg_ret_pct"] == 37.2 and m["valid"]["avg_ret_pct"] == 53.2
    gates = judge.trend_gates(m, m, [], None, {"avg_ret_min": 25.0, "max_liquidations": 0, "perturb_pass_min": 0.6})
    assert all(ok for _, ok, _ in gates)


def test_helpers():
    assert parse_json('note ```json\n{"a": 1}\n``` end') == {"a": 1}
    fake_key, fake_req = "sk-" + "abcdefghijklmnop123456", "req_" + "0123456789abcdef"   # built at run time, never a literal
    assert "sk-" not in scrub(f"bad key {fake_key} {fake_req}")


@pytest.mark.parametrize("mode", ["single", "llm_review", "full", "full_tools"])
def test_mock_session(mode, tmp_path):
    from council.run import run_session
    s = run_session(mode, mock=True, max_rounds=1, db_path=tmp_path / "c.db", label="test")
    assert s["status"] == "done" and s["proposals"] >= 1
    assert "holdout" not in json.dumps(s.get("memo", ""))
