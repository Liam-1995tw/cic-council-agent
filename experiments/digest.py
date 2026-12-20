"""Collect every number the report quotes into one file, data/results/results_digest.json.

The paper, the slides and the poster are written from this digest, so a number in a document can be traced
to one key here and from here to the raw result files.

Usage: python experiments/digest.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def short(text, n=400):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from council import roles

    cfg = yaml.safe_load((ROOT / "council" / "council.yaml").read_text(encoding="utf-8"))
    retro, abl, base = load("retrospective.json"), load("ablation.json"), load("baselines.json")
    sessions = load("ablation_sessions.json")

    per_mode = {}
    for mode in ("single", "llm_review", "full", "full_tools"):
        ss = [s for s in sessions if s["mode"] == mode and str(s.get("label", "")).startswith("abl-") and s["status"] in ("done", "budget")]
        if not ss:
            continue
        msgs = [m for s in ss for m in s["messages"]]
        props = [p for s in ss for p in s["proposals"]]
        per_mode[mode] = {
            "sessions": len(ss),
            "calls": len(msgs),
            "failed_calls": sum(1 for m in msgs if m.get("error")),
            "tool_calls": sum(int(m.get("tool_calls") or 0) for m in msgs),
            "tokens_in": sum(int(m.get("tokens_in") or 0) for m in msgs),
            "tokens_out": sum(int(m.get("tokens_out") or 0) for m in msgs),
            "cost_usd_total": round(sum(float(m.get("cost") or 0) for m in msgs), 3),
            "cost_usd_per_session_mean": round(mean(sum(float(m.get("cost") or 0) for m in s["messages"]) for s in ss), 3),
            "cost_usd_per_session": [round(sum(float(m.get("cost") or 0) for m in s["messages"]), 3) for s in ss],
            "calls_per_session_mean": round(len(msgs) / len(ss), 1),
            "rounds_per_session": [s["summary"].get("rounds") for s in ss],
            "proposals": len(props),
            "proposals_by_system_action": {},
            "decisions": {},
        }
        for p in props:
            k = f"{p['system']}/{p['action']}"
            per_mode[mode]["proposals_by_system_action"][k] = per_mode[mode]["proposals_by_system_action"].get(k, 0) + 1
            d = str(p.get("decision") or "none")
            per_mode[mode]["decisions"][d] = per_mode[mode]["decisions"].get(d, 0) + 1

    # one real session of the tool-using council as a case study
    case = None
    cand = [s for s in sessions if s["mode"] == "full_tools" and s["status"] == "done" and str(s.get("label", "")).startswith("abl-")]
    cand = cand or [s for s in sessions if s["mode"] == "full" and s["status"] == "done"]
    if cand:
        # the session shown in the dashboard screenshots (override with CASE_LABEL)
        want = os.environ.get("CASE_LABEL", "abl-1")
        s = next((x for x in cand if x.get("label") == want), cand[0])
        case = {
            "mode": s["mode"], "label": s["label"], "session_id": s["id"], "rounds": s["summary"].get("rounds"),
            "calls": len(s["messages"]), "tool_calls": sum(int(m.get("tool_calls") or 0) for m in s["messages"]),
            "cost_usd": round(sum(float(m.get("cost") or 0) for m in s["messages"]), 3),
            "tokens_in": sum(int(m.get("tokens_in") or 0) for m in s["messages"]),
            "tokens_out": sum(int(m.get("tokens_out") or 0) for m in s["messages"]),
            "memo": short(s["summary"].get("memo"), 900),
            "proposals": [{
                "pid": p["pid"], "author": p["author"], "system": p["system"], "strategy": p["strategy"], "action": p["action"],
                "params": p.get("params"), "rationale": short(p.get("rationale"), 260),
                "gates": p.get("gates"),
                "reviews": {r: {"verdict": v.get("verdict"), "reason": short(v.get("reason"), 160)} for r, v in (p.get("reviews") or {}).items()},
                "judge": {k: (short(v, 200) if isinstance(v, str) else v) for k, v in (p.get("judge") or {}).items()} if isinstance(p.get("judge"), dict) else p.get("judge"),
                "pre_decision": p.get("pre_decision"), "decision": p.get("decision"),
                "holdout": p.get("holdout"), "baseline_holdout": p.get("baseline_holdout"),
            } for p in s["proposals"]],
        }

    keep_r = ("trades", "win_rate_pct", "pnl_usd", "PF", "max_dd_usd")
    keep_t = ("trades", "win_rate_pct", "avg_ret_pct", "pnl_usd", "liquidations")
    digest = {
        "splits": base["splits"],
        "models": cfg["models"]["openai"], "pricing_usd_per_million_tokens": cfg["pricing"],
        "gates": cfg["gates"],
        "session_limits": {k: cfg[k] for k in ("max_rounds", "agenda_max", "proposals_per_researcher", "tool_agent_max_calls", "session_budget_usd") if k in cfg},
        "ablation_run_settings": {"sessions_per_configuration": 5, "max_rounds": 2},
        "roles": [{"id": r.id, "title": r.title, "tier": r.tier, "power": r.power} for r in roles.ROLES.values()] if hasattr(roles, "ROLES") else [],
        "reviewers_with_veto": list(getattr(roles, "REVIEWERS", [])),
        "baselines_trend": {seg: {k: v.get(k) for k in keep_t} for seg, v in base["trend"]["TREND"].items()},
        "baselines_range": {name: {seg: {k: v.get(k) for k in keep_r} for seg, v in segs.items()} for name, segs in base["range"].items()},
        "retrospective": retro,
        "ablation": abl,
        "ablation_per_mode_usage": per_mode,
        "case_study": case,
        "cost_ledger": load("cost_ledger.json") if (RES / "cost_ledger.json").exists() else None,
    }
    (RES / "results_digest.json").write_text(json.dumps(digest, indent=1, default=str), encoding="utf-8")
    print("digest written", (RES / "results_digest.json").stat().st_size, "bytes;", "modes:", list(per_mode))


if __name__ == "__main__":
    main()
