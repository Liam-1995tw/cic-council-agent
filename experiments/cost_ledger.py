"""Build one ledger of every token and dollar this project actually consumed.

Sources
- data/results/retrospective.json      historical multi-vendor council (recorded per call)
- data/runs/*.db                       every run of the rebuilt council, including test runs and runs that crashed
- data/results/authoring_ledger.jsonl  OpenAI calls used to translate code and to draft code, text and slides

Costs are recorded token counts multiplied by the price table in council/council.yaml (the project's own
table), so they are estimates of the bill, while the token counts are exact.

Usage: python experiments/cost_ledger.py
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"


def db_rows(path: Path, where: str = "") -> dict:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    q = ("SELECT COUNT(*), COALESCE(SUM(m.tokens_in),0), COALESCE(SUM(m.tokens_out),0), COALESCE(SUM(m.cost),0) "
         "FROM messages m JOIN sessions s ON s.id = m.session_id WHERE s.mock = 0 " + where)
    calls, tin, tout, cost = con.execute(q).fetchone()
    n = con.execute("SELECT COUNT(*) FROM sessions s WHERE s.mock = 0 " + where).fetchone()[0]
    con.close()
    return {"sessions": n, "calls": calls, "tokens_in": int(tin), "tokens_out": int(tout), "cost_usd": round(cost, 3)}


def main():
    rows = []
    retro = json.loads((RES / "retrospective.json").read_text(encoding="utf-8"))
    for prov, v in retro["by_provider"].items():
        rows.append({"group": "Historical multi-vendor council (79 sessions, 2026-10-05 to 2026-12-20)", "item": prov,
                     "calls": v["calls"], "tokens_in": v["tokens_in"], "tokens_out": v["tokens_out"], "cost_usd": round(v["cost_usd"], 3)})
    names = {"single": "A single agent", "llm_review": "B LLM review only", "full": "C full council", "full_tools": "D full council + tools"}
    dev = {"sessions": 0, "calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    for db in sorted((ROOT / "data" / "runs").glob("*.db")):
        if "_mock" in db.name:
            continue
        mode = db.stem.replace("ablation_", "")
        if db.name.startswith("ablation_") and mode in names:
            ok = db_rows(db, "AND s.label LIKE 'abl-%' AND s.status IN ('done','budget')")
            rows.append({"group": "Ablation, rebuilt council (OpenAI only)", "item": f"{names[mode]} ({ok['sessions']} sessions)",
                         **{k: ok[k] for k in ("calls", "tokens_in", "tokens_out", "cost_usd")}})
            rest = db_rows(db, "AND NOT (s.label LIKE 'abl-%' AND s.status IN ('done','budget'))")
        else:
            rest = db_rows(db)
        for k in dev:
            dev[k] += rest[k]
    rows.append({"group": "Development", "item": f"test runs and crashed runs of the rebuilt council ({dev['sessions']} sessions)",
                 "calls": dev["calls"], "tokens_in": dev["tokens_in"], "tokens_out": dev["tokens_out"], "cost_usd": round(dev["cost_usd"], 3)})
    led = RES / "authoring_ledger.jsonl"
    if led.exists():
        items = [json.loads(x) for x in led.read_text(encoding="utf-8").splitlines() if x.strip()]
        rows.append({"group": "Development", "item": f"OpenAI-assisted translation, code and document drafting ({sum(i.get('calls', 1) for i in items)} calls)",
                     "calls": sum(i.get("calls", 1) for i in items), "tokens_in": sum(i["tokens_in"] for i in items), "tokens_out": sum(i["tokens_out"] for i in items),
                     "cost_usd": round(sum(i["cost"] for i in items), 3)})
    groups = {}
    for r in rows:
        g = groups.setdefault(r["group"], {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0})
        for k in g:
            g[k] += r[k]
    for g in groups.values():
        g["cost_usd"] = round(g["cost_usd"], 2)
    total = {k: round(sum(r[k] for r in rows), 2) for k in ("calls", "tokens_in", "tokens_out", "cost_usd")}
    out = {"rows": rows, "by_group": groups, "total": total, "total_cost_usd": total["cost_usd"],
           "note": "Token counts are recorded per call. Costs are tokens multiplied by the project's price table "
                   "(council/council.yaml), not vendor invoices."}
    (RES / "cost_ledger.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['item'][:70]:70s} {r['calls']:6d} {r['tokens_in']:10d} {r['tokens_out']:9d} ${r['cost_usd']:.2f}")
    print("TOTAL", total)


if __name__ == "__main__":
    main()
