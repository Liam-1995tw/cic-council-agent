"""Export the ablation sessions (messages + proposals) from the local SQLite run databases to one JSON file
that is committed with the repository, so the dashboard and the paper figures do not need the raw databases.

Usage: python experiments/export_sessions.py [--mock]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from council.llm import scrub  # noqa: E402

MODES = ("single", "llm_review", "full", "full_tools")
JSON_COLS = {"costs", "summary", "data", "citations", "params", "metrics", "baseline", "robustness", "gates", "reviews", "judge",
             "holdout", "baseline_holdout"}


def rows(con, sql, args=()):
    cur = con.execute(sql, args)
    cols = [c[0] for c in cur.description]
    out = []
    for r in cur.fetchall():
        d = dict(zip(cols, r))
        for k in list(d):
            if k in JSON_COLS and isinstance(d[k], str):
                try:
                    d[k] = json.loads(d[k])
                except ValueError:
                    pass
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    sessions = []
    for mode in MODES:
        db = ROOT / "data" / "runs" / f"ablation_{mode}{'_mock' if a.mock else ''}.db"
        if not db.exists():
            continue
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        for s in rows(con, "SELECT * FROM sessions WHERE label LIKE 'abl-%' ORDER BY id"):
            msgs = rows(con, "SELECT round, stage, role, title, provider, model, substitute, text, cost, tokens_in, tokens_out, "
                             "error, tool_calls FROM messages WHERE session_id=? ORDER BY id", (s["id"],))
            for m in msgs:
                m["text"] = (m["text"] or "")[:4000]
                m["error"] = scrub(m["error"] or "")
            props = rows(con, "SELECT * FROM proposals WHERE session_id=? ORDER BY id", (s["id"],))
            for p in props:
                p.pop("id", None)
                p["rationale"] = (p.get("rationale") or "")[:600]
            if isinstance(s.get("summary"), dict):
                s["summary"].pop("memo", None) if len(str(s["summary"].get("memo", ""))) > 6000 else None
            sessions.append({**s, "mode": mode, "messages": msgs, "proposals": props})
        con.close()
    out = ROOT / "data" / "results" / f"ablation_sessions{'_mock' if a.mock else ''}.json"
    out.write_text(json.dumps(sessions, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"wrote {out} ({len(sessions)} sessions)")


if __name__ == "__main__":
    main()
