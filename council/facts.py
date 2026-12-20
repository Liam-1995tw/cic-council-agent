"""Fact pack given to the agents: data quality, forward (paper-trading) results per strategy, one-year backtest
summary, market regime numbers and the state of the trend system.

The repository ships a frozen snapshot (data/snapshot/facts.json) exported from the running paper-trading
system, so every experiment sees exactly the same facts. Nothing here calls an exchange.
"""
from __future__ import annotations

import json
from pathlib import Path

SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "snapshot" / "facts.json"


def build() -> dict:
    f = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    dq = dict(f["data_quality"])
    # The experiments run on a frozen research snapshot, not on a live feed. Tell the data engineer so that the
    # (intentional) end of the 1-minute archive at the holdout boundary is not mistaken for a broken data feed.
    dq["snapshot_mode"] = True
    dq["snapshot_note"] = ("Frozen research snapshot. The 1-minute archive intentionally ends on 2026-10-08, just after the "
                           "backtest window; daily bars are current. Halt only for inconsistencies inside the snapshot.")
    return {"data_quality": dq, "forward": f["forward"], "backtest_full_year": f["backtest_full_year"],
            "regime": f["regime"], "trend": f["cic"]}
