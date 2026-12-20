"""Per-segment trade statistics for the intraday range strategies."""
from __future__ import annotations

import pandas as pd


def max_consecutive_losses(pnl: pd.Series) -> int:
    worst = run = 0
    for x in pnl:
        run = run + 1 if x <= 0 else 0
        worst = max(worst, run)
    return worst


def summarize(rows: list, days: list) -> dict:
    """rows = [(date, pnl)], days = every calendar day of the segment (for the drawdown curve)."""
    pnl = pd.Series([x for _, x in rows], dtype=float)
    daily = pd.Series(0.0, index=days)
    for d, x in rows:
        daily[d] += x
    eq = daily.cumsum()
    gl = -pnl[pnl <= 0].sum()
    return {"trades": len(pnl), "win_rate_pct": round(100 * (pnl > 0).mean(), 1) if len(pnl) else 0.0,
            "pnl_usd": round(pnl.sum(), 1), "expectancy_usd": round(pnl.mean(), 2) if len(pnl) else 0.0,
            "PF": round(pnl[pnl > 0].sum() / gl, 2) if gl > 0 else 0.0,
            "max_dd_usd": round(float((eq - eq.cummax().clip(lower=0)).min()), 1),
            "max_consec_losses": max_consecutive_losses(pnl)}
