"""Per-segment trade statistics for the trend system."""
from __future__ import annotations

import pandas as pd


def stats(t: pd.DataFrame) -> dict:
    r = t.ret_on_margin
    if len(t) == 0:
        return {"trades": 0}
    return {"trades": len(t), "win_rate_pct": round(100 * (r > 0).mean(), 1), "avg_ret_pct": round(100 * r.mean(), 1),
            "median_ret_pct": round(100 * r.median(), 1), "share_ge25_pct": round(100 * (r >= 0.25).mean(), 1),
            "worst_pct": round(100 * r.min(), 1), "best_pct": round(100 * r.max(), 1), "pnl_usd": round(t.pnl_usd.sum(), 0),
            "liquidations": int(t.how.str.startswith("liq").sum())}
