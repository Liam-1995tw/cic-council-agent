"""Market regime assessment and routing: choose today's trading playbook."""
from __future__ import annotations

import pandas as pd

from engine.trend import trend


def with_today(df: pd.DataFrame, today: dict | None) -> pd.DataFrame:
    """Append today's unfinished daily candle after the closed candles, making today the last row."""
    if today is None:
        return df
    row = {"ts": today["ts"], "open": today["open"], "high": today["high"], "low": today["low"],
           "close": today["close"], "date": pd.to_datetime(today["ts"], unit="ms")}
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def assess(df_closed: pd.DataFrame, today: dict | None, cfg: dict, open_members: set[str]) -> dict:
    """Return today's market regime, signals for each member, and tomorrow's entry thresholds."""
    ext = with_today(df_closed, today)
    ind = trend.indicators(ext, cfg)
    i = len(ind) - 1
    r = ind.iloc[i]
    s = cfg["strategy"]
    members = []
    for n_, m_ in s["members"]:
        key = f"{n_}/{m_}"
        members.append({"member": key, "breakout_level": float(r[f"hi{n_}"]), "ma": float(r[f"ma{m_}"]),
                        "entry": trend.entry_signal(ind, i, n_, cfg), "exit": trend.exit_signal(ind, i, m_),
                        "holding": key in open_members})
    er_ok = r.er >= s["er_min"]
    above_ma = r.prev_close > r[f"ma{max(m for _, m in s['members'])}"]
    if any(m["entry"] and not m["holding"] for m in members):
        regime, action = "Uptrend: breakout confirmed", "Enter long ($1,000 margin per triggered member)"
    elif open_members:
        regime, action = "Uptrend: holding", "Hold; monitor stop intraday, exit next day on a close below the MA"
    elif er_ok and above_ma:
        regime, action = "Uptrend forming: waiting for breakout", "Wait; enter only on a close above the trigger"
    elif not above_ma:
        regime, action = "Downtrend or sideways", "No trade (short and range variants failed validation)"
    else:
        regime, action = "Trend quality too low (ER below threshold)", "No trade"
    # Tomorrow's threshold: today's close must exceed the highest high of the past N days, including today
    nxt = trend.trigger_levels(ext.iloc[:-1] if today is not None else ext, cfg)
    return {"date": str(ind.date.iat[i].date()), "regime": regime, "action": action, "er": float(r.er),
            "er_min": s["er_min"], "prev_close": float(r.prev_close), "atr": float(r.atr), "members": members,
            "next_trigger": nxt, "indicators": ind}
