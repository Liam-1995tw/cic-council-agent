"""Trend swing system: signals, positions, liquidation prices, and exits (shared logic for backtesting and paper/live trading).

Rules (daily bars, day boundary at 00:00 UTC):
  Entry: yesterday's close > highest high of the prior N days (excluding yesterday), and ER(20) >= er_min -> go long at today's open
  Initial stop: entry price - stop_atr * ATR(20) (ATR uses data only through yesterday)
  Leverage: risk_frac / stop distance % (capped at max_leverage), $1,000 isolated margin -> loss at stop is about 50% of margin
  Exit: yesterday's close < MA(k) -> exit at today's open; or intraday stop hit; or max_hold_days reached
  Conservative assumption: if the low on a stop-hit day also reaches the liquidation price -> liquidation (-100%); opening gap beyond the liquidation price -> liquidation
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def indicators(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["strategy"]
    o, h, l, c = df.open, df.high, df.low, df.close
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    out = pd.DataFrame({"date": df.date, "open": o, "high": h, "low": l, "close": c})
    out["atr"] = tr.ewm(alpha=1 / s["atr_period"], adjust=False).mean().shift(1)      # Uses data only through yesterday
    k = s["er_period"]
    out["er"] = (c.diff(k).abs() / c.diff().abs().rolling(k).sum()).shift(1)          # Uses data only through yesterday
    out["prev_close"] = c.shift(1)
    for n_, m_ in s["members"]:
        out[f"hi{n_}"] = h.rolling(n_).max().shift(2)                                    # Prior N days (excluding yesterday)
        out[f"ma{m_}"] = c.rolling(m_).mean().shift(1)                                   # Includes yesterday's close
    return out


def position_size(entry: float, atr: float, cfg: dict) -> dict:
    s, cst = cfg["strategy"], cfg["costs"]
    stop_pct = s["stop_atr"] * atr / entry
    lev = min(s["risk_frac"] / stop_pct, s["max_leverage"])
    margin = cfg["margin_per_trade"]
    return {"stop_pct": stop_pct, "leverage": lev, "notional": margin * lev,
            "stop": entry * (1 - stop_pct), "liq": entry * (1 - (1 / lev - cst["maintenance_margin"]))}


def entry_signal(ind: pd.DataFrame, i: int, n_: int, cfg: dict) -> bool:
    """Whether to enter at bar i's open (today), using data only through yesterday."""
    r = ind.iloc[i]
    return bool(r.prev_close > r[f"hi{n_}"] and r.er >= cfg["strategy"]["er_min"])


def exit_signal(ind: pd.DataFrame, i: int, m_: int) -> bool:
    r = ind.iloc[i]
    return bool(r.prev_close < r[f"ma{m_}"])


def trade_return(entry: float, exit_px: float, days: int, lev: float, cfg: dict) -> float:
    cst = cfg["costs"]
    r = exit_px / entry - 1 - cst["fee"] - cst["funding_per_day"] * days
    return max(r * lev, -1.0)


def backtest(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Backtest each portfolio member independently (one position per member at a time), returning individual trades."""
    ind = indicators(df, cfg)
    s, cst = cfg["strategy"], cfg["costs"]
    o, h, l = ind.open.values, ind.high.values, ind.low.values
    n = len(ind)
    rows = []
    for n_, m_ in s["members"]:
        i = max(n_, 25) + 2
        while i < n - 1:
            if not entry_signal(ind, i, n_, cfg) or np.isnan(ind.atr.iat[i]):
                i += 1
                continue
            ent = o[i]
            ps = position_size(ent, ind.atr.iat[i], cfg)
            j, res = i, None
            while j < n:
                if j > i and o[j] <= ps["liq"]:
                    res = (j, o[j], -1.0, "liq_gap")
                    break
                if l[j] <= ps["stop"]:
                    if l[j] <= ps["liq"]:
                        res = (j, ps["liq"], -1.0, "liq_wick")
                        break
                    px = (ps["stop"] if j == i else min(ps["stop"], o[j])) * (1 - cst["stop_slippage"])
                    res = (j, px, trade_return(ent, px, j - i, ps["leverage"], cfg), "stop")
                    break
                if j > i and (exit_signal(ind, j, m_) or j - i >= s["max_hold_days"]):
                    res = (j, o[j], trade_return(ent, o[j], j - i, ps["leverage"], cfg),
                           "ma_exit" if j - i < s["max_hold_days"] else "time_exit")
                    break
                j += 1
            if res is None:  # Still holding at backtest end -> value at the last close (marked as open)
                px = ind.close.iat[-1]
                res = (n - 1, px, trade_return(ent, px, n - 1 - i, ps["leverage"], cfg), "open")
            j, px, rm, how = res
            rows.append({"member": f"{n_}/{m_}", "N": n_, "MA": m_, "entry_date": ind.date.iat[i].date(),
                         "exit_date": ind.date.iat[j].date(), "entry": round(ent, 1), "exit": round(px, 1),
                         "leverage": round(ps["leverage"], 2), "stop_pct": round(100 * ps["stop_pct"], 2),
                         "stop": round(ps["stop"], 1), "liq": round(ps["liq"], 1), "days": j - i,
                         "ret_on_margin": rm, "pnl_usd": rm * cfg["margin_per_trade"], "how": how})
            i = j + 1
    return pd.DataFrame(rows).sort_values(["entry_date", "N", "MA"]).reset_index(drop=True)


def trigger_levels(ind: pd.DataFrame, cfg: dict) -> dict:
    """After today's close, the closing-price threshold for entry tomorrow (= highest high over the last N days, including today). For dashboard display."""
    out = {}
    hi_today = ind.high
    for n_, m_ in cfg["strategy"]["members"]:
        out[f"{n_}/{m_}"] = float(hi_today.iloc[-n_:].max())
    return out


def apply_concurrency(trades: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Concurrent position limit: select real positions by entry date and member priority (config members order); mark the rest as shadow positions (excluded from P&L).
    Positions close at the open on their exit date, allowing new entries that same day. Matches paper_trader's real-time rules."""
    cap = cfg["risk"]["max_concurrent_margin"] // cfg["margin_per_trade"]
    order = {f"{n}/{m}": k for k, (n, m) in enumerate(cfg["strategy"]["members"])}
    t = trades.assign(_p=trades.member.map(order)).sort_values(["entry_date", "_p"]).copy()
    real, active = [], []
    for _, r in t.iterrows():
        active = [e for e in active if e > r.entry_date]
        ok = len(active) < cap
        real.append(ok)
        if ok:
            active.append(r.exit_date)
    t["real"] = real
    return t.drop(columns="_p").reset_index(drop=True)
