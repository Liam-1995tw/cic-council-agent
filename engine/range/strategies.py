"""5 intraday strategies.

Each strategy may use only daily candles through the previous close (hist) and the current day's open (o), with no lookahead into current-day data.
Returns {pred_high, pred_low, orders:[{side, type, entry, tp, sl}]}
  side: long / short ; type: limit (buy dips, sell rallies) / stop (enter on breakouts)
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from engine.range.data import day_start_ms


# ---------- Indicators ----------
def atr(hist: pd.DataFrame, n: int) -> float:
    h, l, c = hist.high, hist.low, hist.close
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])  # Wilder


def ema(s: pd.Series, n: int) -> float:
    return float(s.ewm(span=n, adjust=False).mean().iloc[-1])


def _order(side, typ, entry, tp, sl):
    return {"side": side, "type": typ, "entry": round(entry, 1), "tp": round(tp, 1), "sl": round(sl, 1)}


# ---------- Strategies ----------
def s1_atr(hist, o, p, ctx=None):
    a = atr(hist, p["atr_period"])
    hi, lo = o + p["band_k"] * a, o - p["band_k"] * a
    return {"pred_high": hi, "pred_low": lo, "orders": [
        _order("long", "limit", lo, o, lo - p["stop_k"] * a),
        _order("short", "limit", hi, o, hi + p["stop_k"] * a),
    ]}


def s2_pivot(hist, o, p, ctx=None):
    y = hist.iloc[-1]
    pv = (y.high + y.low + y.close) / 3
    r1, s1 = 2 * pv - y.low, 2 * pv - y.high
    r2, s2 = pv + (y.high - y.low), pv - (y.high - y.low)
    return {"pred_high": r1, "pred_low": s1, "orders": [
        _order("long", "limit", s1, pv, s2),
        _order("short", "limit", r1, pv, r2),
    ]}


def s3_quantile(hist, o, p, ctx=None):
    h = hist.iloc[-p["lookback"]:]
    up = (h.high - h.open) / h.open
    dn = (h.open - h.low) / h.open
    hi, lo = o * (1 + up.quantile(p["entry_q"])), o * (1 - dn.quantile(p["entry_q"]))
    return {"pred_high": hi, "pred_low": lo, "orders": [
        _order("long", "limit", lo, o * (1 + up.quantile(p["tp_q"])), o * (1 - dn.quantile(p["stop_q"]))),
        _order("short", "limit", hi, o * (1 - dn.quantile(p["tp_q"])), o * (1 + up.quantile(p["stop_q"]))),
    ]}


def s4_trend(hist, o, p, ctx=None):
    a = atr(hist, p["atr_period"])
    hi, lo = o + p["band_k"] * a, o - p["band_k"] * a
    up_trend = hist.close.iloc[-1] > ema(hist.close, p["ema_period"])
    if up_trend:  # Only buy dips in an uptrend
        orders = [_order("long", "limit", lo, o + p["tp_frac"] * (hi - o), lo - p["stop_k"] * a)]
    else:         # Only sell rallies in a downtrend
        orders = [_order("short", "limit", hi, o - p["tp_frac"] * (o - lo), hi + p["stop_k"] * a)]
    return {"pred_high": hi, "pred_low": lo, "orders": orders}


def s5_breakout(hist, o, p, ctx=None):
    a = atr(hist, p["atr_period"])
    hi, lo = o + p["band_k"] * a, o - p["band_k"] * a
    return {"pred_high": hi, "pred_low": lo, "orders": [
        _order("long", "stop", hi, hi + p["target_k"] * a, o),
        _order("short", "stop", lo, lo - p["target_k"] * a, o),
    ]}


def r2_reversal(hist, o, p, ctx=None):
    """Intraday reversal confirmation: scale by the past 30 days' median daily range m; enter only after a drop of drop_k*m followed by a rebound of reb_k*m."""
    h = hist.iloc[-p.get("lookback", 30):]
    m = float(((h.high - h.low) / h.open).median()) * o
    od = lambda side, trig: {"side": side, "type": "reversal", "entry": round(trig, 1),
                             "rebound": round(p["reb_k"] * m, 1), "tp_dist": round(p["tp_k"] * m, 1),
                             "sl_buf": round(p["sl_k"] * m, 1), "tp": None, "sl": None}
    lo, hi = o - p["drop_k"] * m, o + p["drop_k"] * m
    return {"pred_high": hi, "pred_low": lo, "orders": [od("long", lo), od("short", hi)]}


def pivot_levels(hourly: pd.DataFrame, n: int, tol: float) -> list[tuple[float, int]]:
    """Hourly swing pivots (highest/lowest within n bars on each side), with nearby prices (+/-tol) merged into (price, touch count)."""
    hi, lo = hourly.high, hourly.low
    w = 2 * n + 1
    ph = hi[hi == hi.rolling(w, center=True).max()]
    pl = lo[lo == lo.rolling(w, center=True).min()]
    prices = sorted(pd.concat([ph, pl]).tolist())
    clusters: list[list[float]] = []
    for x in prices:
        if clusters and x <= np.mean(clusters[-1]) * (1 + tol):
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return [(float(np.mean(c)), len(c)) for c in clusters]


def r3_support(hist, o, p, ctx=None):
    """Support/resistance from hourly swing pivots over the past 30 days: choose the most-touched levels within max_dist*ATR below/above the open."""
    a = atr(hist, p["atr_period"])
    d0 = day_start_ms(hist.index[-1] + timedelta(days=1))
    hr = ctx["hourly"]
    hr = hr[(hr.ts < d0) & (hr.ts >= d0 - p.get("lookback", 30) * 86_400_000)]
    levels = pivot_levels(hr, p["pivot_n"], p["tol"])
    lo_band, hi_band = o - p["max_dist"] * a, o + p["max_dist"] * a
    gap = p.get("min_dist", 0.1) * a
    sup = [(lv, k) for lv, k in levels if lo_band <= lv <= o - gap and k >= p.get("min_touch", 2)]
    res = [(lv, k) for lv, k in levels if o + gap <= lv <= hi_band and k >= p.get("min_touch", 2)]
    # Most touches; break ties by proximity to the open
    s_lv = max(sup, key=lambda x: (x[1], x[0]))[0] if sup else None
    r_lv = max(res, key=lambda x: (x[1], -x[0]))[0] if res else None
    orders = []
    buf = p.get("buffer_k", 0.05) * a
    if s_lv:
        e = s_lv + buf
        tp = min(e + p["tp_k"] * a, (r_lv - buf) if r_lv else np.inf)
        orders.append(_order("long", "limit", e, tp, s_lv - p["stop_k"] * a))
    if r_lv:
        e = r_lv - buf
        tp = max(e - p["tp_k"] * a, (s_lv + buf) if s_lv else -np.inf)
        orders.append(_order("short", "limit", e, tp, r_lv + p["stop_k"] * a))
    return {"pred_high": r_lv if r_lv else np.nan, "pred_low": s_lv if s_lv else np.nan, "orders": orders}


def b1_range(hist, o, p, ctx=None):
    """Basic approximate range: m = median daily range over the past 30 days; limit entries at open +/- k*m, take-profit distance tp*m, stop distance sl*m."""
    h = hist.iloc[-p.get("lookback", 30):]
    m = float(((h.high - h.low) / h.open).median()) * o
    lo, hi = o - p["k"] * m, o + p["k"] * m
    orders = [_order("long", "limit", lo, lo + p["tp"] * m, lo - p["sl"] * m),
              _order("short", "limit", hi, hi - p["tp"] * m, hi + p["sl"] * m)]
    if p.get("max_run_m"):  # Halt new entries once the day's range reaches max_run_m*m
        for od in orders:
            od["max_run_range"] = round(p["max_run_m"] * m, 1)
    return {"pred_high": hi, "pred_low": lo, "orders": orders}


REGISTRY = {
    "S1_atr_reversion": s1_atr,
    "S2_pivot": s2_pivot,
    "S3_quantile": s3_quantile,
    "S4_trend_filtered_reversion": s4_trend,
    "S5_range_breakout": s5_breakout,
    "R2_intraday_reversal": r2_reversal,
    "B1_approx_range": b1_range,
    "R3_support_resistance": r3_support,
}
SWING = {"R1_range_swing"}  # Multi-day holding strategies, handled separately by swing.py
MIN_HISTORY = 35  # Days required for indicator warm-up


# ---------- Shared filters (for optimization, all optional) ----------
def efficiency_ratio(close: pd.Series, n: int) -> float:
    """Trend efficiency ratio ER: |net change over n days| / sum of absolute daily changes over n days. 0 = choppy, 1 = one-way."""
    c = close.iloc[-(n + 1):]
    path = c.diff().abs().sum()
    return float(abs(c.iloc[-1] - c.iloc[0]) / path) if path > 0 else 0.0


def passes_filters(hist: pd.DataFrame, p: dict) -> bool:
    if "er_max" in p or "er_min" in p:
        er = efficiency_ratio(hist.close, p.get("er_period", 10))
        if er > p.get("er_max", 1.0) or er < p.get("er_min", 0.0):
            return False
    if "max_prev_range_atr" in p:  # Pause after a large prior-day move (news/panic)
        y = hist.iloc[-1]
        if (y.high - y.low) > p["max_prev_range_atr"] * atr(hist.iloc[:-1], p.get("atr_period", 14)):
            return False
    if p.get("days", "all") != "all":
        weekend = (hist.index[-1] + timedelta(days=1)).weekday() >= 5
        if (p["days"] == "weekend") != weekend:
            return False
    return True


def base_of(name: str, p: dict) -> str:
    return p.get("base", name)


def run_strategy(name: str, hist: pd.DataFrame, o: float, p: dict, ctx: dict | None = None) -> dict:
    """Select strategy logic by base -> compute predictions -> apply filters (if rejected, place no orders that day but retain predicted prices)."""
    r = REGISTRY[base_of(name, p)](hist, o, p, ctx)
    if not passes_filters(hist, p):
        r["orders"] = []
    else:
        for od in r["orders"]:
            if "until_hour" in p:  # Allow new entries only between 0 and until_hour UTC
                od["until_hour"] = p["until_hour"]
            if p.get("tp_scale", 1) != 1:  # Adjust profit target: take-profit distance * tp_scale
                k = p["tp_scale"]
                if od["type"] == "reversal":
                    od["tp_dist"] = round(od["tp_dist"] * k, 1)
                else:
                    od["tp"] = round(od["entry"] + (od["tp"] - od["entry"]) * k, 1)
    r["pred_high"], r["pred_low"] = (None if pd.isna(r[k]) else round(float(r[k]), 1) for k in ("pred_high", "pred_low"))
    return r


def _enabled(cfg):
    return {n: p for n, p in cfg["strategies"].items() if p.get("enabled", True)}


def daily_strategies(cfg: dict) -> dict[str, dict]:
    """Daily order-placement strategies (excluding multi-day swing, adaptive, and risk-managed combinations)."""
    return {n: p for n, p in _enabled(cfg).items() if "kind" not in p and base_of(n, p) not in SWING}


def swing_strategies(cfg: dict) -> dict[str, dict]:
    return {n: p for n, p in _enabled(cfg).items() if "kind" not in p and base_of(n, p) in SWING}


def risk_combo_strategies(cfg: dict) -> dict[str, dict]:
    return {n: p for n, p in _enabled(cfg).items() if p.get("kind") == "risk_combo"}


def adaptive_strategies(cfg: dict) -> dict[str, dict]:
    return {n: p for n, p in _enabled(cfg).items() if p.get("kind") == "adaptive"}


def predict_all(cfg: dict, hist: pd.DataFrame, o: float, ctx: dict | None = None) -> dict[str, dict]:
    if len(hist) < MIN_HISTORY:
        raise ValueError(f"Fewer than {MIN_HISTORY} days of historical daily candles")
    return {name: run_strategy(name, hist, o, p, ctx) for name, p in daily_strategies(cfg).items()}
