"""1-minute bar execution engine (shared by backtesting, forward testing, and live intraday trading).

Conservative rules:
- Limit entry = maker; stop / breakout entry / confirmed reversal entry / forced close at session end = taker + slippage; take-profit = maker
- If the same bar hits both take-profit and stop, treat it as a stop
- Check only the stop on the entry bar (intrabar event order is unknown)
- If the opening price has already crossed the limit price (invalid order), mark as skipped
- Force-close at the close of the day's last bar; apply funding at settlement times during the holding period
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FUNDING_INTERVAL = 8 * 3_600_000  # 00 / 08 / 16 UTC


def funding_cost(entry_ts: int, exit_ts: int, long: bool, notional: float, funding: dict, default: float) -> float:
    """Costs at each funding settlement within (entry_ts, exit_ts); positive rates mean longs pay and shorts receive. May span multiple days."""
    fund = 0.0
    ft = entry_ts - entry_ts % FUNDING_INTERVAL + FUNDING_INTERVAL
    while ft < exit_ts:
        rate = funding.get(ft, default)
        fund += notional * rate if long else -notional * rate
        ft += FUNDING_INTERVAL
    return fund


def find_exit(o, h, l, start: int, long: bool, tp: float, sl: float, fee: dict, entry_bar: bool = True):
    """Find a take-profit/stop exit from start. entry_bar=True means start is the entry bar (check only the stop).
    Return (index, exit price, reason, fee rate) or None."""
    for j in range(start, len(o)):
        first = entry_bar and j == start
        if l[j] <= sl if long else h[j] >= sl:
            base = sl if first else (min(sl, o[j]) if long else max(sl, o[j]))
            return j, base * (1 - fee["slippage"]) if long else base * (1 + fee["slippage"]), "sl", fee["taker"]
        if not first and (h[j] >= tp if long else l[j] <= tp):
            return j, max(tp, o[j]) if long else min(tp, o[j]), "tp", fee["maker"]
    return None


def close_trade(res: dict, long: bool, fill: float, entry_fee: float, exit_ts: int, exit_px: float,
                reason: str, exit_fee: float, cfg: dict, funding: dict) -> dict:
    notional = cfg["notional"]
    qty = notional / fill
    gross = qty * (exit_px - fill) if long else qty * (fill - exit_px)
    fees = notional * entry_fee + qty * exit_px * exit_fee
    fund = funding_cost(res["entry_time"], exit_ts, long, notional, funding, cfg["default_funding_rate"])
    pnl = gross - fees - fund
    res.update(status="closed", exit_time=exit_ts, exit_price=round(exit_px, 2), exit_reason=reason,
               pnl=round(pnl, 4), ret=round(pnl / notional, 6), fees=round(fees, 4), funding=round(fund, 4))
    return res


def mark_open(res: dict, long: bool, fill: float, entry_fee: float, last: float, cfg: dict) -> dict:
    """Open intraday position: unrealized P&L (including estimated closing fees)."""
    notional, fee = cfg["notional"], cfg["fees"]
    qty = notional / fill
    gross = qty * (last - fill) if long else qty * (fill - last)
    res["unrealized"] = round(gross - notional * entry_fee - qty * last * fee["taker"], 2)
    res["exit_price"] = round(last, 2)
    return res


def _new_result(order: dict, final: bool) -> dict:
    return {**order, "status": "pending" if not final else "not_filled", "entry_time": None,
            "entry_price": None, "exit_time": None, "exit_price": None, "exit_reason": None,
            "pnl": 0.0, "ret": 0.0, "fees": 0.0, "funding": 0.0, "unrealized": 0.0}


def _window(ts, order, h=None, l=None) -> np.ndarray:
    """Eligible entry bar mask: time window (until_hour) and maximum prior daily range (max_run_range)."""
    mask = np.ones(len(ts), dtype=bool)
    if "until_hour" in order:
        day0 = int(ts[0]) - int(ts[0]) % 86_400_000
        mask &= ts < day0 + order["until_hour"] * 3_600_000
    if order.get("max_run_range") is not None and h is not None:
        run = np.maximum.accumulate(h) - np.minimum.accumulate(l)
        prev = np.concatenate([[0.0], run[:-1]])  # Daily high-low range before entry
        mask &= prev <= order["max_run_range"]
    return mask


def _finish(res, long, i, fill, entry_fee, tp, sl, ts, o, h, l, c, cfg, funding, final):
    fee = cfg["fees"]
    res.update(status="open", entry_time=int(ts[i]), entry_price=round(fill, 2))
    ex = find_exit(o, h, l, i, long, tp, sl, fee)
    if ex is None:
        if not final:
            return mark_open(res, long, fill, entry_fee, c[-1], cfg)
        last = c[-1]
        ex = (len(ts) - 1, last * (1 - fee["slippage"]) if long else last * (1 + fee["slippage"]), "eod", fee["taker"])
    j, px, reason, xfee = ex
    return close_trade(res, long, fill, entry_fee, int(ts[j]) + 60_000, px, reason, xfee, cfg, funding)


def simulate_reversal(order: dict, bars: pd.DataFrame, cfg: dict, funding: dict, final: bool = True) -> dict:
    """Intraday reversal confirmation: the daily low first falls below trigger, then rebounds by rebound to enter long at market (reverse for shorts).
    stop = pre-entry daily extreme extended by sl_buf; take-profit = entry price +/- tp_dist."""
    fee = cfg["fees"]
    long = order["side"] == "long"
    res = _new_result(order, final)
    res.update(tp=None, sl=None)
    if bars.empty:
        return res
    ts, o, h, l, c = (bars[k].to_numpy() for k in ("ts", "open", "high", "low", "close"))
    trig, reb = order["entry"], order["rebound"]
    if long:
        ext = np.minimum.accumulate(l)            # Lowest low through this bar
        prev = np.concatenate([[np.inf], ext[:-1]])  # Lowest low through the previous bar (the rebound must occur later)
        cond = (prev <= trig) & (h >= prev + reb)
    else:
        ext = np.maximum.accumulate(h)
        prev = np.concatenate([[-np.inf], ext[:-1]])
        cond = (prev >= trig) & (l <= prev - reb)
    hit = np.nonzero(cond & _window(ts, order, h, l))[0]
    if hit.size == 0:
        return res
    i = int(hit[0])
    if long:
        base = max(prev[i] + reb, o[i])
        fill = base * (1 + fee["slippage"])
        sl, tp = prev[i] - order["sl_buf"], fill + order["tp_dist"]
    else:
        base = min(prev[i] - reb, o[i])
        fill = base * (1 - fee["slippage"])
        sl, tp = prev[i] + order["sl_buf"], fill - order["tp_dist"]
    res.update(tp=round(tp, 1), sl=round(sl, 1))
    return _finish(res, long, i, fill, fee["taker"], tp, sl, ts, o, h, l, c, cfg, funding, final)


def simulate_order(order: dict, bars: pd.DataFrame, cfg: dict, funding: dict[int, float],
                   final: bool = True) -> dict:
    """bars: the day's 1m bars (ts, open, high, low, close). final=False means intraday; positions without an exit are marked open.
    order may include notional (order value sized by the risk strategy based on stop distance); otherwise use cfg["notional"]."""
    if order.get("notional"):
        cfg = {**cfg, "notional": order["notional"]}
    if order["type"] == "reversal":
        return simulate_reversal(order, bars, cfg, funding, final)
    fee = cfg["fees"]
    typ, long = order["type"], order["side"] == "long"
    entry, tp, sl = order["entry"], order["tp"], order["sl"]
    res = _new_result(order, final)
    if bars.empty:
        return res

    ts, o, h, l, c = (bars[k].to_numpy() for k in ("ts", "open", "high", "low", "close"))
    o0 = o[0]
    # Order validity: buy limits must be below the open and sell limits above it; breakout orders are the reverse
    if typ == "limit" and ((long and entry >= o0) or (not long and entry <= o0)) or \
       typ == "stop" and ((long and entry <= o0) or (not long and entry >= o0)) or \
       not ((sl < entry < tp) if long else (tp < entry < sl)):
        res["status"] = "skipped"
        return res

    # ---- Entry ----
    if typ == "limit":
        cond = l <= entry if long else h >= entry
    else:
        cond = h >= entry if long else l <= entry
    hit = np.nonzero(cond & _window(ts, order, h, l))[0]
    if hit.size == 0:
        return res
    i = int(hit[0])
    if typ == "limit":
        fill, entry_fee = entry, fee["maker"]
    else:  # For gaps, fill at the opening price, then apply slippage
        base = max(entry, o[i]) if long else min(entry, o[i])
        fill = base * (1 + fee["slippage"]) if long else base * (1 - fee["slippage"])
        entry_fee = fee["taker"]
    return _finish(res, long, i, fill, entry_fee, tp, sl, ts, o, h, l, c, cfg, funding, final)


def simulate_day(pred: dict, bars: pd.DataFrame, cfg: dict, funding: dict[int, float],
                 final: bool = True) -> list[dict]:
    res = [simulate_order(od, bars, cfg, funding, final) for od in pred["orders"]]
    if any(od.get("one_sl") for od in pred["orders"]):
        # Stop trading after one daily stop: cancel orders entering after the first stop (orders are independent; cancellation does not affect others)
        first_sl = min((r["exit_time"] for r in res if r["exit_reason"] == "sl"), default=None)
        if first_sl is not None:
            for i, r in enumerate(res):
                if r["entry_time"] is not None and r["entry_time"] >= first_sl:
                    res[i] = {**_new_result(pred["orders"][i], final), "status": "cancelled"}
    return res
