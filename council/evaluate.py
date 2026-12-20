"""Backtest tools used by the council. Offline and side-effect free: no exchange calls, no orders.

- range: intraday range strategies simulated on 1-minute bars (engine/range)
- trend: daily long-only trend system (engine/trend)
- Three fixed segments: train / valid (visible to the agents) / holdout (never shown to any agent)
"""
from __future__ import annotations

import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import pandas as pd

RANGE_SPLITS = {"train": (date(2025, 10, 2), date(2026, 6, 1)),
                "valid": (date(2026, 6, 2), date(2026, 8, 1)),
                "holdout": (date(2026, 8, 2), date(2026, 10, 1))}
TREND_SPLITS = {"train": (date(2020, 1, 1), date(2023, 12, 31)),
                "valid": (date(2024, 1, 1), date(2025, 9, 30)),
                "holdout": (date(2025, 10, 1), date(2099, 1, 1))}

# ---------- Whitelist of tunable parameters (values outside the range are rejected) ----------
FILTER_KEYS = {"er_max": (0.1, 1.0), "er_min": (0.0, 0.8), "er_period": (5, 30, int), "max_prev_range_atr": (1.0, 3.0),
               "until_hour": (1, 23, int), "tp_scale": (0.3, 3.0), "days": ("all", "weekend", "weekday")}
RANGE_KEYS = {
    "S1_atr_reversion": {"band_k": (0.2, 1.5), "stop_k": (0.1, 1.5)},
    "S2_pivot": {},
    "S3_quantile": {"entry_q": (0.5, 0.95), "stop_q": (0.8, 0.999), "tp_q": (0.0, 0.5), "lookback": (10, 60, int)},
    "S4_trend_filtered_reversion": {"band_k": (0.2, 1.5), "stop_k": (0.1, 1.5), "tp_frac": (0.0, 1.5), "ema_period": (10, 50, int)},
    "S5_range_breakout": {"band_k": (0.2, 1.5), "target_k": (0.3, 3.0)},
    "R2_intraday_reversal": {"drop_k": (0.1, 0.8), "reb_k": (0.02, 0.3), "tp_k": (0.1, 0.8), "sl_k": (0.0, 0.3)},
    "R3_support_resistance": {"pivot_n": (2, 10, int), "stop_k": (0.1, 1.0), "tp_k": (0.2, 1.5), "max_dist": (0.5, 2.5)},
    "B1_approx_range": {"k": (0.0, 0.5), "tp": (0.05, 0.8), "sl": (0.2, 2.0), "max_run_m": (0.2, 2.0)},
}
TREND_KEYS = {"er_min": (0.0, 0.6), "er_period": (10, 40, int), "atr_period": (10, 40, int), "stop_atr": (1.0, 4.0),
              "risk_frac": (0.1, 0.6), "max_leverage": (1, 10, int), "max_hold_days": (30, 180, int)}


def range_cfg() -> dict:
    from engine.range import data as rdata
    return rdata.load_config()


def range_tunable(cfg=None) -> dict[str, str]:
    """Strategy name -> base strategy. Only plain daily strategies with a whitelist entry are tunable."""
    from engine.range.strategies import REGISTRY, base_of
    cfg = cfg or range_cfg()
    return {n: base_of(n, p) for n, p in cfg["strategies"].items()
            if "kind" not in p and base_of(n, p) in REGISTRY and p.get("enabled", True)}


def whitelist() -> dict:
    tun = range_tunable()
    return {"range": {n: {**RANGE_KEYS[b], **FILTER_KEYS} for n, b in tun.items()},
            "trend": {"members": "1-4 pairs [N(20-120), MA(10-60)]", **TREND_KEYS}}


def _check(key, val, spec):
    if isinstance(spec[0], str):
        if val not in spec:
            raise ValueError(f"{key}={val!r} is not one of {spec}")
        return val
    lo, hi = spec[0], spec[1]
    v = int(round(float(val))) if len(spec) > 2 else float(val)
    if not lo <= v <= hi:
        raise ValueError(f"{key}={val} is outside [{lo}, {hi}]")
    return v


def validate(system: str, strategy: str, params: dict) -> dict:
    """Return cleaned overrides, or raise ValueError (the message is fed back to the agent)."""
    params = params or {}
    if system == "range":
        tun = range_tunable()
        if strategy not in tun:
            raise ValueError(f"strategy {strategy} is not tunable; tunable: {', '.join(tun)}")
        allowed = {**RANGE_KEYS[tun[strategy]], **FILTER_KEYS}
        out = {}
        for k, v in params.items():
            if k not in allowed:
                raise ValueError(f"{strategy} does not accept parameter {k}; allowed: {', '.join(allowed)}")
            out[k] = _check(k, v, allowed[k])
        return out
    if system == "trend":
        out = {}
        for k, v in params.items():
            if k == "members":
                ms = [[int(a), int(b)] for a, b in v]
                if not 1 <= len(ms) <= 4 or any(not (20 <= a <= 120 and 10 <= b <= 60) for a, b in ms):
                    raise ValueError("members must be 1-4 pairs [N(20-120), MA(10-60)]")
                out[k] = ms
            elif k in TREND_KEYS:
                out[k] = _check(k, v, TREND_KEYS[k])
            else:
                raise ValueError(f"trend does not accept parameter {k}; allowed: members, {', '.join(TREND_KEYS)}")
        return out
    raise ValueError(f"unknown system {system}")


def job_key(system, strategy, overrides, variant="main") -> str:
    s = json.dumps([system, strategy, overrides, variant], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


# ---------- range worker (runs in a process pool) ----------
_W: dict = {}


def _range_init():
    from engine.range import data as rdata
    cfg = rdata.load_config()
    d = rdata.DATA_DIR
    daily = pd.read_parquet(d / "daily.parquet")
    daily["date"] = pd.to_datetime(daily.ts, unit="ms", utc=True).dt.date
    _W["cfg"], _W["daily"] = cfg, daily.set_index("date")
    _W["ctx"] = {"hourly": pd.read_parquet(d / "hourly.parquet")}
    f = pd.read_parquet(d / "funding.parquet")
    _W["funding"] = {int(t): float(r) for t, r in zip(f.ts, f.rate)}
    start, end = RANGE_SPLITS["train"][0], RANGE_SPLITS["holdout"][1]
    bars = {}
    for p in sorted(rdata.M1_DIR.glob("*.parquet")):
        dd = date.fromisoformat(p.stem)
        if start <= dd <= end:
            bars[dd] = pd.read_parquet(p)
    _W["bars"] = bars


def _range_eval(job):
    """job = (name, full_params, cost_mult) -> [(date, pnl, fees, cost_to_stop)]"""
    from engine.range.simulator import simulate_day
    from engine.range.strategies import run_strategy
    name, p, cost_mult = job
    cfg = _W["cfg"]
    if cost_mult != 1:
        cfg = copy.deepcopy(cfg)
        for k in ("maker", "taker", "slippage"):
            cfg["fees"][k] *= cost_mult
    daily, rows = _W["daily"], []
    for d, bars in _W["bars"].items():
        hist = daily[daily.index < d]
        pred = run_strategy(name, hist, float(bars.open.iloc[0]), p, _W["ctx"])
        for r in simulate_day(pred, bars, cfg, _W["funding"]):
            if r["status"] == "closed":
                sl, ep = r.get("sl"), r.get("entry_price")
                stop = abs(ep - sl) / ep if sl and ep else None          # stop distance as a fraction of notional
                cost_ratio = (r["fees"] / cfg["notional"]) / stop if stop else None
                rows.append((d, r["pnl"], r["fees"], cost_ratio))
    return rows


def _range_days():
    a, b = RANGE_SPLITS["train"][0], RANGE_SPLITS["holdout"][1]
    return [d.date() for d in pd.date_range(a, b)]


def _range_summary(rows) -> dict:
    from engine.range.summary import summarize
    out = {}
    for seg, (a, b) in RANGE_SPLITS.items():
        days = [d for d in _range_days() if a <= d <= b]
        s = summarize([(d, x) for d, x, _, _ in rows if a <= d <= b], days)
        s["fees_usd"] = round(sum(f for d, _, f, _ in rows if a <= d <= b), 1)
        cr = sorted(c for d, _, _, c in rows if a <= d <= b and c is not None)
        s["cost_to_stop_pct"] = round(100 * cr[len(cr) // 2], 1) if cr else None   # median; firm rule: <= 10%
        out[seg] = s
    return out


class RangeEvaluator:
    """Loads the 1-minute bars once, then backtests batches of proposals in parallel."""

    def __init__(self, workers: int | None = None):
        import os
        # Each worker holds a full copy of the 1-minute archive, so keep the pool small by default.
        workers = workers or int(os.environ.get("COUNCIL_WORKERS", "3"))
        self.cfg = range_cfg()
        self.ex = ProcessPoolExecutor(max_workers=workers, initializer=_range_init)
        self.cache: dict[str, dict] = {}

    def full_params(self, strategy, overrides):
        return {**self.cfg["strategies"][strategy], **overrides}

    def run(self, items: list[tuple[str, dict, float]]) -> list[dict]:
        """items = [(strategy, overrides, cost_mult)] -> one {train, valid, holdout} dict per item."""
        keys = [job_key("range", s, o, f"cost{c}") for s, o, c in items]
        todo = {k: (s, self.full_params(s, o), c) for k, (s, o, c) in zip(keys, items) if k not in self.cache}
        for k, rows in zip(todo, self.ex.map(_range_eval, list(todo.values()))):
            self.cache[k] = _range_summary(rows)
        return [self.cache[k] for k in keys]

    def close(self):
        self.ex.shutdown(cancel_futures=True)


class TrendEvaluator:
    def __init__(self):
        from engine.trend import data
        self.cfg = data.load_config()
        self.df = data.daily()
        self.cache: dict[str, dict] = {}

    def run(self, items: list[tuple[dict, float]]) -> list[dict]:
        out = []
        for overrides, cost_mult in items:
            k = job_key("trend", "TREND", overrides, f"cost{cost_mult}")
            if k not in self.cache:
                self.cache[k] = self._eval(overrides, cost_mult)
            out.append(self.cache[k])
        return out

    def _eval(self, overrides, cost_mult) -> dict:
        from engine.trend import trend
        from engine.trend.stats import stats
        cfg = copy.deepcopy(self.cfg)
        cfg["strategy"].update(overrides)
        if cost_mult != 1:
            for k in ("fee", "stop_slippage", "funding_per_day"):
                cfg["costs"][k] *= cost_mult
        t = trend.apply_concurrency(trend.backtest(self.df, cfg), cfg)
        t = t[(t.how != "open") & t.real]
        res = {}
        for seg, (a, b) in TREND_SPLITS.items():
            s = t[(t.entry_date >= a) & (t.entry_date <= b)]
            st = stats(s)
            eq = s.groupby("entry_date").pnl_usd.sum().cumsum()
            st["max_dd_usd"] = round(float((eq - eq.cummax().clip(lower=0)).min()), 0) if len(s) else 0.0
            # cost / stop: round-trip fee (incl. slippage) divided by the stop distance, median; firm rule: <= 10%
            st["cost_to_stop_pct"] = round(float((100 * cfg["costs"]["fee"] / (s.stop_pct / 100)).median()), 1) if len(s) else None
            st["median_stop_pct"] = round(float(s.stop_pct.median()), 2) if len(s) else None
            res[seg] = st
        return res


def perturb(overrides: dict) -> list[dict]:
    """Each numeric parameter moved by +/-10% (members are not perturbed)."""
    out = []
    for k, v in overrides.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0:
            for m in (0.9, 1.1):
                nv = type(v)(round(v * m)) if isinstance(v, int) else round(v * m, 4)
                if nv != v:
                    out.append({**overrides, k: nv})
    return out
