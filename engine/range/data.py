"""OKX public market data downloads + local cache (no API key required).

All times are UTC; trading days start at UTC 00:00.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yaml

BASE = "https://www.okx.com"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parents[1] / "data" / "snapshot" / "range"
M1_DIR = DATA_DIR / "1m"
DAY_MS = 86_400_000

_session = requests.Session()
_lock = threading.Lock()
_last_call = [0.0]
MIN_INTERVAL = 0.11  # OKX history-candles: 20 req / 2s


def _throttle():
    with _lock:
        wait = _last_call[0] + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get(path: str, params: dict, retries: int = 5) -> list:
    for i in range(retries):
        try:
            _throttle()
            r = _session.get(BASE + path, params=params, timeout=15)
            j = r.json()
            if j.get("code") == "0":
                return j["data"]
            if j.get("code") == "50011":  # rate limit
                time.sleep(1 + i)
                continue
            raise RuntimeError(f"OKX error {j}")
        except (requests.RequestException, ValueError):
            if i == retries - 1:
                raise
            time.sleep(1 + i)
    raise RuntimeError(f"OKX request failed: {path} {params}")


def day_start_ms(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


def _to_df(rows: list) -> pd.DataFrame:
    df = pd.DataFrame([r[:5] for r in rows], columns=["ts", "open", "high", "low", "close"])
    df = df.astype({"ts": "int64", "open": float, "high": float, "low": float, "close": float})
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def _fetch_candles(inst: str, bar: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch candles in [start_ms, end_ms), paging from newest to oldest."""
    rows, after = [], end_ms
    while True:
        batch = _get("/api/v5/market/history-candles",
                     {"instId": inst, "bar": bar, "after": after, "limit": 100})
        if not batch:
            break
        rows += batch
        oldest = int(batch[-1][0])
        if oldest <= start_ms:
            break
        after = oldest
    if not rows:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close"])
    df = _to_df(rows)
    return df[(df.ts >= start_ms) & (df.ts < end_ms)].reset_index(drop=True)


# ---------- Daily candles ----------
def get_daily(inst: str, days: int) -> pd.DataFrame:
    """Return the latest `days` closed UTC daily candles, indexed by date."""
    cache = DATA_DIR / "daily.parquet"
    end = day_start_ms(utc_today())
    start = end - days * DAY_MS
    df = pd.read_parquet(cache) if cache.exists() else None
    if df is None or df.ts.min() > start:
        df = _fetch_candles(inst, "1Dutc", start, end)
        df.to_parquet(cache)
    elif df.ts.max() < end - DAY_MS:
        new = _fetch_candles(inst, "1Dutc", int(df.ts.max()) + DAY_MS, end)
        df = pd.concat([df, new]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        df.to_parquet(cache)
    df = df[(df.ts >= start) & (df.ts < end)].copy()
    df["date"] = pd.to_datetime(df.ts, unit="ms", utc=True).dt.date
    return df.set_index("date")


# ---------- 1-hour candles ----------
def get_hourly(inst: str, days: int) -> pd.DataFrame:
    """Hourly candles for the last `days` days (before UTC 00:00 today)."""
    cache = DATA_DIR / "hourly.parquet"
    end = day_start_ms(utc_today())
    start = end - days * DAY_MS
    df = pd.read_parquet(cache) if cache.exists() else None
    if df is None or df.ts.min() > start:
        df = _fetch_candles(inst, "1H", start, end)
        df.to_parquet(cache)
    elif df.ts.max() < end - 3_600_000:
        new = _fetch_candles(inst, "1H", int(df.ts.max()) + 3_600_000, end)
        df = pd.concat([df, new]).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        df.to_parquet(cache)
    return df[(df.ts >= start) & (df.ts < end)].reset_index(drop=True)


# ---------- 1-minute candles ----------
def get_1m_day(inst: str, d: date) -> pd.DataFrame:
    """Get 1-minute candles for a UTC day. Cache completed days; return today's data so far."""
    M1_DIR.mkdir(parents=True, exist_ok=True)
    path = M1_DIR / f"{d.isoformat()}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    s = day_start_ms(d)
    complete = d < utc_today()
    if complete:
        df = _fetch_candles(inst, "1m", s, s + DAY_MS)
        if len(df) >= 1400:  # Cache only complete days (occasional missing bars allowed)
            df.to_parquet(path)
        return df
    return get_1m_intraday(inst, d)


def get_1m_intraday(inst: str, d: date) -> pd.DataFrame:
    """Today's 1-minute candles so far (including the last, still-open candle)."""
    s = day_start_ms(d)
    now_ms = int(time.time() * 1000) + 60_000
    recent = _to_df(_get("/api/v5/market/candles", {"instId": inst, "bar": "1m", "limit": 300}))
    oldest = int(recent.ts.min()) if len(recent) else now_ms
    if oldest > s:
        older = _fetch_candles(inst, "1m", s, oldest)
        recent = pd.concat([older, recent]).drop_duplicates("ts").sort_values("ts")
    return recent[recent.ts >= s].reset_index(drop=True)


# ---------- Funding rates ----------
def get_funding(inst: str, start_ms: int) -> dict[int, float]:
    """{fundingTime_ms: rate}; OKX provides only about 3 months of history; older data uses defaults."""
    cache = DATA_DIR / "funding.parquet"
    try:
        old = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["ts", "rate"])
    except Exception:  # Corrupt cache -> download again
        old = pd.DataFrame(columns=["ts", "rate"])
    rows, after = [], ""
    while True:
        params = {"instId": inst, "limit": 100}
        if after:
            params["after"] = after
        batch = _get("/api/v5/public/funding-rate-history", params)
        if not batch:
            break
        rows += [(int(b["fundingTime"]), float(b["realizedRate"] or b["fundingRate"])) for b in batch]
        after = batch[-1]["fundingTime"]
        if int(after) <= start_ms or (len(old) and int(after) <= old.ts.max()):
            break
    new = pd.DataFrame(rows, columns=["ts", "rate"])
    df = pd.concat([old, new]).drop_duplicates("ts").sort_values("ts")
    tmp = cache.with_suffix(f".{threading.get_ident()}.tmp")
    df.to_parquet(tmp)
    tmp.replace(cache)  # Atomic write prevents file corruption from concurrent processes
    return dict(zip(df.ts.astype("int64"), df.rate.astype(float)))


def get_price(inst: str) -> float:
    return float(_get("/api/v5/market/ticker", {"instId": inst})[0]["last"])


def prefetch_1m(inst: str, days: list[date], log=print) -> None:
    todo = [d for d in days if not (M1_DIR / f"{d.isoformat()}.parquet").exists()]
    log(f"  Need to download {len(todo)} days of 1m data ({len(days) - len(todo)} days cached)")
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, _ in enumerate(ex.map(lambda d: get_1m_day(inst, d), todo), 1):
            if i % 20 == 0 or i == len(todo):
                log(f"  1m data {i}/{len(todo)}")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    n = cfg["backtest_days"]
    today = utc_today()
    prefetch_1m(cfg["symbol"], [today - timedelta(days=i) for i in range(n, 0, -1)])
