"""Daily BTC-USDT-SWAP bars for the trend system.

The repository ships a frozen snapshot (public OKX market data, no API key needed) so that every
experiment is reproducible. All times are UTC; a trading day starts at 00:00 UTC.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "data" / "snapshot" / "trend_daily.parquet"


def load_config() -> dict:
    with open(Path(__file__).resolve().parent / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def daily() -> pd.DataFrame:
    """Closed UTC daily bars with columns ts/open/high/low/close/date."""
    cfg = load_config()
    start_ms = int(pd.Timestamp(cfg["history_start"], tz="UTC").timestamp() * 1000)
    df = pd.read_parquet(SNAPSHOT)
    df = df[df.ts >= start_ms].sort_values("ts").reset_index(drop=True)
    df["date"] = pd.to_datetime(df.ts, unit="ms")
    return df
