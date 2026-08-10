from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from tradingbot.data.storage import empty_ohlcv_df, init_db, read_ohlcv_parquet, write_ohlcv_parquet


def test_write_read_roundtrip(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "open_time": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"], utc=True
            ),
            "open": [100.0, 101.0],
            "high": [102.0, 103.0],
            "low": [99.0, 100.0],
            "close": [101.0, 102.0],
            "volume": [10.0, 20.0],
            "turnover": [1000.0, 2000.0],
        }
    )
    path = tmp_path / "BTCUSDT_1h.parquet"
    write_ohlcv_parquet(df, path)

    loaded = read_ohlcv_parquet(path)
    assert len(loaded) == 2
    assert list(loaded.columns) == list(df.columns)
    assert loaded["open_time"].is_monotonic_increasing


def test_read_missing_file_returns_empty(tmp_path: Path) -> None:
    loaded = read_ohlcv_parquet(tmp_path / "missing.parquet")
    assert loaded.empty
    assert list(loaded.columns) == list(empty_ohlcv_df().columns)


def test_init_db_creates_expected_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))

    conn = sqlite3.connect(db_path)
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        conn.close()

    assert {"trades", "positions", "equity_snapshots"} <= tables
