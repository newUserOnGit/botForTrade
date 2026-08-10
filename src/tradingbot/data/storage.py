from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

OHLCV_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "turnover"]

DEFAULT_SCHEMA_PATH = Path("db/schema.sql")


def empty_ohlcv_df() -> pd.DataFrame:
    df = pd.DataFrame(columns=OHLCV_COLUMNS)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    for col in OHLCV_COLUMNS[1:]:
        df[col] = df[col].astype("float64")
    return df


def read_ohlcv_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        return empty_ohlcv_df()
    df = pd.read_parquet(path)
    return df[OHLCV_COLUMNS]


def write_ohlcv_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df[OHLCV_COLUMNS].sort_values("open_time").reset_index(drop=True)
    ordered.to_parquet(path, index=False)


def init_db(db_path: Path, schema_path: Path = DEFAULT_SCHEMA_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        conn.commit()
    finally:
        conn.close()
