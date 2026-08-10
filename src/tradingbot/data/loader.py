from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Protocol, TypedDict

import pandas as pd
from pybit.unified_trading import HTTP

from tradingbot.data.interval import timeframe_delta
from tradingbot.data.storage import read_ohlcv_parquet, write_ohlcv_parquet

BYBIT_PAGE_LIMIT = 1000


class OhlcvRow(TypedDict):
    open_time: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float


class KlineClient(Protocol):
    """Контракт клиента kline-эндпоинта. Позволяет подменять биржу фейком в тестах."""

    def get_kline(
        self,
        *,
        category: str,
        symbol: str,
        interval: str,
        start_ms: int,
        limit: int = BYBIT_PAGE_LIMIT,
    ) -> list[list[str]]: ...


class BybitKlineClient:
    """Обёртка над публичным kline-эндпоинтом pybit. API-ключи не нужны — данные публичные."""

    def __init__(self, testnet: bool = False) -> None:
        self._http = HTTP(testnet=testnet)

    def get_kline(
        self,
        *,
        category: str,
        symbol: str,
        interval: str,
        start_ms: int,
        limit: int = BYBIT_PAGE_LIMIT,
    ) -> list[list[str]]:
        resp = self._http.get_kline(
            category=category,
            symbol=symbol,
            interval=interval,
            start=start_ms,
            limit=limit,
        )
        result: list[list[str]] = resp["result"]["list"]
        return result


def _parse_kline_row(row: list[str]) -> OhlcvRow:
    return OhlcvRow(
        open_time=pd.Timestamp(int(row[0]), unit="ms", tz="UTC"),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        turnover=float(row[6]),
    )


def fetch_incremental(
    client: KlineClient,
    *,
    category: str,
    symbol: str,
    interval: str,
    timeframe: str,
    storage_path: Path,
    backfill_start: date,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Дозагружает свечи начиная с последней сохранённой (или backfill_start для пустого кэша).

    Пагинирует вперёд по времени до текущего момента, дедуплицирует по open_time и
    перезаписывает parquet только если появились новые данные. Возвращает полный
    объединённый DataFrame (существующие данные + новые).
    """
    now = now or datetime.now(UTC)
    delta = timeframe_delta(timeframe)
    step_ms = int(delta.total_seconds() * 1000)

    existing = read_ohlcv_parquet(storage_path)
    if not existing.empty:
        start_ms = int(existing["open_time"].max().timestamp() * 1000) + step_ms
    else:
        start_dt = datetime(
            backfill_start.year, backfill_start.month, backfill_start.day, tzinfo=UTC
        )
        start_ms = int(start_dt.timestamp() * 1000)

    end_ms = int(now.timestamp() * 1000)

    new_rows: list[OhlcvRow] = []
    cursor = start_ms
    while cursor <= end_ms:
        batch = client.get_kline(
            category=category,
            symbol=symbol,
            interval=interval,
            start_ms=cursor,
            limit=BYBIT_PAGE_LIMIT,
        )
        if not batch:
            break

        cursor_ts = pd.Timestamp(cursor, unit="ms", tz="UTC")
        parsed = [_parse_kline_row(row) for row in batch]
        parsed = [row for row in parsed if row["open_time"] >= cursor_ts]
        if not parsed:
            break

        new_rows.extend(parsed)
        max_open_time = max(row["open_time"] for row in parsed)
        next_cursor = int(max_open_time.timestamp() * 1000) + step_ms
        if next_cursor <= cursor:
            break  # защита от зацикливания, если биржа вернула тот же кадр повторно
        cursor = next_cursor

        if len(parsed) < BYBIT_PAGE_LIMIT:
            break

    if not new_rows:
        return existing

    combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    combined = (
        combined.drop_duplicates(subset="open_time", keep="last")
        .sort_values("open_time")
        .reset_index(drop=True)
    )
    write_ohlcv_parquet(combined, storage_path)
    return combined
