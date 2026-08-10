from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from tradingbot.data.loader import BYBIT_PAGE_LIMIT, fetch_incremental

Candle = tuple[int, float, float, float, float, float, float]


class FakeKlineClient:
    """Отдаёт заранее заданные свечи по возрастанию open_time. Никакой сети."""

    def __init__(self, candles: list[Candle]) -> None:
        self._candles = sorted(candles, key=lambda c: c[0])
        self.calls: list[int] = []

    def get_kline(
        self,
        *,
        category: str,
        symbol: str,
        interval: str,
        start_ms: int,
        limit: int = BYBIT_PAGE_LIMIT,
    ) -> list[list[str]]:
        self.calls.append(start_ms)
        page = [c for c in self._candles if c[0] >= start_ms][:limit]
        return [[str(v) for v in c] for c in page]


def _hourly_candles(start: datetime, count: int) -> list[Candle]:
    out: list[Candle] = []
    for i in range(count):
        ts = start + timedelta(hours=i)
        ms = int(ts.timestamp() * 1000)
        out.append((ms, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 10.0, 1000.0))
    return out


def test_backfill_from_empty_cache(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    client = FakeKlineClient(_hourly_candles(start, 5))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    df = fetch_incremental(
        client,
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=5),
    )

    assert len(df) == 5
    assert storage_path.exists()


def test_incremental_fetch_only_new_candles(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    all_candles = _hourly_candles(start, 10)
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    client1 = FakeKlineClient(all_candles[:5])
    fetch_incremental(
        client1,
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=5),
    )

    client2 = FakeKlineClient(all_candles)
    df = fetch_incremental(
        client2,
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=10),
    )

    assert len(df) == 10
    expected_first_call = int((start + timedelta(hours=5)).timestamp() * 1000)
    assert client2.calls[0] == expected_first_call


def test_dedup_on_overlap(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    fetch_incremental(
        FakeKlineClient(candles),
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=5),
    )

    df = fetch_incremental(
        FakeKlineClient(candles),
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=5),
    )

    assert len(df) == 5
    assert df["open_time"].is_unique


def test_no_new_data_does_not_touch_storage_file(tmp_path: Path) -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    fetch_incremental(
        FakeKlineClient(candles),
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=5),
    )
    mtime_before = storage_path.stat().st_mtime_ns

    fetch_incremental(
        FakeKlineClient([]),
        category="linear",
        symbol="BTCUSDT",
        interval="60",
        timeframe="1h",
        storage_path=storage_path,
        backfill_start=date(2024, 1, 1),
        now=start + timedelta(hours=5),
    )

    assert storage_path.stat().st_mtime_ns == mtime_before
