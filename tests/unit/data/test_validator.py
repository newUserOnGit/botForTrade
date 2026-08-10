from __future__ import annotations

import pandas as pd

from tradingbot.data.validator import validate_ohlcv

_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "turnover"]


def _make_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=_COLUMNS)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    return df


def _candle(
    ts: str | pd.Timestamp, o: float, h: float, low: float, c: float, v: float = 1.0
) -> dict[str, object]:
    return {
        "open_time": ts,
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": v,
        "turnover": v * c,
    }


def test_clean_data_passes() -> None:
    rows = [
        _candle(f"2024-01-01T{h:02d}:00:00Z", 100 + h, 101 + h, 99 + h, 100.5 + h)
        for h in range(24)
    ]
    report = validate_ohlcv(_make_df(rows), symbol="BTCUSDT", timeframe="1h")

    assert report.is_clean
    assert report.total_candles == 24
    assert report.duplicate_count == 0
    assert report.gaps == []
    assert report.anomalies == []


def test_detects_gap() -> None:
    rows = [
        _candle("2024-01-01T00:00:00Z", 100, 101, 99, 100.5),
        _candle("2024-01-01T01:00:00Z", 100, 101, 99, 100.5),
        # пропуск 02:00 и 03:00
        _candle("2024-01-01T04:00:00Z", 100, 101, 99, 100.5),
    ]
    report = validate_ohlcv(_make_df(rows), symbol="BTCUSDT", timeframe="1h")

    assert not report.is_clean
    assert len(report.gaps) == 1
    assert report.gaps[0].missing_candles == 2
    assert report.missing_candles_total == 2


def test_detects_duplicates() -> None:
    rows = [
        _candle("2024-01-01T00:00:00Z", 100, 101, 99, 100.5),
        _candle("2024-01-01T00:00:00Z", 100, 101, 99, 100.5),
        _candle("2024-01-01T01:00:00Z", 100, 101, 99, 100.5),
    ]
    report = validate_ohlcv(_make_df(rows), symbol="BTCUSDT", timeframe="1h")

    assert not report.is_clean
    assert report.duplicate_count == 1


def test_detects_zero_volume() -> None:
    rows = [
        _candle("2024-01-01T00:00:00Z", 100, 101, 99, 100.5, v=0.0),
        _candle("2024-01-01T01:00:00Z", 100, 101, 99, 100.5, v=5.0),
    ]
    report = validate_ohlcv(_make_df(rows), symbol="BTCUSDT", timeframe="1h")

    assert len(report.zero_volume_timestamps) == 1


def test_detects_structural_anomaly_high_below_low() -> None:
    rows = [_candle(f"2024-01-01T{h:02d}:00:00Z", 100, 101, 99, 100.5) for h in range(5)]
    rows[2] = _candle("2024-01-01T02:00:00Z", 100, 90, 99, 100.5)  # high < low
    report = validate_ohlcv(_make_df(rows), symbol="BTCUSDT", timeframe="1h")

    assert not report.is_clean
    assert any("структурное" in a.reason for a in report.anomalies)


def test_detects_statistical_outlier() -> None:
    base = pd.Timestamp("2024-01-01T00:00:00Z")
    hours = [base + pd.Timedelta(hours=h) for h in range(30)]
    rows = [_candle(ts, 100, 101, 99, 100.0) for ts in hours]
    rows[15] = _candle(hours[15], 100, 500, 99, 480.0)
    report = validate_ohlcv(
        _make_df(rows), symbol="BTCUSDT", timeframe="1h", anomaly_return_std=3.0
    )

    assert any(a.open_time == hours[15] and a.severity == "statistical" for a in report.anomalies)
    # статистический выброс — это сигнал на ручной просмотр, а не повод валить пайплайн
    assert report.is_clean


def test_empty_df_reports_zero_candles() -> None:
    report = validate_ohlcv(_make_df([]), symbol="BTCUSDT", timeframe="1h")

    assert report.total_candles == 0
    assert report.is_clean
