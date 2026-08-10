from __future__ import annotations

from datetime import timedelta

# Наши таймфреймы -> строка интервала Bybit v5 kline API
TIMEFRAME_TO_BYBIT_INTERVAL: dict[str, str] = {
    "1m": "1",
    "3m": "3",
    "5m": "5",
    "15m": "15",
    "30m": "30",
    "1h": "60",
    "2h": "120",
    "4h": "240",
    "6h": "360",
    "12h": "720",
    "1d": "D",
    "1w": "W",
}

TIMEFRAME_TO_TIMEDELTA: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "3m": timedelta(minutes=3),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "2h": timedelta(hours=2),
    "4h": timedelta(hours=4),
    "6h": timedelta(hours=6),
    "12h": timedelta(hours=12),
    "1d": timedelta(days=1),
    "1w": timedelta(weeks=1),
}


def bybit_interval(timeframe: str) -> str:
    try:
        return TIMEFRAME_TO_BYBIT_INTERVAL[timeframe]
    except KeyError as exc:
        raise ValueError(f"неподдерживаемый таймфрейм: {timeframe!r}") from exc


def timeframe_delta(timeframe: str) -> timedelta:
    try:
        return TIMEFRAME_TO_TIMEDELTA[timeframe]
    except KeyError as exc:
        raise ValueError(f"неподдерживаемый таймфрейм: {timeframe!r}") from exc
