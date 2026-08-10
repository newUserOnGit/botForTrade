from __future__ import annotations

import pandas as pd

from tradingbot.backtest.engine import Signal
from tradingbot.backtest.lookahead_check import find_lookahead_bias


def _make_df(n: int) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=n, freq="h")
    close = [100.0 + (i % 7) - (i % 3) for i in range(n)]
    return pd.DataFrame(
        {
            "open_time": idx,
            "open": close,
            "high": [c + 1 for c in close],
            "low": [c - 1 for c in close],
            "close": close,
            "volume": [1.0] * n,
            "turnover": close,
        }
    )


class CleanSmaCross:
    """Смотрит только на df.iloc[: i + 1] — эталон стратегии без look-ahead bias."""

    def __init__(self, fast: int = 3, slow: int = 8) -> None:
        self.fast = fast
        self.slow = slow

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        window = df["close"].iloc[: i + 1]
        if len(window) < self.slow:
            return "flat"
        fast_ma = window.tail(self.fast).mean()
        slow_ma = window.tail(self.slow).mean()
        return "long" if fast_ma > slow_ma else "short"


class LeakyStrategy:
    """Специально подглядывает в последний бар всего df — классический look-ahead баг."""

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        future_close = df["close"].iloc[-1]
        return "long" if future_close > df["close"].iloc[i] else "short"


def test_clean_strategy_passes_lookahead_check() -> None:
    df = _make_df(200)

    result = find_lookahead_bias(CleanSmaCross(), df, num_checkpoints=5, lookback_bars=30)

    assert result.passed
    assert result.mismatches == []


def test_leaky_strategy_fails_lookahead_check() -> None:
    df = _make_df(200)

    result = find_lookahead_bias(LeakyStrategy(), df, num_checkpoints=5, lookback_bars=30)

    assert not result.passed
    assert len(result.mismatches) > 0
    mismatch = result.mismatches[0]
    assert mismatch.signal_full != mismatch.signal_truncated
