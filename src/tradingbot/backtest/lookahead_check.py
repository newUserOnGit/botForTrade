from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from tradingbot.backtest.engine import Signal, SignalGenerator


@dataclass(frozen=True)
class LookaheadMismatch:
    index: int
    open_time: pd.Timestamp
    truncated_at: int
    signal_full: Signal
    signal_truncated: Signal


@dataclass(frozen=True)
class LookaheadCheckResult:
    mismatches: list[LookaheadMismatch] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches


def find_lookahead_bias(
    strategy: SignalGenerator,
    df: pd.DataFrame,
    *,
    warmup_bars: int = 0,
    num_checkpoints: int = 5,
    lookback_bars: int = 50,
) -> LookaheadCheckResult:
    """Ищет look-ahead bias: прогоняет стратегию на полном df и на нескольких урезанных
    версиях (df.iloc[:cutoff]) и сравнивает сигналы для одних и тех же индексов.

    Корректная стратегия использует для generate(df, i) только df.iloc[: i + 1], поэтому
    её сигнал на баре i не должен зависеть от того, сколько баров есть после i. Расхождение
    между "полным" и "урезанным" сигналом для одного и того же i означает, что стратегия
    подсмотрела в будущее.
    """
    n = len(df)
    if n <= warmup_bars + 1:
        return LookaheadCheckResult()

    usable = n - warmup_bars
    step = max(usable // (num_checkpoints + 1), 1)
    checkpoints = sorted(
        {
            warmup_bars + step * k
            for k in range(1, num_checkpoints + 1)
            if warmup_bars + step * k < n
        }
    )

    full_signal_cache: dict[int, Signal] = {}
    mismatches: list[LookaheadMismatch] = []

    for cutoff in checkpoints:
        truncated = df.iloc[:cutoff].reset_index(drop=True)
        start = max(warmup_bars, cutoff - lookback_bars)
        for i in range(start, cutoff):
            if i not in full_signal_cache:
                full_signal_cache[i] = strategy.generate(df, i)
            signal_full = full_signal_cache[i]
            signal_truncated = strategy.generate(truncated, i)
            if signal_full != signal_truncated:
                mismatches.append(
                    LookaheadMismatch(
                        index=i,
                        open_time=df["open_time"].iloc[i],
                        truncated_at=cutoff,
                        signal_full=signal_full,
                        signal_truncated=signal_truncated,
                    )
                )

    return LookaheadCheckResult(mismatches=mismatches)
