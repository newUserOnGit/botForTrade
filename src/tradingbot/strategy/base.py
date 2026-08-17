from __future__ import annotations

from abc import ABC, abstractmethod
from typing import cast

import numpy as np
import pandas as pd

from tradingbot.backtest.engine import Signal


class Strategy(ABC):
    """Базовый класс стратегии: indicators -> entry/exit -> позиция.

    generate(df, i) обязан быть чистой функцией от (df, i): один и тот же df (тот же
    объект) и индекс всегда дают один и тот же результат, независимо от порядка вызовов.
    Это критично для движка бэктеста (backtest.engine) и для детектора look-ahead bias
    (backtest.lookahead_check), который вызывает generate() вперемешку на полном df и на
    урезанных срезах.

    Реализовано так: индикаторы и sticky-позиция (держим направление, пока не сработает
    exit) считаются один раз векторно на весь df и кэшируются по id(df); generate()
    только читает готовое значение. Пересчёт происходит заново для любого нового объекта
    df — в том числе для df.iloc[:cutoff], который использует find_lookahead_bias.
    """

    def __init__(self) -> None:
        self._cache_id: int | None = None
        self._positions: pd.Series | None = None
        self._indicators_cache: pd.DataFrame | None = None

    @abstractmethod
    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Векторно считает индикаторы по всему df.

        Разрешены только каузальные операции (rolling/ewm/diff/shift(N >= 0)) — значение
        индикатора в строке i обязано зависеть только от df.iloc[: i + 1]. Иначе это
        look-ahead bias, и find_lookahead_bias его поймает.
        """

    @abstractmethod
    def entry_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Возвращает (long_entry, short_entry) — булевы Series моментальных событий входа."""

    @abstractmethod
    def exit_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Возвращает (long_exit, short_exit) — булевы Series условий выхода для каждой стороны.

        Проверяются только пока соответствующая позиция открыта — сигнал short_exit,
        например, игнорируется, если текущая позиция long или flat.
        """

    def stop_distance(self, df: pd.DataFrame, i: int) -> float | None:
        """Дистанция стопа в ценовых единицах для сигнала на баре i (например,
        ATR-based) — переопределяется стратегиями с адаптивным стопом (см.
        DonchianBreakoutStrategy). По умолчанию None: RiskManager.plan_position
        использует фиксированный stop_loss_pct из config/risk.yaml, как раньше —
        это чисто аддитивное расширение, не меняет поведение существующих стратегий
        (EmaCrossStrategy её не переопределяет)."""
        return None

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        self._ensure_cache(df)
        assert self._positions is not None
        return cast(Signal, self._positions.iat[i])

    def _ensure_cache(self, df: pd.DataFrame) -> None:
        if self._cache_id != id(df):
            self._indicators_cache = self.indicators(df)
            self._positions = self._compute_positions(df, self._indicators_cache)
            self._cache_id = id(df)

    def _compute_positions(self, df: pd.DataFrame, ind: pd.DataFrame) -> pd.Series:
        """Собирает sticky-позицию одним проходом.

        Реализовано через сырые numpy-массивы, а не pandas .iat[] построчно — на 50k+
        баров построчный доступ через pandas на порядок медленнее (look-ahead checker
        гоняет этот пересчёт несколько раз на урезанных срезах, разница ощутима).
        """
        long_entry, short_entry = self.entry_signals(df, ind)
        long_exit, short_exit = self.exit_signals(df, ind)

        long_entry_arr = long_entry.to_numpy(dtype=bool)
        short_entry_arr = short_entry.to_numpy(dtype=bool)
        long_exit_arr = long_exit.to_numpy(dtype=bool)
        short_exit_arr = short_exit.to_numpy(dtype=bool)

        n = len(df)
        positions = np.empty(n, dtype=object)
        current: Signal = "flat"
        for i in range(n):
            should_exit = (current == "long" and long_exit_arr[i]) or (
                current == "short" and short_exit_arr[i]
            )
            if should_exit:
                current = "flat"
            if current == "flat" and long_entry_arr[i]:
                current = "long"
            elif current == "flat" and short_entry_arr[i]:
                current = "short"
            positions[i] = current
        return pd.Series(positions, index=df.index, dtype=object)
