from __future__ import annotations

import pandas as pd

from tradingbot.strategy.base import Strategy


class ScriptedSignalStrategy(Strategy):
    """Тестовый двойник: entry/exit заданы явными булевыми списками по индексу."""

    def __init__(
        self,
        long_entry: list[bool],
        short_entry: list[bool],
        long_exit: list[bool],
        short_exit: list[bool],
    ) -> None:
        super().__init__()
        self._long_entry = long_entry
        self._short_entry = short_entry
        self._long_exit = long_exit
        self._short_exit = short_exit
        self.indicators_calls = 0

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        self.indicators_calls += 1
        return pd.DataFrame(index=df.index)

    def entry_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        idx = df.index
        return pd.Series(self._long_entry, index=idx), pd.Series(self._short_entry, index=idx)

    def exit_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        idx = df.index
        return pd.Series(self._long_exit, index=idx), pd.Series(self._short_exit, index=idx)


def _df(n: int) -> pd.DataFrame:
    return pd.DataFrame({"close": [100.0] * n})


def test_sticky_position_from_entry_to_exit() -> None:
    n = 6
    long_entry = [False, True, False, False, False, False]
    long_exit = [False, False, False, False, True, False]
    strategy = ScriptedSignalStrategy(long_entry, [False] * n, long_exit, [False] * n)
    df = _df(n)

    positions = [strategy.generate(df, i) for i in range(n)]

    assert positions == ["flat", "long", "long", "long", "flat", "flat"]


def test_exit_only_applies_to_matching_side() -> None:
    n = 5
    long_entry = [True, False, False, False, False]
    long_exit = [False, False, False, False, True]
    short_exit = [False, False, True, False, False]  # должен игнорироваться — позиция long
    strategy = ScriptedSignalStrategy(long_entry, [False] * n, long_exit, short_exit)
    df = _df(n)

    positions = [strategy.generate(df, i) for i in range(n)]

    assert positions == ["long", "long", "long", "long", "flat"]


def test_indicators_computed_once_per_df_object() -> None:
    n = 5
    strategy = ScriptedSignalStrategy([False] * n, [False] * n, [False] * n, [False] * n)
    df = _df(n)

    strategy.generate(df, 3)
    strategy.generate(df, 0)
    strategy.generate(df, 4)

    assert strategy.indicators_calls == 1


def test_indicators_recomputed_for_new_df_object() -> None:
    n = 5
    strategy = ScriptedSignalStrategy([False] * n, [False] * n, [False] * n, [False] * n)
    df1 = _df(n)
    df2 = _df(n)

    strategy.generate(df1, 0)
    strategy.generate(df2, 0)

    assert strategy.indicators_calls == 2


def test_generate_result_independent_of_call_order() -> None:
    n = 6
    long_entry = [False, True, False, False, False, False]
    df = _df(n)

    strategy_sequential = ScriptedSignalStrategy(long_entry, [False] * n, [False] * n, [False] * n)
    result_sequential = [strategy_sequential.generate(df, i) for i in range(n)]

    strategy_shuffled = ScriptedSignalStrategy(long_entry, [False] * n, [False] * n, [False] * n)
    order = [5, 0, 3, 1, 4, 2]
    unordered = {i: strategy_shuffled.generate(df, i) for i in order}
    result_shuffled = [unordered[i] for i in range(n)]

    assert result_sequential == result_shuffled
