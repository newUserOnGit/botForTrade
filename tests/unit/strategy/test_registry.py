from __future__ import annotations

from pathlib import Path

import pytest

from tradingbot.strategy.donchian_breakout import DonchianBreakoutStrategy
from tradingbot.strategy.ema_cross import EmaCrossStrategy
from tradingbot.strategy.registry import load_strategy


def test_load_strategy_ema_cross() -> None:
    strategy, warmup_bars = load_strategy(Path("config/strategies/example_ma_cross.yaml"))

    assert isinstance(strategy, EmaCrossStrategy)
    assert warmup_bars == strategy.params.trend_filter_period


def test_load_strategy_donchian_breakout() -> None:
    strategy, warmup_bars = load_strategy(Path("config/strategies/donchian_breakout.yaml"))

    assert isinstance(strategy, DonchianBreakoutStrategy)
    assert warmup_bars == strategy.params.warmup_bars


def test_load_strategy_unknown_name_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("name: does_not_exist\nparams: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does_not_exist"):
        load_strategy(path)
