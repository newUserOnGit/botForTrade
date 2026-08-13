from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from tradingbot.strategy.base import Strategy


class EmaCrossParams(BaseModel):
    fast_period: int = Field(gt=0)
    slow_period: int = Field(gt=0)
    trend_filter_period: int = Field(gt=0)

    @field_validator("slow_period")
    @classmethod
    def _slow_greater_than_fast(cls, v: int, info: ValidationInfo) -> int:
        fast = info.data.get("fast_period")
        if fast is not None and v <= fast:
            raise ValueError("slow_period должен быть больше fast_period")
        return v

    @field_validator("trend_filter_period")
    @classmethod
    def _trend_filter_greater_than_slow(cls, v: int, info: ValidationInfo) -> int:
        slow = info.data.get("slow_period")
        if slow is not None and v <= slow:
            raise ValueError("trend_filter_period должен быть больше slow_period")
        return v


def load_ema_cross_params(path: Path) -> EmaCrossParams:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return EmaCrossParams.model_validate(raw["params"])


class EmaCrossStrategy(Strategy):
    """Трендовая стратегия на пересечении двух EMA с фильтром по долгосрочному тренду.

    Вход в long — EMA(fast) пересекает EMA(slow) снизу вверх при цене выше EMA(trend_filter).
    Вход в short — зеркально, пересечение вниз при цене ниже EMA(trend_filter).
    Выход — цена закрытия пересекает EMA(slow) против направления открытой позиции.
    Стоп-лоссов и сайзинга здесь нет намеренно — это отдельный модуль risk/ (Фаза 5).
    """

    def __init__(self, params: EmaCrossParams) -> None:
        super().__init__()
        self.params = params

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"]
        p = self.params
        return pd.DataFrame(
            {
                "ema_fast": close.ewm(span=p.fast_period, adjust=False).mean(),
                "ema_slow": close.ewm(span=p.slow_period, adjust=False).mean(),
                "ema_trend": close.ewm(span=p.trend_filter_period, adjust=False).mean(),
            }
        )

    def entry_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        fast, slow, trend = ind["ema_fast"], ind["ema_slow"], ind["ema_trend"]
        cross_up = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        cross_down = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        long_entry = cross_up & (df["close"] > trend)
        short_entry = cross_down & (df["close"] < trend)
        return long_entry.fillna(False), short_entry.fillna(False)

    def exit_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        close, slow = df["close"], ind["ema_slow"]
        long_exit = close < slow
        short_exit = close > slow
        return long_exit.fillna(False), short_exit.fillna(False)
