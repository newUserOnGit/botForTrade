from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from tradingbot.strategy.base import Strategy


class DonchianBreakoutParams(BaseModel):
    """Параметры адаптированы из внешней спецификации (см. чат) под уже существующую
    архитектуру: Bybit USDT Perpetual 1x (не спот) — поэтому стратегия симметрична
    long/short, в отличие от оригинала (спот, только long). Числовые дефолты режим-
    фильтра (atr_pct_min/max) считались в спецификации под 15-минутный таймфрейм;
    на текущем 1h они могут требовать перекалибровки по факту бэктеста."""

    slow_ema_period: int = Field(gt=0)  # тренд-контекст: close выше/ниже EMA(slow)
    fast_ema_period: int = Field(gt=0)  # для структурного выхода: пересечение с EMA(slow)
    adx_period: int = Field(gt=0)
    adx_threshold: float = Field(gt=0)
    atr_period: int = Field(gt=0)
    atr_pct_min: float = Field(ge=0)
    atr_pct_max: float = Field(gt=0)
    donchian_period: int = Field(gt=0)
    breakout_buffer_atr_mult: float = Field(ge=0)
    volume_avg_period: int = Field(gt=0)
    volume_mult_threshold: float = Field(gt=0)
    atr_stop_mult: float = Field(gt=0)  # множитель ATR для стоп-лосса (RiskManager.plan_position)

    @property
    def warmup_bars(self) -> int:
        """Число баров прогрева индикаторов — самый долгий rolling/ewm период плюс
        запас на shift(1) в Donchian/объёме."""
        return (
            max(
                self.slow_ema_period,
                self.fast_ema_period,
                self.adx_period,
                self.atr_period,
                self.donchian_period,
                self.volume_avg_period,
            )
            + 1
        )


def load_donchian_breakout_params(path: Path) -> DonchianBreakoutParams:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DonchianBreakoutParams.model_validate(raw["params"])


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    return _wilder_smooth(_true_range(df), period)


def _adx(df: pd.DataFrame, period: int) -> pd.Series:
    """Wilder's ADX. +DM/-DM берутся только из направленного движения текущего бара
    относительно предыдущего (diff/shift) — каузально, без заглядывания вперёд."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index
    )

    smoothed_tr = _wilder_smooth(_true_range(df), period)
    smoothed_plus_dm = _wilder_smooth(plus_dm, period)
    smoothed_minus_dm = _wilder_smooth(minus_dm, period)

    plus_di = 100 * smoothed_plus_dm / smoothed_tr.replace(0, np.nan)
    minus_di = 100 * smoothed_minus_dm / smoothed_tr.replace(0, np.nan)

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    return _wilder_smooth(dx, period).fillna(0.0)


class DonchianBreakoutStrategy(Strategy):
    """Пробой Donchian-канала с фильтром режима (тренд/сила тренда/волатильность) и
    подтверждением объёмом — симметрично long/short (Perpetual, не спот). Стоп-лосс
    адаптивный (ATR × atr_stop_mult) через stop_distance(), а не фиксированный
    процент — RiskManager.plan_position подхватывает его автоматически, если задан.

    Выход из позиции — только структурный (EMA(fast) пересекает EMA(slow) против
    направления сделки). Частичный тейк-профит, безубыток, chandelier-трейлинг и
    тайм-стоп из исходной спецификации НЕ реализованы — это отдельное расширение
    движка бэктеста и брокеров (позиция сейчас неделимый блок), не эта итерация."""

    def __init__(self, params: DonchianBreakoutParams) -> None:
        super().__init__()
        self.params = params

    def indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = df["close"]
        atr = _atr(df, p.atr_period)

        return pd.DataFrame(
            {
                "ema_fast": close.ewm(span=p.fast_ema_period, adjust=False).mean(),
                "ema_slow": close.ewm(span=p.slow_ema_period, adjust=False).mean(),
                "adx": _adx(df, p.adx_period),
                "atr": atr,
                "atr_pct": atr / close,
                # Donchian и объёмная база — по ПРЕДЫДУЩИМ barам (shift(1)), не включая
                # текущий: иначе пробой текущего бара мог бы сам себя подтверждать.
                "donchian_upper": close.rolling(p.donchian_period).max().shift(1),
                "donchian_lower": close.rolling(p.donchian_period).min().shift(1),
                "volume_avg": df["volume"].rolling(p.volume_avg_period).mean().shift(1),
            }
        )

    def entry_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        p = self.params
        close = df["close"]

        regime_ok = (
            (ind["adx"] >= p.adx_threshold)
            & (ind["atr_pct"] >= p.atr_pct_min)
            & (ind["atr_pct"] <= p.atr_pct_max)
        )
        volume_ok = df["volume"] >= p.volume_mult_threshold * ind["volume_avg"]

        long_entry = (
            (close > ind["ema_slow"])
            & regime_ok
            & (close > ind["donchian_upper"] + p.breakout_buffer_atr_mult * ind["atr"])
            & volume_ok
        )
        short_entry = (
            (close < ind["ema_slow"])
            & regime_ok
            & (close < ind["donchian_lower"] - p.breakout_buffer_atr_mult * ind["atr"])
            & volume_ok
        )
        return long_entry.fillna(False), short_entry.fillna(False)

    def exit_signals(self, df: pd.DataFrame, ind: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        fast, slow = ind["ema_fast"], ind["ema_slow"]
        long_exit = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        short_exit = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        return long_exit.fillna(False), short_exit.fillna(False)

    def stop_distance(self, df: pd.DataFrame, i: int) -> float | None:
        self._ensure_cache(df)
        assert self._indicators_cache is not None
        atr = cast(float, self._indicators_cache["atr"].iat[i])
        if pd.isna(atr) or atr <= 0:
            return None
        return atr * self.params.atr_stop_mult
