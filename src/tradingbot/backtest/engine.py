from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import pandas as pd

Signal = Literal["long", "short", "flat"]


class SignalGenerator(Protocol):
    """Контракт стратегии для движка бэктеста.

    generate() получает весь датафрейм и индекс текущего бара, а не урезанный
    срез — так дешевле для стратегий с векторизованными индикаторами. Обязанность
    реализации — использовать только df.iloc[: i + 1] (бары до i включительно).
    Нарушение этого правила — look-ahead bias, для его поиска есть
    backtest.lookahead_check.find_lookahead_bias.
    """

    def generate(self, df: pd.DataFrame, i: int) -> Signal:
        """Возвращает целевую позицию сразу после закрытия бара i."""
        ...


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    taker_fee: float = 0.00055
    slippage_pct: float = 0.0005
    warmup_bars: int = 0


@dataclass(frozen=True)
class Trade:
    side: Signal
    entry_index: int
    exit_index: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    qty: float
    fee: float
    pnl: float

    @property
    def bars_held(self) -> int:
        return self.exit_index - self.entry_index

    @property
    def return_pct(self) -> float:
        notional = self.qty * self.entry_price
        return self.pnl / notional if notional else 0.0


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: list[Trade]
    final_equity: float


@dataclass
class _State:
    position: Signal = "flat"
    qty: float = 0.0
    entry_price: float = 0.0
    entry_index: int = 0
    entry_time: pd.Timestamp | None = None
    equity: float = 0.0


def _close_position(
    state: _State,
    df: pd.DataFrame,
    exit_index: int,
    exit_price_raw: float,
    config: BacktestConfig,
    trades: list[Trade],
) -> None:
    if state.position == "flat":
        return

    if state.position == "long":
        exit_price = exit_price_raw * (1 - config.slippage_pct)
        pnl_gross = state.qty * (exit_price - state.entry_price)
    else:
        exit_price = exit_price_raw * (1 + config.slippage_pct)
        pnl_gross = state.qty * (state.entry_price - exit_price)

    fee = state.qty * exit_price * config.taker_fee
    pnl = pnl_gross - fee
    state.equity += pnl

    assert state.entry_time is not None
    trades.append(
        Trade(
            side=state.position,
            entry_index=state.entry_index,
            exit_index=exit_index,
            entry_time=state.entry_time,
            exit_time=df["open_time"].iloc[exit_index],
            entry_price=state.entry_price,
            exit_price=exit_price,
            qty=state.qty,
            fee=fee,
            pnl=pnl,
        )
    )

    state.position = "flat"
    state.qty = 0.0
    state.entry_price = 0.0
    state.entry_time = None


def _open_position(
    state: _State,
    df: pd.DataFrame,
    side: Signal,
    index: int,
    price_raw: float,
    config: BacktestConfig,
) -> None:
    if side == "long":
        price = price_raw * (1 + config.slippage_pct)
    else:
        price = price_raw * (1 - config.slippage_pct)
    fee = state.equity * config.taker_fee
    available = state.equity - fee
    state.qty = available / price if price > 0 else 0.0
    state.entry_price = price
    state.entry_index = index
    state.entry_time = df["open_time"].iloc[index]
    state.position = side
    state.equity -= fee


def run_backtest(
    df: pd.DataFrame,
    strategy: SignalGenerator,
    *,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Событийный бэктест: сигнал на баре i исполняется по цене open бара i+1.

    Комиссия (config.taker_fee) берётся с нотионала на входе и на выходе,
    проскальзывание (config.slippage_pct) ухудшает цену исполнения в обе стороны.
    Плечо фиксировано на 1x: в позицию идёт весь доступный equity.
    """
    config = config or BacktestConfig()
    if len(df) < config.warmup_bars + 2:
        raise ValueError("недостаточно баров для бэктеста")

    state = _State(equity=config.initial_capital)
    trades: list[Trade] = []
    equity_values: list[float] = [config.initial_capital]
    equity_index: list[pd.Timestamp] = [df["open_time"].iloc[config.warmup_bars]]

    last_index = len(df) - 1
    for i in range(config.warmup_bars, last_index):
        target = strategy.generate(df, i)
        exec_index = i + 1
        exec_open = float(df["open"].iloc[exec_index])

        if target != state.position:
            _close_position(state, df, exec_index, exec_open, config, trades)
            if target != "flat":
                _open_position(state, df, target, exec_index, exec_open, config)

        current_price = float(df["close"].iloc[exec_index])
        if state.position == "flat":
            mark = state.equity
        elif state.position == "long":
            mark = state.equity + state.qty * (current_price - state.entry_price)
        else:
            mark = state.equity + state.qty * (state.entry_price - current_price)

        equity_values.append(mark)
        equity_index.append(df["open_time"].iloc[exec_index])

    equity_curve = pd.Series(
        equity_values, index=pd.DatetimeIndex(equity_index, name="open_time"), name="equity"
    )
    return BacktestResult(equity_curve=equity_curve, trades=trades, final_equity=equity_values[-1])
