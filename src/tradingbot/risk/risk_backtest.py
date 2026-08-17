from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tradingbot.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    Signal,
    SignalGenerator,
    Trade,
)
from tradingbot.risk.manager import RiskManager


@dataclass
class _RiskState:
    position: Signal = "flat"
    qty: float = 0.0
    entry_price: float = 0.0
    entry_index: int = 0
    entry_time: pd.Timestamp | None = None
    stop_loss_price: float = 0.0
    equity: float = 0.0


def _stop_hit(state: _RiskState, df: pd.DataFrame, exec_index: int) -> bool:
    if state.position == "long":
        return float(df["low"].iloc[exec_index]) <= state.stop_loss_price
    if state.position == "short":
        return float(df["high"].iloc[exec_index]) >= state.stop_loss_price
    return False


def _stop_exit_price_raw(state: _RiskState, df: pd.DataFrame, exec_index: int) -> float:
    """Цена исполнения стопа до проскальзывания. Если бар открылся уже за уровнем стопа
    (гэп), используем цену открытия — это худшая (реалистичная) цена, а не оптимистичный
    stop_loss_price, которого рынок в моменте мог и не предложить."""
    bar_open = float(df["open"].iloc[exec_index])
    if state.position == "long":
        return min(state.stop_loss_price, bar_open)
    return max(state.stop_loss_price, bar_open)


def _open_position(
    state: _RiskState,
    df: pd.DataFrame,
    side: Signal,
    index: int,
    price_raw: float,
    config: BacktestConfig,
    qty: float,
    stop_loss_price: float,
) -> None:
    if side == "long":
        price = price_raw * (1 + config.slippage_pct)
    else:
        price = price_raw * (1 - config.slippage_pct)
    fee = qty * price * config.taker_fee

    state.qty = qty
    state.entry_price = price
    state.entry_index = index
    state.entry_time = df["open_time"].iloc[index]
    state.stop_loss_price = stop_loss_price
    state.position = side
    state.equity -= fee


def _close_position(
    state: _RiskState,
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
    state.stop_loss_price = 0.0


def run_risk_managed_backtest(
    df: pd.DataFrame,
    strategy: SignalGenerator,
    *,
    risk_manager: RiskManager,
    backtest_config: BacktestConfig,
) -> BacktestResult:
    """То же событийное исполнение N -> open(N+1), что и backtest.engine.run_backtest, но
    размер позиции и стоп-лосс считает RiskManager (не "вся equity, без стопа"), и перед
    каждым входом проверяются дневной лимит убытка и kill-switch по просадке.

    Порядок проверок на каждом баре: (1) стоп-лосс уже открытой позиции — приоритет над
    всем остальным, реагирует на гэп через уровень; (2) kill-switch/дневной лимит — если
    сработали, принудительно закрывают позицию по цене открытия бара; (3) сигнал стратегии
    — новый вход возможен, только если RiskManager его не отклонил (can_open_position).

    Дублирующий серверный стоп на бирже (spec: "стоп-лосс в каждой сделке + дублирующий
    серверный стоп") — задача execution-слоя (Фаза 6): бэктест может проверить только
    свою собственную стоп-логику, не факт исполнения реального ордера на бирже.

    Если strategy реализует stop_distance(df, i) (см. Strategy.stop_distance —
    опционально, например ATR-based у DonchianBreakoutStrategy), он передаётся в
    RiskManager.plan_position и переопределяет фиксированный stop_loss_pct из
    config/risk.yaml для этой конкретной сделки.
    """
    if len(df) < backtest_config.warmup_bars + 2:
        raise ValueError("недостаточно баров для бэктеста")

    state = _RiskState(equity=backtest_config.initial_capital)
    trades: list[Trade] = []
    equity_values: list[float] = [backtest_config.initial_capital]
    equity_index: list[pd.Timestamp] = [df["open_time"].iloc[backtest_config.warmup_bars]]

    last_index = len(df) - 1
    for i in range(backtest_config.warmup_bars, last_index):
        exec_index = i + 1
        bar_time = df["open_time"].iloc[exec_index]
        exec_open = float(df["open"].iloc[exec_index])

        risk_manager.on_bar_start(bar_time, state.equity)

        if state.position != "flat" and _stop_hit(state, df, exec_index):
            exit_raw = _stop_exit_price_raw(state, df, exec_index)
            _close_position(state, df, exec_index, exit_raw, backtest_config, trades)
            risk_manager.on_position_closed()

        halted = risk_manager.check_kill_switch(
            state.equity
        ) or risk_manager.check_daily_loss_limit(state.equity)
        if halted and state.position != "flat":
            _close_position(state, df, exec_index, exec_open, backtest_config, trades)
            risk_manager.on_position_closed()

        target = strategy.generate(df, i)
        if target != state.position:
            if state.position != "flat":
                _close_position(state, df, exec_index, exec_open, backtest_config, trades)
                risk_manager.on_position_closed()

            if target != "flat":
                decision = risk_manager.can_open_position(state.equity)
                if decision.allowed:
                    stop_distance_fn = getattr(strategy, "stop_distance", None)
                    stop_distance = (
                        stop_distance_fn(df, i) if stop_distance_fn is not None else None
                    )
                    plan = risk_manager.plan_position(
                        equity=state.equity,
                        entry_price=exec_open,
                        side=target,
                        stop_distance=stop_distance,
                    )
                    if plan.qty > 0:
                        _open_position(
                            state,
                            df,
                            target,
                            exec_index,
                            exec_open,
                            backtest_config,
                            plan.qty,
                            plan.stop_loss_price,
                        )
                        risk_manager.on_position_opened()
                        # гэп/широкий бар мог пробить стоп в тот же бар, что и вход
                        if _stop_hit(state, df, exec_index):
                            exit_raw = _stop_exit_price_raw(state, df, exec_index)
                            _close_position(
                                state, df, exec_index, exit_raw, backtest_config, trades
                            )
                            risk_manager.on_position_closed()

        current_price = float(df["close"].iloc[exec_index])
        if state.position == "flat":
            mark = state.equity
        elif state.position == "long":
            mark = state.equity + state.qty * (current_price - state.entry_price)
        else:
            mark = state.equity + state.qty * (state.entry_price - current_price)

        equity_values.append(mark)
        equity_index.append(bar_time)

    equity_curve = pd.Series(
        equity_values, index=pd.DatetimeIndex(equity_index, name="open_time"), name="equity"
    )
    return BacktestResult(equity_curve=equity_curve, trades=trades, final_equity=equity_values[-1])
