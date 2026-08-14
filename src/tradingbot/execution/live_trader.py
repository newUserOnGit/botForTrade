from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from tradingbot.backtest.engine import Signal
from tradingbot.data.interval import bybit_interval, timeframe_delta
from tradingbot.data.loader import BybitKlineClient, KlineClient, fetch_incremental
from tradingbot.execution.broker import Broker, OrderRequest, OrderResult, OrderSide
from tradingbot.execution.reconciliation import ReconciliationResult, reconcile_positions
from tradingbot.risk.manager import RiskManager
from tradingbot.strategy.base import Strategy


@dataclass(frozen=True)
class DecisionResult:
    bar_time: pd.Timestamp
    signal: Signal
    action: str  # "none" | "opened" | "closed" | "rejected"
    order_result: OrderResult | None = None
    reason: str | None = None


def make_client_order_id(symbol: str, bar_time: pd.Timestamp, purpose: str) -> str:
    """Детерминированный id: symbol + время бара + назначение. Если процесс
    перезапустится и переоценит тот же бар, сгенерируется тот же id — брокер (paper и
    real) распознает его как уже обработанный и не создаст дублирующий ордер."""
    return f"{symbol}-{int(bar_time.timestamp())}-{purpose}"


def run_decision_cycle(
    *,
    df: pd.DataFrame,
    strategy: Strategy,
    risk_manager: RiskManager,
    broker: Broker,
    symbol: str,
    reference_price: float,
    trading_paused: bool = False,
) -> DecisionResult:
    """Один цикл принятия решения на последнем (закрытом!) баре df: сигнал стратегии
    -> сверка с текущей позицией у брокера -> RiskManager -> ордер.

    check_kill_switch/check_daily_loss_limit вызываются на каждом цикле независимо от
    того, что дальше произойдёт — это единственное место, где RiskManager вообще
    узнаёт текущую equity и может заметить пробитие порога. Если позиция открыта и
    риск-менеджер требует остановиться, она принудительно закрывается ДАЖЕ если сигнал
    стратегии за неё — halt блокирует только новый риск, а не выход из уже взятого.

    Разворот позиции (long -> short) закрывает текущую позицию и ВОЗВРАЩАЕТСЯ, не
    открывая новую в том же цикле — в отличие от бэктеста. На реальной бирже close
    может исполниться частично, поэтому следующий цикл сначала перечитает
    подтверждённую позицию у брокера и только тогда решит, открывать ли новую. Для
    часового таймфрейма разница в один цикл ожидания не критична, а безопаснее.

    trading_paused (управляется командой /stop в Telegram, см. ops/telegram.py) блокирует
    только НОВЫЕ входы — в отличие от halted (kill-switch/дневной лимит), она не
    закрывает уже открытую позицию принудительно. Удалённая команда не должна иметь
    больше власти над риском, чем встроенный риск-менеджмент.
    """
    i = len(df) - 1
    bar_time = df["open_time"].iloc[i]
    target = strategy.generate(df, i)
    position = broker.get_position(symbol)
    equity = broker.get_equity(reference_price=reference_price)

    risk_manager.on_bar_start(bar_time, equity)
    halted = risk_manager.check_kill_switch(equity) or risk_manager.check_daily_loss_limit(equity)

    if position.side != "flat" and (halted or target != position.side):
        close_side: OrderSide = "sell" if position.side == "long" else "buy"
        request = OrderRequest(
            client_order_id=make_client_order_id(symbol, bar_time, "close"),
            symbol=symbol,
            side=close_side,
            qty=position.qty,
            reduce_only=True,
        )
        result = broker.place_order(request, reference_price=reference_price)
        risk_manager.on_position_closed()
        reason = "остановлено риск-менеджером" if halted else None
        return DecisionResult(
            bar_time=bar_time, signal=target, action="closed", order_result=result, reason=reason
        )

    if position.side == "flat" and target != "flat":
        if trading_paused:
            return DecisionResult(
                bar_time=bar_time,
                signal=target,
                action="rejected",
                reason="торговля приостановлена (/stop в Telegram)",
            )
        decision = risk_manager.can_open_position(equity)
        if not decision.allowed:
            return DecisionResult(
                bar_time=bar_time, signal=target, action="rejected", reason=decision.reason
            )

        plan = risk_manager.plan_position(equity=equity, entry_price=reference_price, side=target)
        if plan.qty <= 0:
            return DecisionResult(
                bar_time=bar_time, signal=target, action="none", reason="нулевой размер позиции"
            )

        side: OrderSide = "buy" if target == "long" else "sell"
        request = OrderRequest(
            client_order_id=make_client_order_id(symbol, bar_time, "open"),
            symbol=symbol,
            side=side,
            qty=plan.qty,
        )
        result = broker.place_order(request, reference_price=reference_price)
        risk_manager.on_position_opened()
        return DecisionResult(
            bar_time=bar_time, signal=target, action="opened", order_result=result
        )

    return DecisionResult(bar_time=bar_time, signal=target, action="none")


def run_live_loop(
    *,
    symbol: str,
    timeframe: str,
    category: str,
    backfill_start: date,
    storage_path: Path,
    db_path: Path,
    strategy: Strategy,
    risk_manager: RiskManager,
    broker: Broker,
    poll_interval_sec: float,
    on_reconciliation: Callable[[ReconciliationResult], None] = lambda r: None,
    on_decision: Callable[[DecisionResult], None] = lambda r: None,
    on_heartbeat: Callable[[int], None] = lambda iteration: None,
    on_equity_snapshot: Callable[[float], None] = lambda equity: None,
    is_trading_paused: Callable[[], bool] = lambda: False,
    max_iterations: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    kline_client: KlineClient | None = None,
) -> None:
    """Опрашивает публичный REST kline-эндпоинт (ключи не нужны даже для live — цена
    здесь только справочная) на новую ЗАКРЫТУЮ свечу и на каждой новой прогоняет
    run_decision_cycle. Перед первой итерацией — обязательная сверка позиции с биржей.

    Действует на закрытых свечах, WS не используется как источник данных для решений —
    execution.ws_client.ReconnectingStream реализован и протестирован отдельно (спека
    Фазы 6 требует реконнект/heartbeat как компонент), но подключать его к реальному
    потоку котировок Bybit есть смысл только когда появятся ключи и будет на чём
    проверить: часовой бар не требует WS для правильности решений, REST-поллинга
    раз в poll_interval_sec достаточно и надёжнее для MVP.

    После каждого нового решения пишет снимок эквити в БД (equity_snapshots): если у
    брокера есть свой метод snapshot_equity (сейчас — только PaperBroker, у него
    equity_snapshots — часть его собственной модели данных), используется он; иначе
    (BybitBroker — нет своей локальной БД, реальный баланс и так на бирже) вызывается
    on_equity_snapshot(equity) — общий колбэк, которым cli.py пишет тот же снимок для
    live, нужный для дневного автоотчёта и /pnl в Telegram (Фаза 7).

    on_heartbeat вызывается на КАЖДОЙ итерации опроса, а не только при новом решении —
    это сигнал "процесс жив и опрашивает биржу", нужен для healthcheck одинаково для
    paper и live.
    """
    reconciliation = reconcile_positions(broker, symbol, db_path)
    on_reconciliation(reconciliation)
    if not reconciliation.matches:
        return

    kline_client = kline_client or BybitKlineClient()
    delta = timeframe_delta(timeframe)
    interval = bybit_interval(timeframe)
    last_processed_bar: pd.Timestamp | None = None

    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        df = fetch_incremental(
            kline_client,
            category=category,
            symbol=symbol,
            interval=interval,
            timeframe=timeframe,
            storage_path=storage_path,
            backfill_start=backfill_start,
        )
        now = now_fn()
        closed_df = df[df["open_time"] + delta <= now].reset_index(drop=True)

        if not closed_df.empty:
            latest_closed_bar = closed_df["open_time"].iloc[-1]
            if last_processed_bar is None or latest_closed_bar > last_processed_bar:
                reference_price = float(closed_df["close"].iloc[-1])
                result = run_decision_cycle(
                    df=closed_df,
                    strategy=strategy,
                    risk_manager=risk_manager,
                    broker=broker,
                    symbol=symbol,
                    reference_price=reference_price,
                    trading_paused=is_trading_paused(),
                )
                on_decision(result)
                last_processed_bar = latest_closed_bar

                snapshot_equity = getattr(broker, "snapshot_equity", None)
                if snapshot_equity is not None:
                    snapshot_equity(reference_price=reference_price)
                else:
                    on_equity_snapshot(broker.get_equity(reference_price=reference_price))

        on_heartbeat(iteration)
        iteration += 1
        if max_iterations is not None and iteration >= max_iterations:
            break
        sleep(poll_interval_sec)
