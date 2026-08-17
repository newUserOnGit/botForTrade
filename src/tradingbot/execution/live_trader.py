from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from tradingbot.backtest.engine import Signal
from tradingbot.data.interval import bybit_interval, timeframe_delta
from tradingbot.data.loader import BybitKlineClient, KlineClient, fetch_incremental
from tradingbot.execution.agent_settings import AgentSettings, duration_preset_hours
from tradingbot.execution.broker import Broker, OrderRequest, OrderResult, OrderSide
from tradingbot.execution.reconciliation import ReconciliationResult, reconcile_positions
from tradingbot.risk.manager import RiskManager
from tradingbot.strategy.base import Strategy
from tradingbot.strategy.ema_cross import EmaCrossStrategy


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
    capital_limit: float | None = None,
    position_opened_at: pd.Timestamp | None = None,
    max_position_duration: pd.Timedelta | None = None,
) -> DecisionResult:
    """Один цикл принятия решения на последнем (закрытом!) баре df: сигнал стратегии
    -> сверка с текущей позицией у брокера -> RiskManager -> ордер.

    check_kill_switch/check_daily_loss_limit вызываются на каждом цикле независимо от
    того, что дальше произойдёт — это единственное место, где RiskManager вообще
    узнаёт текущую equity и может заметить пробитие порога. Если позиция открыта и
    риск-менеджер требует остановиться, она принудительно закрывается ДАЖЕ если сигнал
    стратегии за неё — halt блокирует только новый риск, а не выход из уже взятого.

    capital_limit (Фаза 8, agent_settings.capital_limit_usd) урезает equity только для
    РАСЧЁТА РАЗМЕРА ПОЗИЦИИ (plan_position) — даёт ограничить, сколько капитала агент
    пускает в сделку. kill-switch/check_daily_loss_limit/can_open_position считаются от
    РЕАЛЬНОЙ equity счёта, не от урезанной: это защита всего счёта, она не должна
    зависеть от сайзинг-лимита и не должна ложно срабатывать на несовпадении масштабов
    (см. risk/manager.py — peak_equity/day_anchor_equity живут весь прогон).

    max_position_duration/position_opened_at (agent_settings.duration_preset) —
    принудительное закрытие по истечении выбранного времени, если риск-менеджер и сигнал
    стратегии его раньше не закрыли. Добавлено в то же условие, что и halted, теми же
    правами — таймаут не может держать позицию открытой дольше, чем halt её закрывает.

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
    # capital_limit урезает equity только для РАСЧЁТА РАЗМЕРА ПОЗИЦИИ (plan_position
    # ниже) — kill-switch/дневной лимит убытка обязаны считаться от РЕАЛЬНОЙ equity
    # счёта. risk_manager.peak_equity/day_anchor_equity инициализируются один раз при
    # старте от полной equity (cli.py) и живут весь прогон; если сюда же начать
    # подставлять урезанную equity, peak_equity останется на полной шкале, а текущая
    # equity — на урезанной, drawdown = equity/peak-1 мгновенно уйдёт в глубокий минус
    # и kill-switch сработает ложно на первом же баре.
    sizing_equity = min(equity, capital_limit) if capital_limit is not None else equity

    risk_manager.on_bar_start(bar_time, equity)
    halted = risk_manager.check_kill_switch(equity) or risk_manager.check_daily_loss_limit(equity)
    duration_expired = (
        position_opened_at is not None
        and max_position_duration is not None
        and (bar_time - position_opened_at) >= max_position_duration
    )

    if position.side != "flat" and (halted or duration_expired or target != position.side):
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
        if halted:
            reason = "остановлено риск-менеджером"
        elif duration_expired:
            reason = "истёк лимит времени сделки"
        else:
            reason = None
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

        stop_distance_fn = getattr(strategy, "stop_distance", None)
        stop_distance = stop_distance_fn(df, i) if stop_distance_fn is not None else None
        plan = risk_manager.plan_position(
            equity=sizing_equity,
            entry_price=reference_price,
            side=target,
            stop_distance=stop_distance,
        )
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
    get_broker_mode: Callable[[], str] | None = None,
    get_agent_settings: Callable[[], AgentSettings] | None = None,
    max_iterations: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], datetime] = lambda: datetime.now(UTC),
    kline_client: KlineClient | None = None,
) -> None:
    """Опрашивает публичный REST kline-эндпоинт (ключи не нужны даже для live — цена
    здесь только справочная) на новую ЗАКРЫТУЮ свечу и на каждой новой прогоняет
    run_decision_cycle. Перед первой итерацией — обязательная сверка позиции с биржей.

    Переключение paper/live в рантайме по кнопке из Telegram (Фаза 8) не требует
    отдельного колбэка для брокера: execution/broker_switch.py::BrokerSwitch структурно
    совместим с Broker (делегирует place_order/get_position/get_equity активному
    брокеру) — его можно передать прямо как `broker`, и переключение подхватится само.
    get_broker_mode нужен отдельно (у Broker нет понятия "режим") — используется, чтобы
    подписывать position_timers ("paper"/"live"), если не передан — считается "paper".
    get_agent_settings —
    аналогично опционально: если передан, на каждой новой свече из него строится свежая
    EmaCrossStrategy и подменяются risk_per_trade_pct/stop_loss_pct у risk_manager (не
    daily_loss_limit_pct/max_drawdown_kill_switch_pct — те остаются из файлового
    конфига), плюс применяются capital_limit_usd и duration_preset (execution/
    agent_settings.py). Если не передан — поведение как раньше, вообще без этой логики.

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
                active_mode = get_broker_mode() if get_broker_mode is not None else "paper"
                reference_price = float(closed_df["close"].iloc[-1])

                active_strategy = strategy
                capital_limit: float | None = None
                position_opened_at: pd.Timestamp | None = None
                max_position_duration: pd.Timedelta | None = None
                settings: AgentSettings | None = None

                if get_agent_settings is not None:
                    settings = get_agent_settings()
                    active_strategy = EmaCrossStrategy(settings.to_ema_params())
                    risk_manager.config = risk_manager.config.model_copy(
                        update={
                            "risk_per_trade_pct": settings.risk_per_trade_pct,
                            "stop_loss_pct": settings.stop_loss_pct,
                        }
                    )
                    capital_limit = settings.capital_limit_usd
                    hours = duration_preset_hours(settings.duration_preset)
                    if hours is not None:
                        max_position_duration = pd.Timedelta(hours=hours)
                        position_opened_at = _read_position_opened_at(
                            db_path, symbol=symbol, mode=active_mode
                        )

                result = run_decision_cycle(
                    df=closed_df,
                    strategy=active_strategy,
                    risk_manager=risk_manager,
                    broker=broker,
                    symbol=symbol,
                    reference_price=reference_price,
                    trading_paused=is_trading_paused(),
                    capital_limit=capital_limit,
                    position_opened_at=position_opened_at,
                    max_position_duration=max_position_duration,
                )
                on_decision(result)
                last_processed_bar = latest_closed_bar

                if settings is not None:
                    if result.action == "opened":
                        _mark_position_opened(
                            db_path, symbol=symbol, mode=active_mode, opened_at=result.bar_time
                        )
                    elif result.action == "closed":
                        _clear_position_timer(db_path, symbol=symbol)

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


def _read_position_opened_at(db_path: Path, *, symbol: str, mode: str) -> pd.Timestamp | None:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute(
            "SELECT opened_at FROM position_timers WHERE symbol = ? AND mode = ?",
            (symbol, mode),
        ).fetchone()
    finally:
        conn.close()
    return pd.Timestamp(row[0]) if row is not None else None


def _mark_position_opened(
    db_path: Path, *, symbol: str, mode: str, opened_at: pd.Timestamp
) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """INSERT INTO position_timers (symbol, mode, opened_at) VALUES (?, ?, ?)
               ON CONFLICT(symbol) DO UPDATE SET
                 mode = excluded.mode, opened_at = excluded.opened_at""",
            (symbol, mode, opened_at.isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def _clear_position_timer(db_path: Path, *, symbol: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DELETE FROM position_timers WHERE symbol = ?", (symbol,))
        conn.commit()
    finally:
        conn.close()
