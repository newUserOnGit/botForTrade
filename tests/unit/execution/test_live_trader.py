from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tradingbot.data.loader import BYBIT_PAGE_LIMIT
from tradingbot.data.storage import init_db
from tradingbot.execution.broker import BrokerPosition, OrderRequest, OrderResult, OrderStatus
from tradingbot.execution.live_trader import (
    DecisionResult,
    make_client_order_id,
    run_decision_cycle,
    run_live_loop,
)
from tradingbot.execution.reconciliation import ReconciliationResult
from tradingbot.risk.config import RiskConfig
from tradingbot.risk.manager import RiskManager


class FakeStrategy:
    def __init__(self, signal: str) -> None:
        self.signal = signal
        self.calls = 0

    def generate(self, df: pd.DataFrame, i: int) -> str:
        self.calls += 1
        return self.signal


class FakeStrategyWithStop(FakeStrategy):
    """Как FakeStrategy, но дополнительно сообщает фиксированную (для теста)
    дистанцию стопа — проверяет, что run_decision_cycle реально передаёт её в
    RiskManager.plan_position вместо stop_loss_pct из конфига."""

    def __init__(self, signal: str, stop_distance: float) -> None:
        super().__init__(signal)
        self._stop_distance = stop_distance

    def stop_distance(self, df: pd.DataFrame, i: int) -> float:
        return self._stop_distance


class FakeBroker:
    def __init__(self, *, position: BrokerPosition, equity: float) -> None:
        self._position = position
        self._equity = equity
        self.orders: list[OrderRequest] = []

    def get_position(self, symbol: str) -> BrokerPosition:
        return self._position

    def get_equity(self, *, reference_price: float | None = None) -> float:
        return self._equity

    def place_order(
        self, request: OrderRequest, *, reference_price: float | None = None
    ) -> OrderResult:
        self.orders.append(request)
        return OrderResult(
            client_order_id=request.client_order_id,
            exchange_order_id="exch-1",
            status=OrderStatus.FILLED,
            filled_qty=request.qty,
            avg_fill_price=reference_price,
        )


def _risk_manager(**overrides: Any) -> RiskManager:
    base: dict[str, Any] = {
        "risk_per_trade_pct": 0.005,
        "stop_loss_pct": 0.02,
        "daily_loss_limit_pct": 0.03,
        "max_drawdown_kill_switch_pct": 0.20,
        "max_concurrent_positions": 1,
        "max_exposure_per_symbol_pct": 1.0,
    }
    base.update(overrides)
    return RiskManager(RiskConfig(**base), initial_capital=10_000.0)


def _df(n: int = 5) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=n, freq="h")
    return pd.DataFrame({"open_time": idx, "close": [100.0] * n})


# --- run_decision_cycle -------------------------------------------------------------


def test_opens_position_when_flat_and_signal_appears() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
    )

    assert result.action == "opened"
    assert len(broker.orders) == 1
    assert broker.orders[0].side == "buy"
    assert broker.orders[0].qty == pytest.approx(25.0)


def test_strategy_stop_distance_overrides_config_stop_loss_pct() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategyWithStop("long", stop_distance=5.0),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
    )

    # риск 0.5% * 10000 = 50; stop_distance=5 (не 100*0.02=2 из конфига) -> qty = 50/5 = 10
    assert result.action == "opened"
    assert broker.orders[0].qty == pytest.approx(10.0)


def test_closes_position_when_signal_flips_to_flat() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=25.0, entry_price=100.0),
        equity=10_000.0,
    )

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("flat"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=105.0,
    )

    assert result.action == "closed"
    assert broker.orders[0].side == "sell"
    assert broker.orders[0].reduce_only is True
    assert broker.orders[0].qty == pytest.approx(25.0)


def test_reversal_closes_but_does_not_open_same_cycle() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=25.0, entry_price=100.0),
        equity=10_000.0,
    )

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("short"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
    )

    assert result.action == "closed"
    assert len(broker.orders) == 1


def test_no_action_when_signal_matches_current_position() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=25.0, entry_price=100.0),
        equity=10_000.0,
    )

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
    )

    assert result.action == "none"
    assert broker.orders == []


def test_rejected_when_risk_manager_blocks_new_position() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    rm = _risk_manager()
    rm.kill_switch_triggered = True

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("long"),
        risk_manager=rm,
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
    )

    assert result.action == "rejected"
    assert result.reason is not None
    assert broker.orders == []


def test_kill_switch_force_closes_open_position_despite_matching_signal() -> None:
    """Сигнал стратегии всё ещё "long" (совпадает с текущей позицией — сам по себе
    не повод что-то делать), но kill-switch уже сработал: позиция обязана закрыться,
    halt важнее сигнала."""
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=10_000.0,
    )
    rm = _risk_manager()
    rm.kill_switch_triggered = True

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("long"),
        risk_manager=rm,
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
    )

    assert result.action == "closed"
    assert result.reason == "остановлено риск-менеджером"
    assert broker.orders[0].side == "sell"
    assert broker.orders[0].reduce_only is True


def test_capital_limit_clamps_equity_used_for_sizing() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )

    result = run_decision_cycle(
        df=_df(),
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
        capital_limit=1_000.0,
    )

    assert result.action == "opened"
    # без capital_limit qty был бы 25.0 (см. test_opens_position_when_flat_and_signal_appears)
    assert broker.orders[0].qty == pytest.approx(2.5)


def test_duration_expired_force_closes_despite_matching_signal() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=10_000.0,
    )
    df = _df()
    bar_time = df["open_time"].iloc[-1]

    result = run_decision_cycle(
        df=df,
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
        position_opened_at=bar_time - pd.Timedelta(hours=5),
        max_position_duration=pd.Timedelta(hours=4),
    )

    assert result.action == "closed"
    assert result.reason == "истёк лимит времени сделки"
    assert broker.orders[0].reduce_only is True


def test_duration_not_yet_expired_does_not_force_close() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=10_000.0,
    )
    df = _df()
    bar_time = df["open_time"].iloc[-1]

    result = run_decision_cycle(
        df=df,
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
        position_opened_at=bar_time - pd.Timedelta(hours=1),
        max_position_duration=pd.Timedelta(hours=4),
    )

    assert result.action == "none"
    assert broker.orders == []


def test_halted_reason_takes_priority_over_duration_expired() -> None:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=10_000.0,
    )
    rm = _risk_manager()
    rm.kill_switch_triggered = True
    df = _df()
    bar_time = df["open_time"].iloc[-1]

    result = run_decision_cycle(
        df=df,
        strategy=FakeStrategy("long"),
        risk_manager=rm,
        broker=broker,
        symbol="BTCUSDT",
        reference_price=100.0,
        position_opened_at=bar_time - pd.Timedelta(hours=5),
        max_position_duration=pd.Timedelta(hours=4),
    )

    assert result.action == "closed"
    assert result.reason == "остановлено риск-менеджером"


def test_client_order_id_is_deterministic_for_same_bar() -> None:
    bar_time = pd.Timestamp("2024-01-01T00:00:00Z")

    assert make_client_order_id("BTCUSDT", bar_time, "open") == make_client_order_id(
        "BTCUSDT", bar_time, "open"
    )


# --- run_live_loop -------------------------------------------------------------------


class FakeKlineClient:
    def __init__(self, candles: list[tuple[int, float, float, float, float, float, float]]) -> None:
        self._candles = sorted(candles, key=lambda c: c[0])

    def get_kline(
        self,
        *,
        category: str,
        symbol: str,
        interval: str,
        start_ms: int,
        limit: int = BYBIT_PAGE_LIMIT,
    ) -> list[list[str]]:
        page = [c for c in self._candles if c[0] >= start_ms][:limit]
        return [[str(v) for v in c] for c in page]


def _hourly_candles(
    start: datetime, count: int
) -> list[tuple[int, float, float, float, float, float, float]]:
    out = []
    for i in range(count):
        ts = start + timedelta(hours=i)
        ms = int(ts.timestamp() * 1000)
        out.append((ms, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 10.0, 1000.0))
    return out


def test_live_loop_stops_before_trading_on_reconciliation_mismatch(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    # локальная БД пуста (flat), биржа "думает" long -> расхождение
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="long", qty=1.0, entry_price=100.0),
        equity=10_000.0,
    )
    reconciliations: list[ReconciliationResult] = []
    decisions: list[DecisionResult] = []

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        on_reconciliation=reconciliations.append,
        on_decision=decisions.append,
        max_iterations=5,
        sleep=lambda _: None,
        kline_client=FakeKlineClient(_hourly_candles(datetime(2024, 1, 1, tzinfo=UTC), 10)),
    )

    assert len(reconciliations) == 1
    assert not reconciliations[0].matches
    assert decisions == []
    assert broker.orders == []


def test_live_loop_processes_only_closed_candles(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)  # часы 0..4, час 4 ещё формируется на момент "now"
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    decisions: list[DecisionResult] = []
    fake_now = start + timedelta(hours=4, minutes=30)  # бар 3 закрыт, бар 4 — ещё нет

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        on_decision=decisions.append,
        max_iterations=1,
        sleep=lambda _: None,
        now_fn=lambda: fake_now,
        kline_client=FakeKlineClient(candles),
    )

    assert len(decisions) == 1
    assert decisions[0].bar_time == start + timedelta(hours=3)


def test_live_loop_does_not_reprocess_same_closed_bar(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    decisions: list[DecisionResult] = []
    fake_now = start + timedelta(hours=4, minutes=30)  # не меняется между итерациями

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        on_decision=decisions.append,
        max_iterations=3,
        sleep=lambda _: None,
        now_fn=lambda: fake_now,
        kline_client=FakeKlineClient(candles),
    )

    assert len(decisions) == 1


def test_live_loop_calls_heartbeat_every_iteration_even_without_new_bar(tmp_path: Path) -> None:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    heartbeats: list[int] = []
    fake_now = start + timedelta(hours=4, minutes=30)  # не меняется между итерациями

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("long"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        on_heartbeat=heartbeats.append,
        max_iterations=3,
        sleep=lambda _: None,
        now_fn=lambda: fake_now,
        kline_client=FakeKlineClient(candles),
    )

    assert heartbeats == [0, 1, 2]


def test_live_loop_calls_on_equity_snapshot_when_broker_has_no_own_method(
    tmp_path: Path,
) -> None:
    """FakeBroker (как BybitBroker) не умеет снимать эквити сам — должен сработать
    общий колбэк on_equity_snapshot, а не тихо ничего не произойти."""
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=12_345.0,
    )
    snapshots: list[float] = []
    fake_now = start + timedelta(hours=4, minutes=30)

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("flat"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        on_equity_snapshot=snapshots.append,
        max_iterations=1,
        sleep=lambda _: None,
        now_fn=lambda: fake_now,
        kline_client=FakeKlineClient(candles),
    )

    assert snapshots == [12_345.0]


def test_position_timer_mark_read_clear_roundtrip(tmp_path: Path) -> None:
    from tradingbot.execution.live_trader import (
        _clear_position_timer,
        _mark_position_opened,
        _read_position_opened_at,
    )

    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    opened_at = pd.Timestamp("2024-01-01T00:00:00Z")

    assert _read_position_opened_at(db_path, symbol="BTCUSDT", mode="paper") is None

    _mark_position_opened(db_path, symbol="BTCUSDT", mode="paper", opened_at=opened_at)
    assert _read_position_opened_at(db_path, symbol="BTCUSDT", mode="paper") == opened_at

    _clear_position_timer(db_path, symbol="BTCUSDT")
    assert _read_position_opened_at(db_path, symbol="BTCUSDT", mode="paper") is None


def test_live_loop_builds_strategy_from_agent_settings_and_tracks_position_timer(
    tmp_path: Path,
) -> None:
    """get_agent_settings (Фаза 8) должен полностью переопределять переданную strategy —
    здесь передан FakeStrategy("flat"), который никогда бы не открыл позицию, но
    реальная EmaCrossStrategy, собранная из settings на монотонно растущих закрытиях,
    открывает long. Плюс проверяет, что position_timers обновился на "opened"."""
    from tradingbot.execution.agent_settings import AgentSettings
    from tradingbot.execution.live_trader import _read_position_opened_at
    from tradingbot.execution.paper_broker import PaperBroker

    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 10)  # закрытия монотонно растут: 100.5..109.5
    broker = PaperBroker(
        db_path=db_path,
        symbol="BTCUSDT",
        strategy_name="test",
        initial_capital=10_000.0,
        taker_fee=0.0,
        slippage_pct=0.0,
    )
    settings = AgentSettings(
        symbol="BTCUSDT",
        fast_period=2,
        slow_period=3,
        trend_filter_period=4,
        risk_per_trade_pct=0.005,
        stop_loss_pct=0.02,
        capital_limit_usd=None,
        duration_preset="24h",
        updated_at=datetime.now(UTC),
    )
    fake_now = start + timedelta(hours=9, minutes=30)
    decisions: list[DecisionResult] = []

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("flat"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        on_decision=decisions.append,
        get_agent_settings=lambda: settings,
        get_broker_mode=lambda: "paper",
        max_iterations=9,
        sleep=lambda _: None,
        now_fn=lambda: fake_now,
        kline_client=FakeKlineClient(candles),
    )

    opened = [d for d in decisions if d.action == "opened"]
    assert len(opened) == 1
    assert _read_position_opened_at(db_path, symbol="BTCUSDT", mode="paper") == opened[0].bar_time


def test_live_loop_records_equity_snapshot_for_paper_broker(tmp_path: Path) -> None:
    from tradingbot.execution.paper_broker import PaperBroker

    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    storage_path = tmp_path / "BTCUSDT_1h.parquet"

    start = datetime(2024, 1, 1, tzinfo=UTC)
    candles = _hourly_candles(start, 5)
    broker = PaperBroker(
        db_path=db_path,
        symbol="BTCUSDT",
        strategy_name="test",
        initial_capital=10_000.0,
        taker_fee=0.0,
        slippage_pct=0.0,
    )
    fake_now = start + timedelta(hours=4, minutes=30)

    run_live_loop(
        symbol="BTCUSDT",
        timeframe="1h",
        category="linear",
        backfill_start=date(2024, 1, 1),
        storage_path=storage_path,
        db_path=db_path,
        strategy=FakeStrategy("flat"),
        risk_manager=_risk_manager(),
        broker=broker,
        poll_interval_sec=0.01,
        max_iterations=1,
        sleep=lambda _: None,
        now_fn=lambda: fake_now,
        kline_client=FakeKlineClient(candles),
    )

    import sqlite3

    conn = sqlite3.connect(db_path)
    try:
        count = conn.execute("SELECT COUNT(*) FROM equity_snapshots").fetchone()[0]
    finally:
        conn.close()
    assert count == 1
