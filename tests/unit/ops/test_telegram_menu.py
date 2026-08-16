from __future__ import annotations

from pathlib import Path
from typing import Any

from tradingbot.data.storage import init_db
from tradingbot.execution.agent_settings import (
    default_agent_settings,
    read_agent_settings,
    save_agent_settings,
)
from tradingbot.execution.broker import BrokerPosition
from tradingbot.execution.broker_switch import BrokerSwitch
from tradingbot.ops.telegram import (
    TelegramCommandListener,
    TradingState,
    render_history_menu,
    render_live_confirmation,
    render_main_menu,
    render_pair_menu,
    render_strategy_menu,
)
from tradingbot.risk.config import RiskConfig
from tradingbot.risk.manager import RiskManager
from tradingbot.strategy.ema_cross import EmaCrossParams


class FakeTelegramClient:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.reply_markups: list[Any] = []
        self.answered_callbacks: list[tuple[str, str | None]] = []

    def send_message(self, chat_id: str, text: str, *, reply_markup: Any = None) -> None:
        self.sent.append((chat_id, text))
        self.reply_markups.append(reply_markup)

    def answer_callback_query(self, callback_query_id: str, *, text: str | None = None) -> None:
        self.answered_callbacks.append((callback_query_id, text))

    def get_updates(self, *, offset: int | None, timeout_sec: float) -> list[dict[str, Any]]:
        return []


class FakeBroker:
    def __init__(self, *, position: BrokerPosition, equity: float) -> None:
        self._position = position
        self._equity = equity

    def get_position(self, symbol: str) -> BrokerPosition:
        return self._position

    def get_equity(self, *, reference_price: float | None = None) -> float:
        return self._equity

    def place_order(self, request: Any, *, reference_price: float | None = None) -> Any:
        raise NotImplementedError


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _risk_manager() -> RiskManager:
    return RiskManager(
        RiskConfig(
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.02,
            daily_loss_limit_pct=0.03,
            max_drawdown_kill_switch_pct=0.20,
            max_concurrent_positions=1,
            max_exposure_per_symbol_pct=1.0,
        ),
        initial_capital=10_000.0,
    )


def _settings() -> Any:
    return default_agent_settings(
        symbol="BTCUSDT",
        strategy_params=EmaCrossParams(fast_period=10, slow_period=30, trend_filter_period=100),
        risk_config=RiskConfig(
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.02,
            daily_loss_limit_pct=0.03,
            max_drawdown_kill_switch_pct=0.20,
            max_concurrent_positions=1,
            max_exposure_per_symbol_pct=1.0,
        ),
    )


def _state(tmp_path: Path) -> TradingState:
    broker = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    return TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=broker,
        risk_manager=_risk_manager(),
        db_path=_db(tmp_path),
    )


# --- render_* (чистые функции) -------------------------------------------------------


def test_render_main_menu_shows_equity_and_mode(tmp_path: Path) -> None:
    state = _state(tmp_path)

    text, keyboard = render_main_menu(state, None, None)

    assert "10000.00" in text
    assert "Демо" in text
    buttons = [b["callback_data"] for row in keyboard for b in row]
    assert "menu:strategy" in buttons
    assert "menu:history" in buttons


def test_render_main_menu_start_button_when_paused(tmp_path: Path) -> None:
    state = _state(tmp_path)
    state.set_paused(True)

    _, keyboard = render_main_menu(state, None, None)

    buttons = [b["callback_data"] for row in keyboard for b in row]
    assert "run:start" in buttons
    assert "run:stop" not in buttons


def test_render_strategy_menu_shows_current_values() -> None:
    settings = _settings()

    text, keyboard = render_strategy_menu(settings)

    assert "EMA fast: 10" in text
    assert "EMA slow: 30" in text
    assert "без лимита" in text
    buttons = [b["callback_data"] for row in keyboard for b in row]
    assert "set:fast_period:+" in buttons
    assert "duration:4h" in buttons


def test_render_pair_menu_shows_symbol() -> None:
    text, keyboard = render_pair_menu("BTCUSDT")

    assert "BTCUSDT" not in text  # символ только в кнопке, не в тексте
    buttons = [b["text"] for row in keyboard for b in row]
    assert any("BTCUSDT" in t for t in buttons)


def test_render_history_menu_empty_when_no_trades(tmp_path: Path) -> None:
    db_path = _db(tmp_path)

    text, _ = render_history_menu(db_path, symbol="BTCUSDT", mode="paper")

    assert "Сделок пока нет" in text


def test_render_live_confirmation_has_confirm_and_cancel() -> None:
    _, keyboard = render_live_confirmation()

    buttons = [b["callback_data"] for row in keyboard for b in row]
    assert "confirm:live" in buttons
    assert "cancel:live" in buttons


# --- callback_query через TelegramCommandListener -------------------------------------


def _callback_update(update_id: int, data: str, chat_id: int = 42) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "callback_query": {
            "id": f"cb-{update_id}",
            "message": {"chat": {"id": chat_id}},
            "data": data,
        },
    }


def test_callback_from_other_chat_is_ignored_but_acknowledged(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "menu:main", chat_id=999))

    assert client.sent == []
    assert len(client.answered_callbacks) == 1


def test_callback_menu_main_sends_keyboard(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    db_path = _db(tmp_path)
    save_agent_settings(db_path, _settings())
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=FakeBroker(
            position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
            equity=10_000.0,
        ),
        risk_manager=_risk_manager(),
        db_path=db_path,
    )
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "menu:main"))

    assert len(client.sent) == 1
    assert client.reply_markups[0] is not None


def test_callback_run_stop_pauses_trading(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    db_path = _db(tmp_path)
    save_agent_settings(db_path, _settings())
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=FakeBroker(
            position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
            equity=10_000.0,
        ),
        risk_manager=_risk_manager(),
        db_path=db_path,
    )
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "run:stop"))

    assert state.is_paused() is True
    assert client.answered_callbacks[0][1] == "Торговля приостановлена"


def test_callback_set_field_saves_updated_settings(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    db_path = _db(tmp_path)
    save_agent_settings(db_path, _settings())
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=FakeBroker(
            position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
            equity=10_000.0,
        ),
        risk_manager=_risk_manager(),
        db_path=db_path,
    )
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "set:fast_period:+"))

    updated = read_agent_settings(db_path)
    assert updated is not None
    assert updated.fast_period == 11
    assert client.answered_callbacks[0][1] is None


def test_callback_set_field_invalid_shows_toast_and_does_not_save(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    db_path = _db(tmp_path)
    invalid_adjacent = default_agent_settings(
        symbol="BTCUSDT",
        strategy_params=EmaCrossParams(fast_period=29, slow_period=30, trend_filter_period=100),
        risk_config=RiskConfig(
            risk_per_trade_pct=0.005,
            stop_loss_pct=0.02,
            daily_loss_limit_pct=0.03,
            max_drawdown_kill_switch_pct=0.20,
            max_concurrent_positions=1,
            max_exposure_per_symbol_pct=1.0,
        ),
    )
    save_agent_settings(db_path, invalid_adjacent)
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=FakeBroker(
            position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
            equity=10_000.0,
        ),
        risk_manager=_risk_manager(),
        db_path=db_path,
    )
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "set:fast_period:+"))

    updated = read_agent_settings(db_path)
    assert updated is not None
    assert updated.fast_period == 29  # не изменилось
    assert client.answered_callbacks[0][1] == "Недопустимое значение"


def test_callback_duration_preset_saves_choice(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    db_path = _db(tmp_path)
    save_agent_settings(db_path, _settings())
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=FakeBroker(
            position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
            equity=10_000.0,
        ),
        risk_manager=_risk_manager(),
        db_path=db_path,
    )
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "duration:4h"))

    updated = read_agent_settings(db_path)
    assert updated is not None
    assert updated.duration_preset == "4h"


def test_callback_toggle_live_request_unavailable_without_broker_switch(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update(_callback_update(1, "toggle:live_request"))

    assert client.sent == []
    assert "недоступен" in (client.answered_callbacks[0][1] or "")


def test_callback_toggle_live_request_shows_confirmation_when_available(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    paper = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    live = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=20_000.0,
    )
    switch = BrokerSwitch(paper=paper, live=live, symbol="BTCUSDT", db_path=db_path)
    client = FakeTelegramClient()
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=switch,
        risk_manager=_risk_manager(),
        db_path=db_path,
        broker_switch=switch,
    )
    listener = TelegramCommandListener(
        client=client, allowed_chat_id="42", state=state, broker_switch=switch
    )

    listener._handle_update(_callback_update(1, "toggle:live_request"))

    assert len(client.sent) == 1
    assert "РЕАЛЬНЫЙ" in client.sent[0][1]
    keyboard = client.reply_markups[0]
    button_texts = [b["text"] for row in keyboard for b in row]
    assert any("реальными деньгами" in t for t in button_texts)


def test_callback_confirm_live_switches_broker(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    save_agent_settings(db_path, _settings())
    paper = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=10_000.0,
    )
    live = FakeBroker(
        position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
        equity=20_000.0,
    )
    switch = BrokerSwitch(paper=paper, live=live, symbol="BTCUSDT", db_path=db_path)
    client = FakeTelegramClient()
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=switch,
        risk_manager=_risk_manager(),
        db_path=db_path,
        broker_switch=switch,
    )
    listener = TelegramCommandListener(
        client=client, allowed_chat_id="42", state=state, broker_switch=switch
    )

    listener._handle_update(_callback_update(1, "confirm:live"))

    assert switch.active_mode() == "live"
    assert state.mode == "live"
    assert client.answered_callbacks[0][1] == "Переключено на реальный счёт"


def test_start_command_sends_menu_when_settings_exist(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    db_path = _db(tmp_path)
    save_agent_settings(db_path, _settings())
    state = TradingState(
        symbol="BTCUSDT",
        mode="paper",
        broker=FakeBroker(
            position=BrokerPosition(symbol="BTCUSDT", side="flat", qty=0.0, entry_price=None),
            equity=10_000.0,
        ),
        risk_manager=_risk_manager(),
        db_path=db_path,
    )
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/start"}})

    assert len(client.sent) == 1
    assert client.reply_markups[0] is not None


def test_start_command_falls_back_to_plain_text_without_settings(tmp_path: Path) -> None:
    client = FakeTelegramClient()
    state = _state(tmp_path)  # agent_settings не засеян
    listener = TelegramCommandListener(client=client, allowed_chat_id="42", state=state)

    listener._handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/start"}})

    assert client.sent == [("42", "Торговля возобновлена.")]
    assert client.reply_markups[0] is None
