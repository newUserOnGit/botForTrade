from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, cast
from urllib import request

from tradingbot.execution.agent_settings import (
    AgentSettings,
    DurationPreset,
    apply_field_delta,
    read_agent_settings,
    save_agent_settings,
    with_duration_preset,
)
from tradingbot.execution.broker import Broker
from tradingbot.execution.broker_switch import BrokerSwitch
from tradingbot.ops.logging_setup import log_event
from tradingbot.ops.pnl import today_equity_change, today_realized_pnl
from tradingbot.ops.trade_history import recent_trades, session_summary
from tradingbot.risk.manager import RiskManager

# Кнопка Telegram: {"text": ..., "callback_data": ...}. Ряды кнопок — см. render_*_menu.
InlineKeyboard = list[list[dict[str, str]]]


def _button(text: str, callback_data: str) -> dict[str, str]:
    return {"text": text, "callback_data": callback_data}


class TelegramClient(Protocol):
    def send_message(
        self, chat_id: str, text: str, *, reply_markup: InlineKeyboard | None = None
    ) -> None: ...

    def answer_callback_query(self, callback_query_id: str, *, text: str | None = None) -> None: ...

    def get_updates(self, *, offset: int | None, timeout_sec: float) -> list[dict[str, Any]]: ...


class HttpTelegramClient:
    """Реальный HTTP-клиент Telegram Bot API поверх urllib из стандартной библиотеки —
    без добавления requests/httpx как отдельной зависимости. Не покрыт сетевыми
    тестами (проект запрещает сетевые вызовы в юнит-тестах, см. CLAUDE.md) — везде,
    где нужна тестируемость, используется TelegramClient Protocol и фейковый клиент,
    как BybitKlineClient/Broker в предыдущих фазах."""

    def __init__(self, bot_token: str, *, timeout_sec: float = 35.0) -> None:
        self._base_url = f"https://api.telegram.org/bot{bot_token}"
        self._timeout_sec = timeout_sec

    def send_message(
        self, chat_id: str, text: str, *, reply_markup: InlineKeyboard | None = None
    ) -> None:
        params: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_markup is not None:
            params["reply_markup"] = {"inline_keyboard": reply_markup}
        self._call("sendMessage", params)

    def answer_callback_query(self, callback_query_id: str, *, text: str | None = None) -> None:
        params: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text is not None:
            params["text"] = text
        self._call("answerCallbackQuery", params)

    def get_updates(self, *, offset: int | None, timeout_sec: float) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"timeout": int(timeout_sec)}
        if offset is not None:
            params["offset"] = offset
        result = self._call("getUpdates", params, timeout_sec=timeout_sec + 5)
        return list(result)

    def _call(
        self, method: str, params: dict[str, Any], *, timeout_sec: float | None = None
    ) -> Any:
        url = f"{self._base_url}/{method}"
        data = json.dumps(params).encode("utf-8")
        req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with request.urlopen(req, timeout=timeout_sec or self._timeout_sec) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not payload.get("ok", False):
            raise RuntimeError(f"Telegram API {method} не удался: {payload}")
        return payload["result"]


@dataclass
class TelegramNotifier:
    """Односторонняя отправка алертов (push). Ошибка сети/Telegram не должна ронять
    live-цикл — логируется и проглатывается, торговля продолжается без алерта."""

    client: TelegramClient
    chat_id: str
    logger: logging.Logger | None = None

    def send(self, text: str) -> None:
        try:
            self.client.send_message(self.chat_id, text)
        except Exception as exc:
            if self.logger is not None:
                log_event(self.logger, "telegram_send_failed", level=logging.ERROR, error=str(exc))


class TradingState:
    """Разделяемое между live-циклом (поток опроса биржи) и TelegramCommandListener
    (отдельный поток) состояние: пауза торговли и снимок статуса для /status,
    /positions, /pnl. Только пауза новых входов через /stop — НЕ принудительное
    закрытие позиций и НЕ остановка процесса: удалённая команда не должна иметь
    больше власти, чем встроенный риск-менеджмент (см. правила проекта про
    необратимые/деструктивные действия)."""

    def __init__(
        self,
        *,
        symbol: str,
        mode: str,
        broker: Broker,
        risk_manager: RiskManager,
        db_path: Path,
        broker_switch: BrokerSwitch | None = None,
    ) -> None:
        self.symbol = symbol
        self._static_mode = mode
        self._broker_switch = broker_switch
        self.broker = broker
        self.risk_manager = risk_manager
        self.db_path = db_path
        self._lock = threading.Lock()
        self._paused = False
        self._last_alert_key: str | None = None

    @property
    def mode(self) -> str:
        """"paper"/"live" — если передан broker_switch (Фаза 8), следует за реальным
        активным брокером, а не фиксируется на момент запуска процесса: иначе /pnl и
        history после переключения на реальный счёт продолжали бы читать paper-данные."""
        if self._broker_switch is not None:
            return self._broker_switch.active_mode()
        return self._static_mode

    def set_paused(self, value: bool) -> None:
        with self._lock:
            self._paused = value

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def should_alert(self, key: str | None) -> bool:
        """True не чаще одного раза на смену key — так halt-состояние риск-менеджера
        (kill-switch/дневной лимит) не спамит алертом на каждой итерации опроса, пока
        оно активно, только на переход в него/из него."""
        with self._lock:
            if key == self._last_alert_key:
                return False
            self._last_alert_key = key
            return key is not None

    def status_text(self) -> str:
        equity = self.broker.get_equity()
        position = self.broker.get_position(self.symbol)
        pause_state = "приостановлена (/stop)" if self.is_paused() else "активна"
        kill_switch = "СРАБОТАЛ" if self.risk_manager.kill_switch_triggered else "нет"
        daily_halt = "да" if self.risk_manager.daily_halt_active else "нет"
        return (
            f"Режим: {self.mode}\n"
            f"Символ: {self.symbol}\n"
            f"Equity: {equity:.2f}\n"
            f"Позиция: {position.side} qty={position.qty:.6f}\n"
            f"Торговля: {pause_state}\n"
            f"Kill-switch: {kill_switch}\n"
            f"Дневной лимит убытка: {daily_halt}"
        )

    def positions_text(self) -> str:
        position = self.broker.get_position(self.symbol)
        if position.side == "flat":
            return f"{self.symbol}: нет открытой позиции"
        return (
            f"{self.symbol}: {position.side} qty={position.qty:.6f} "
            f"entry={position.entry_price}"
        )

    def pnl_text(self) -> str:
        change = today_equity_change(self.db_path, mode=self.mode)
        realized = today_realized_pnl(self.db_path, symbol=self.symbol, mode=self.mode)
        if change.pnl is None:
            return "PnL за сегодня: нет снимков эквити (бот только что запущен?)"
        return (
            f"PnL за сегодня ({self.symbol}): {change.pnl:+.2f} "
            f"(equity {change.equity_start:.2f} -> {change.equity_now:.2f}), "
            f"закрытых сделок: {realized.num_trades}"
        )


_DURATION_LABELS: dict[DurationPreset, str] = {
    "1h": "1 час",
    "4h": "4 часа",
    "24h": "24 часа",
    "none": "без лимита",
}


def render_main_menu(
    state: TradingState, settings: AgentSettings | None, broker_switch: BrokerSwitch | None
) -> tuple[str, InlineKeyboard]:
    """Главный экран (Фаза 8): баланс, режим, статус агента, точки входа в остальные
    экраны. broker_switch может быть None (например, Telegram выключен в конфиге,
    но кто-то всё же собрал TradingState вручную) — тогда Демо/Реал показывается по
    state.mode как раньше, без возможности переключить."""
    equity = state.broker.get_equity()
    mode = broker_switch.active_mode() if broker_switch is not None else state.mode
    mode_label = "🔴 РЕАЛЬНЫЙ" if mode == "live" else "🧪 Демо"
    kill_switch = "СРАБОТАЛ ⛔" if state.risk_manager.kill_switch_triggered else "нет"
    daily_halt = "да ⛔" if state.risk_manager.daily_halt_active else "нет"
    run_status = "на паузе (/stop)" if state.is_paused() else "работает"
    capital_line = ""
    if settings is not None and settings.capital_limit_usd is not None:
        capital_line = f"Лимит капитала агента: {settings.capital_limit_usd:.2f} USDT\n"

    text = (
        f"💰 Баланс: {equity:.2f} USDT\n"
        f"Режим: {mode_label}\n"
        f"Пара: {state.symbol}\n"
        f"{capital_line}"
        f"Агент: {run_status}\n"
        f"Kill-switch: {kill_switch} | Дневной лимит убытка: {daily_halt}"
    )

    run_button = (
        _button("▶️ Старт", "run:start") if state.is_paused() else _button("⏹ Стоп", "run:stop")
    )
    demo_mark = " ✓" if mode == "paper" else ""
    live_mark = " ✓" if mode == "live" else ""
    keyboard: InlineKeyboard = [
        [run_button],
        [
            _button(f"🧪 Демо{demo_mark}", "toggle:demo"),
            _button(f"🔴 Реал{live_mark}", "toggle:live_request"),
        ],
        [_button("⚙️ Настройки стратегии", "menu:strategy"), _button("💱 Пара", "menu:pair")],
        [_button("📊 История сделок", "menu:history")],
    ]
    return text, keyboard


def render_strategy_menu(settings: AgentSettings) -> tuple[str, InlineKeyboard]:
    """Экран настроек (Фаза 8): периоды EMA, риск/стоп %, лимит капитала, длительность
    сделки — всё, что разрешено менять из чата. kill-switch/дневной лимит убытка сюда
    намеренно не входят (см. execution/agent_settings.py)."""
    capital_label = (
        f"{settings.capital_limit_usd:.2f} USDT"
        if settings.capital_limit_usd is not None
        else "без лимита"
    )
    text = (
        "⚙️ Настройки стратегии (EMA-crossover)\n\n"
        f"EMA fast: {settings.fast_period}\n"
        f"EMA slow: {settings.slow_period}\n"
        f"EMA trend filter: {settings.trend_filter_period}\n"
        f"Риск на сделку: {settings.risk_per_trade_pct * 100:.2f}%\n"
        f"Стоп-лосс: {settings.stop_loss_pct * 100:.2f}%\n"
        f"Лимит капитала агента: {capital_label}\n"
        f"Длительность сделки: {_DURATION_LABELS[settings.duration_preset]}"
    )
    duration_row = [
        _button(("✓ " if settings.duration_preset == preset else "") + label, f"duration:{preset}")
        for preset, label in _DURATION_LABELS.items()
    ]
    keyboard: InlineKeyboard = [
        [_button("EMA fast −", "set:fast_period:-"), _button("EMA fast +", "set:fast_period:+")],
        [_button("EMA slow −", "set:slow_period:-"), _button("EMA slow +", "set:slow_period:+")],
        [
            _button("Trend −", "set:trend_filter_period:-"),
            _button("Trend +", "set:trend_filter_period:+"),
        ],
        [_button("Риск % −", "set:risk_pct:-"), _button("Риск % +", "set:risk_pct:+")],
        [_button("Стоп % −", "set:stop_pct:-"), _button("Стоп % +", "set:stop_pct:+")],
        [
            _button("Лимит капитала −", "set:capital_limit:-"),
            _button("Лимит капитала +", "set:capital_limit:+"),
        ],
        duration_row,
        [_button("◀️ Назад", "menu:main")],
    ]
    return text, keyboard


def render_pair_menu(symbol: str) -> tuple[str, InlineKeyboard]:
    """Единственный доступный вариант сейчас (Фаза 8) — форма готова под расширение,
    но новую пару нельзя включать без отдельного прогона `validate run` (см. CLAUDE.md)."""
    text = (
        "💱 Торговая пара\n\n"
        "Сейчас торгуется только одна пара — новые появятся после отдельной "
        "walk-forward/sensitivity/Monte Carlo валидации."
    )
    keyboard: InlineKeyboard = [
        [_button(f"✓ {symbol}", "noop")],
        [_button("◀️ Назад", "menu:main")],
    ]
    return text, keyboard


def render_history_menu(db_path: Path, *, symbol: str, mode: str) -> tuple[str, InlineKeyboard]:
    trades = recent_trades(db_path, symbol=symbol, mode=mode, limit=10)
    summary = session_summary(trades)
    if not trades:
        body = "Сделок пока нет."
    else:
        lines = []
        for t in trades:
            pnl = f"{t.pnl:+.2f}" if t.pnl is not None else "?"
            lines.append(f"{t.closed_at or '?'} {t.direction} qty={t.qty:.6f} PnL={pnl}")
        body = "\n".join(lines)
    text = (
        f"📊 История сделок ({mode})\n\n"
        f"{body}\n\n"
        f"Итог сессии: {summary.total_pnl:+.2f} USDT, "
        f"{summary.num_wins} из {summary.num_trades} успешных "
        f"({summary.win_rate_pct:.0f}%)"
    )
    keyboard: InlineKeyboard = [[_button("◀️ Назад", "menu:main")]]
    return text, keyboard


def render_live_confirmation() -> tuple[str, InlineKeyboard]:
    text = (
        "⚠️ Вы собираетесь переключиться на РЕАЛЬНЫЙ счёт — агент начнёт торговать "
        "настоящими деньгами на Bybit.\n\nПодтвердите переключение."
    )
    keyboard: InlineKeyboard = [
        [_button("✅ Да, торгую реальными деньгами", "confirm:live")],
        [_button("❌ Отмена", "cancel:live")],
    ]
    return text, keyboard


@dataclass(frozen=True)
class _Reply:
    text: str
    keyboard: InlineKeyboard | None = None


class TelegramCommandListener:
    """Long-polling поток команд /status /positions /pnl /stop /start. Реагирует
    только на сообщения из allowed_chat_id — все остальные молча игнорируются, чтобы
    посторонний не мог ни узнать статус бота, ни поставить его на паузу."""

    def __init__(
        self,
        *,
        client: TelegramClient,
        allowed_chat_id: str,
        state: TradingState,
        broker_switch: BrokerSwitch | None = None,
        poll_interval_sec: float = 2.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self._client = client
        self._allowed_chat_id = allowed_chat_id
        self._state = state
        self._broker_switch = broker_switch
        self._poll_interval_sec = poll_interval_sec
        self._logger = logger
        self._offset: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="telegram-command-listener", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                updates = self._client.get_updates(
                    offset=self._offset, timeout_sec=self._poll_interval_sec
                )
            except Exception as exc:
                if self._logger is not None:
                    log_event(
                        self._logger, "telegram_poll_failed", level=logging.ERROR, error=str(exc)
                    )
                time.sleep(self._poll_interval_sec)
                continue
            for update in updates:
                self._offset = update["update_id"] + 1
                self._handle_update(update)

    def _handle_update(self, update: dict[str, Any]) -> None:
        callback_query = update.get("callback_query")
        if callback_query is not None:
            self._handle_callback_query(callback_query)
            return

        message = update.get("message")
        if not message:
            return
        chat_id = str(message.get("chat", {}).get("id", ""))
        if chat_id != self._allowed_chat_id:
            return
        text = (message.get("text") or "").strip()
        reply = self._handle_command(text)
        if reply is not None:
            self._client.send_message(chat_id, reply.text, reply_markup=reply.keyboard)

    def _handle_command(self, text: str) -> _Reply | None:
        if not text:
            return None
        command = text.split()[0].lower()
        if command == "/status":
            return _Reply(self._state.status_text())
        if command == "/positions":
            return _Reply(self._state.positions_text())
        if command == "/pnl":
            return _Reply(self._state.pnl_text())
        if command == "/stop":
            self._state.set_paused(True)
            return _Reply(
                "Торговля приостановлена: новые позиции открываться не будут. "
                "/start — возобновить."
            )
        if command == "/start":
            self._state.set_paused(False)
            settings = read_agent_settings(self._state.db_path)
            if settings is None:
                return _Reply("Торговля возобновлена.")
            menu_text, keyboard = render_main_menu(self._state, settings, self._broker_switch)
            return _Reply(f"Торговля возобновлена.\n\n{menu_text}", keyboard)
        return _Reply("Неизвестная команда. Доступно: /status /positions /pnl /stop /start")

    # --- инлайн-кнопки (Фаза 8) ------------------------------------------------------

    def _handle_callback_query(self, callback_query: dict[str, Any]) -> None:
        callback_id = str(callback_query.get("id", ""))
        chat_id = str(callback_query.get("message", {}).get("chat", {}).get("id", ""))
        if chat_id != self._allowed_chat_id:
            self._client.answer_callback_query(callback_id)
            return

        data = str(callback_query.get("data") or "")
        reply, toast = self._handle_callback_data(data)
        self._client.answer_callback_query(callback_id, text=toast)
        if reply is not None:
            self._client.send_message(chat_id, reply.text, reply_markup=reply.keyboard)

    def _handle_callback_data(self, data: str) -> tuple[_Reply | None, str | None]:
        if data == "noop":
            return None, None
        if data == "menu:main":
            return self._main_menu_reply(), None
        if data == "menu:strategy":
            return self._strategy_menu_reply()
        if data == "menu:pair":
            text, keyboard = render_pair_menu(self._state.symbol)
            return _Reply(text, keyboard), None
        if data == "menu:history":
            mode = (
                self._broker_switch.active_mode()
                if self._broker_switch is not None
                else self._state.mode
            )
            text, keyboard = render_history_menu(
                self._state.db_path, symbol=self._state.symbol, mode=mode
            )
            return _Reply(text, keyboard), None
        if data == "run:start":
            self._state.set_paused(False)
            return self._main_menu_reply(), "Торговля возобновлена"
        if data == "run:stop":
            self._state.set_paused(True)
            return self._main_menu_reply(), "Торговля приостановлена"
        if data == "toggle:demo":
            if self._broker_switch is not None:
                self._broker_switch.switch_to_paper()
            return self._main_menu_reply(), "Демо-режим активен"
        if data == "toggle:live_request":
            if self._broker_switch is None or not self._broker_switch.can_go_live():
                return None, (
                    "Реальный режим недоступен для этого запуска "
                    "(нужны --live, dry_run: false и ключи в .env)"
                )
            text, keyboard = render_live_confirmation()
            return _Reply(text, keyboard), None
        if data == "confirm:live":
            if self._broker_switch is None:
                return None, "Реальный режим недоступен для этого запуска"
            result = self._broker_switch.switch_to_live()
            toast = "Переключено на реальный счёт" if result.matches else (
                f"Не удалось переключиться: {result.detail}"
            )
            return self._main_menu_reply(), toast
        if data == "cancel:live":
            return self._main_menu_reply(), "Отменено"
        if data.startswith("set:"):
            return self._handle_set(data)
        if data.startswith("duration:"):
            return self._handle_duration(data)
        return None, None

    def _main_menu_reply(self) -> _Reply:
        settings = read_agent_settings(self._state.db_path)
        text, keyboard = render_main_menu(self._state, settings, self._broker_switch)
        return _Reply(text, keyboard)

    def _strategy_menu_reply(self) -> tuple[_Reply | None, str | None]:
        settings = read_agent_settings(self._state.db_path)
        if settings is None:
            return None, "Настройки ещё не готовы"
        text, keyboard = render_strategy_menu(settings)
        return _Reply(text, keyboard), None

    def _handle_set(self, data: str) -> tuple[_Reply | None, str | None]:
        parts = data.split(":")
        if len(parts) != 3:
            return None, None
        _, field_key, direction = parts
        if direction not in ("+", "-"):
            return None, None
        settings = read_agent_settings(self._state.db_path)
        if settings is None:
            return None, "Настройки ещё не готовы"

        updated = apply_field_delta(settings, field_key, cast(Literal["+", "-"], direction))
        if updated is None:
            text, keyboard = render_strategy_menu(settings)
            return _Reply(text, keyboard), "Недопустимое значение"

        save_agent_settings(self._state.db_path, updated)
        text, keyboard = render_strategy_menu(updated)
        return _Reply(text, keyboard), None

    def _handle_duration(self, data: str) -> tuple[_Reply | None, str | None]:
        _, _, preset = data.partition(":")
        if preset not in ("1h", "4h", "24h", "none"):
            return None, None
        settings = read_agent_settings(self._state.db_path)
        if settings is None:
            return None, "Настройки ещё не готовы"

        updated = with_duration_preset(settings, cast(DurationPreset, preset))
        save_agent_settings(self._state.db_path, updated)
        text, keyboard = render_strategy_menu(updated)
        return _Reply(text, keyboard), None
