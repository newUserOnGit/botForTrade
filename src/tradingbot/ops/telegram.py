from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib import request

from tradingbot.execution.broker import Broker
from tradingbot.ops.logging_setup import log_event
from tradingbot.ops.pnl import today_equity_change, today_realized_pnl
from tradingbot.risk.manager import RiskManager


class TelegramClient(Protocol):
    def send_message(self, chat_id: str, text: str) -> None: ...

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

    def send_message(self, chat_id: str, text: str) -> None:
        self._call("sendMessage", {"chat_id": chat_id, "text": text})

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
        self, *, symbol: str, mode: str, broker: Broker, risk_manager: RiskManager, db_path: Path
    ) -> None:
        self.symbol = symbol
        self.mode = mode
        self.broker = broker
        self.risk_manager = risk_manager
        self.db_path = db_path
        self._lock = threading.Lock()
        self._paused = False
        self._last_alert_key: str | None = None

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
        poll_interval_sec: float = 2.0,
        logger: logging.Logger | None = None,
    ) -> None:
        self._client = client
        self._allowed_chat_id = allowed_chat_id
        self._state = state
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
        message = update.get("message")
        if not message:
            return
        chat_id = str(message.get("chat", {}).get("id", ""))
        if chat_id != self._allowed_chat_id:
            return
        text = (message.get("text") or "").strip()
        reply = self._handle_command(text)
        if reply is not None:
            self._client.send_message(chat_id, reply)

    def _handle_command(self, text: str) -> str | None:
        if not text:
            return None
        command = text.split()[0].lower()
        if command == "/status":
            return self._state.status_text()
        if command == "/positions":
            return self._state.positions_text()
        if command == "/pnl":
            return self._state.pnl_text()
        if command == "/stop":
            self._state.set_paused(True)
            return (
                "Торговля приостановлена: новые позиции открываться не будут. "
                "/start — возобновить."
            )
        if command == "/start":
            self._state.set_paused(False)
            return "Торговля возобновлена."
        return "Неизвестная команда. Доступно: /status /positions /pnl /stop /start"
