from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from tradingbot.execution.config import ExecutionConfig


class StreamConnection(Protocol):
    """Минимальный контракт соединения, которым оборачивается ReconnectingStream. Не
    завязан на конкретную WS-библиотеку — реальная реализация оборачивает
    pybit.unified_trading.WebSocket, тестовая — фейковый объект без сети."""

    def recv(self, timeout: float) -> object | None:
        """Следующее сообщение или None, если за timeout секунд ничего не пришло —
        это не ошибка, а обычная тишина в канале."""
        ...

    def close(self) -> None: ...


class StreamLost(Exception):
    """Соединение разорвано или залипло (heartbeat timeout) — пора переподключаться.

    received_any говорит, успел ли этот коннект получить хоть одно сообщение до обрыва
    — _read_loop выходит только через это исключение (никогда обычным return), поэтому
    это единственный способ пронести флаг обратно в run() для сброса backoff.
    """

    def __init__(self, message: str, *, received_any: bool = False) -> None:
        super().__init__(message)
        self.received_any = received_any


@dataclass
class ReconnectingStream:
    """Реконнект с экспоненциальным backoff и детект залипшего стрима (heartbeat
    timeout) поверх любого источника сообщений, реализующего StreamConnection.

    connect_fn вызывается заново на каждой попытке подключения — там реальная
    реализация создаёт новый pybit WebSocket и подписывается на нужные топики.
    clock/sleep инжектируются, чтобы тесты не ждали реальное время.
    """

    connect_fn: Callable[[], StreamConnection]
    config: ExecutionConfig
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    recv_poll_timeout_sec: float = 1.0

    def run(
        self, on_message: Callable[[object], None], *, max_reconnects: int | None = None
    ) -> None:
        """Цикл: коннект → чтение сообщений → при потере/залипании стрима реконнект
        с backoff. Бесконечный, если max_reconnects не задан — для CLI live/dry-run;
        ограниченный — для тестов и контролируемой остановки.

        Backoff считается по числу подряд идущих НЕудачных попыток: если соединение
        успело получить хотя бы одно сообщение перед обрывом, счётчик сбрасывается —
        иначе стрим, который стабильно работал часами и один раз моргнул, реконнектился
        бы с уже накопленной большой задержкой вместо начальной.
        """
        total_attempts = 0
        consecutive_failures = 0
        while max_reconnects is None or total_attempts <= max_reconnects:
            try:
                conn = self.connect_fn()
            except Exception:
                total_attempts += 1
                consecutive_failures += 1
                if max_reconnects is not None and total_attempts > max_reconnects:
                    break
                self._backoff_sleep(consecutive_failures)
                continue

            received_any = False
            try:
                self._read_loop(conn, on_message)
            except StreamLost as exc:
                received_any = exc.received_any
            finally:
                conn.close()

            total_attempts += 1
            consecutive_failures = 0 if received_any else consecutive_failures + 1
            if max_reconnects is not None and total_attempts > max_reconnects:
                break
            self._backoff_sleep(max(consecutive_failures, 1))

    def _read_loop(self, conn: StreamConnection, on_message: Callable[[object], None]) -> None:
        """Читает сообщения, пока стрим жив. Выходит только через StreamLost (никогда
        обычным return) — флаг received_any на исключении несёт информацию для run()."""
        last_message_at = self.clock()
        received_any = False
        while True:
            try:
                message = conn.recv(self.recv_poll_timeout_sec)
            except Exception as exc:
                raise StreamLost(f"ошибка чтения потока: {exc}", received_any=received_any) from exc

            now = self.clock()
            if message is not None:
                last_message_at = now
                received_any = True
                on_message(message)
            if now - last_message_at > self.config.ws_heartbeat_timeout_sec:
                raise StreamLost(
                    "heartbeat timeout: нет сообщений слишком долго", received_any=received_any
                )

    def _backoff_sleep(self, attempt: int) -> None:
        delay = min(
            self.config.ws_reconnect_initial_delay_sec * (2 ** (attempt - 1)),
            self.config.ws_reconnect_max_delay_sec,
        )
        self.sleep(delay)
