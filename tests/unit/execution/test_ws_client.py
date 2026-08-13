from __future__ import annotations

from typing import Any

from tradingbot.execution.config import ExecutionConfig
from tradingbot.execution.ws_client import ReconnectingStream


def _config(**overrides: Any) -> ExecutionConfig:
    base: dict[str, Any] = {
        "dry_run": True,
        "poll_interval_sec": 1.0,
        "order_max_retries": 3,
        "order_retry_initial_delay_sec": 0.5,
        "order_retry_max_delay_sec": 30.0,
        "ws_reconnect_initial_delay_sec": 1.0,
        "ws_reconnect_max_delay_sec": 60.0,
        "ws_heartbeat_timeout_sec": 10.0,
    }
    base.update(overrides)
    return ExecutionConfig(**base)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class FakeConnection:
    """messages — список сообщений; после того как он опустеет, recv() возвращает
    None (имитация тишины) до бесконечности. Каждый вызов recv() двигает fake-часы
    на tick секунд вперёд, как будто прошло время ожидания."""

    def __init__(self, messages: list[Any], clock: FakeClock, tick: float = 1.0) -> None:
        self._messages = list(messages)
        self._clock = clock
        self._tick = tick
        self.closed = False

    def recv(self, timeout: float) -> object | None:
        self._clock.advance(self._tick)
        if self._messages:
            return self._messages.pop(0)
        return None

    def close(self) -> None:
        self.closed = True


def test_processes_messages_in_order() -> None:
    clock = FakeClock()
    conn = FakeConnection(["a", "b", "c"], clock, tick=1.0)
    stream = ReconnectingStream(
        connect_fn=lambda: conn,
        config=_config(ws_heartbeat_timeout_sec=2.5),
        clock=clock,
        sleep=lambda _: None,
    )
    received: list[Any] = []

    stream.run(received.append, max_reconnects=0)

    assert received == ["a", "b", "c"]
    assert conn.closed


def test_reconnects_after_connect_failure_with_backoff() -> None:
    clock = FakeClock()
    connect_calls = 0

    def connect_fn() -> FakeConnection:
        nonlocal connect_calls
        connect_calls += 1
        if connect_calls == 1:
            raise ConnectionError("boom")
        return FakeConnection([], clock, tick=100.0)  # сразу же превышает heartbeat timeout

    sleeps: list[float] = []
    stream = ReconnectingStream(
        connect_fn=connect_fn,
        config=_config(
            ws_reconnect_initial_delay_sec=1.0,
            ws_reconnect_max_delay_sec=10.0,
            ws_heartbeat_timeout_sec=5.0,
        ),
        clock=clock,
        sleep=sleeps.append,
    )

    stream.run(lambda m: None, max_reconnects=1)

    assert connect_calls == 2
    assert sleeps == [1.0]


def test_multiple_reconnects_use_increasing_backoff() -> None:
    clock = FakeClock()
    connect_count = 0

    def connect_fn() -> FakeConnection:
        nonlocal connect_count
        connect_count += 1
        return FakeConnection([], clock, tick=100.0)

    sleeps: list[float] = []
    stream = ReconnectingStream(
        connect_fn=connect_fn,
        config=_config(
            ws_reconnect_initial_delay_sec=1.0,
            ws_reconnect_max_delay_sec=100.0,
            ws_heartbeat_timeout_sec=5.0,
        ),
        clock=clock,
        sleep=sleeps.append,
    )

    stream.run(lambda m: None, max_reconnects=3)

    assert connect_count == 4  # изначальный коннект + 3 реконнекта
    assert sleeps == [1.0, 2.0, 4.0]


def test_backoff_resets_after_successful_message_receipt() -> None:
    clock = FakeClock()
    connect_calls = 0

    def connect_fn() -> FakeConnection:
        nonlocal connect_calls
        connect_calls += 1
        if connect_calls == 1:
            raise ConnectionError("boom")
        if connect_calls == 2:
            return FakeConnection(["msg"], clock, tick=1.0)
        raise ConnectionError("boom again")

    sleeps: list[float] = []
    stream = ReconnectingStream(
        connect_fn=connect_fn,
        config=_config(
            ws_reconnect_initial_delay_sec=1.0,
            ws_reconnect_max_delay_sec=100.0,
            ws_heartbeat_timeout_sec=1.5,
        ),
        clock=clock,
        sleep=sleeps.append,
    )

    stream.run(lambda m: None, max_reconnects=2)

    assert connect_calls == 3
    # 1-я неудача -> backoff 1.0; успешный коннект получил сообщение -> счётчик
    # сброшен; следующая неудача снова считается "первой" (backoff 1.0, не 2.0)
    assert sleeps == [1.0, 1.0]


def test_stream_error_during_recv_triggers_reconnect() -> None:
    clock = FakeClock()

    class ErroringConnection:
        def __init__(self) -> None:
            self.closed = False

        def recv(self, timeout: float) -> object | None:
            raise RuntimeError("сеть моргнула")

        def close(self) -> None:
            self.closed = True

    conn = ErroringConnection()
    sleeps: list[float] = []
    stream = ReconnectingStream(
        connect_fn=lambda: conn,
        config=_config(ws_reconnect_initial_delay_sec=0.5, ws_reconnect_max_delay_sec=5.0),
        clock=clock,
        sleep=sleeps.append,
    )

    stream.run(lambda m: None, max_reconnects=1)

    assert conn.closed
    assert sleeps == [0.5]
