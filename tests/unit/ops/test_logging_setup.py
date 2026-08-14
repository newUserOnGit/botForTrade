from __future__ import annotations

import json
import logging
from pathlib import Path

from tradingbot.ops.logging_setup import configure_json_logging, log_event


def test_log_event_writes_json_line_to_file(tmp_path: Path) -> None:
    log_path = tmp_path / "sub" / "tradingbot.jsonl"
    logger = configure_json_logging(log_path=log_path)

    log_event(logger, "decision", bar_time="2026-01-01T00:00:00", signal="long", action="opened")
    for handler in logger.handlers:
        handler.flush()

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["message"] == "decision"
    assert record["signal"] == "long"
    assert record["action"] == "opened"
    assert record["level"] == "INFO"
    assert "ts" in record


def test_configure_json_logging_replaces_handlers_on_repeated_call(tmp_path: Path) -> None:
    log_path = tmp_path / "tradingbot.jsonl"
    configure_json_logging(log_path=log_path)
    logger = configure_json_logging(log_path=log_path)

    assert len(logger.handlers) == 2


def test_log_event_supports_warning_level(tmp_path: Path) -> None:
    log_path = tmp_path / "tradingbot.jsonl"
    logger = configure_json_logging(log_path=log_path)

    log_event(logger, "kill-switch triggered", level=logging.WARNING, equity=100.0)
    for handler in logger.handlers:
        handler.flush()

    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert record["level"] == "WARNING"
    assert record["equity"] == 100.0
