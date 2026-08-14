from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOGGER_NAME = "tradingbot"


class JsonFormatter(logging.Formatter):
    """Одна JSON-строка на запись: ts/level/logger/message + произвольные поля из
    log_event(**fields) — так решения live-цикла можно парсить машиной (grep/jq),
    не только читать глазами."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if fields:
            payload.update(fields)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_json_logging(
    *, log_path: Path | None = None, level: int = logging.INFO
) -> logging.Logger:
    """Настраивает логгер "tradingbot" на JSON-строки в stdout и, если задан
    log_path, дополнительно в файл (для healthcheck/логротации на VPS). Вызывать
    один раз за процесс (CLI-команда) — повторный вызов пересоздаёт хендлеры, а не
    дублирует их."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = JsonFormatter()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_event(
    logger: logging.Logger, message: str, level: int = logging.INFO, **fields: Any
) -> None:
    """message — короткое человекочитаемое событие ("decision", "alert", ...),
    fields — структурные данные (bar_time, signal, action, equity, ...)."""
    logger.log(level, message, extra={"fields": fields})
