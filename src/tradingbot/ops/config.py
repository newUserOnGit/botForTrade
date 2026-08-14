from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class TelegramConfig(BaseModel):
    enabled: bool
    command_poll_interval_sec: float = Field(gt=0)


def load_telegram_config(path: Path = Path("config/telegram.yaml")) -> TelegramConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return TelegramConfig.model_validate(raw)
