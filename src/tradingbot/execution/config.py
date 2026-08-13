from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ExecutionConfig(BaseModel):
    dry_run: bool
    poll_interval_sec: float = Field(gt=0)
    order_max_retries: int = Field(ge=0)
    order_retry_initial_delay_sec: float = Field(gt=0)
    order_retry_max_delay_sec: float = Field(gt=0)
    ws_reconnect_initial_delay_sec: float = Field(gt=0)
    ws_reconnect_max_delay_sec: float = Field(gt=0)
    ws_heartbeat_timeout_sec: float = Field(gt=0)


def load_execution_config(path: Path = Path("config/execution.yaml")) -> ExecutionConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExecutionConfig.model_validate(raw)
