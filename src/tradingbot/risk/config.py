from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RiskConfig(BaseModel):
    risk_per_trade_pct: float = Field(gt=0, le=1)
    stop_loss_pct: float = Field(gt=0, le=1)
    daily_loss_limit_pct: float = Field(gt=0, le=1)
    max_drawdown_kill_switch_pct: float = Field(gt=0, le=1)
    max_concurrent_positions: int = Field(ge=1)
    max_exposure_per_symbol_pct: float = Field(gt=0, le=1)


def load_risk_config(path: Path = Path("config/risk.yaml")) -> RiskConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RiskConfig.model_validate(raw)
