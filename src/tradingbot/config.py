from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel


class CommissionConfig(BaseModel):
    taker: float
    maker: float


class ExchangeConfig(BaseModel):
    exchange: str
    category: str
    symbol: str
    testnet: bool
    # Demo Trading (api-demo.bybit.com) — отдельно от testnet.bybit.com: использует
    # реальный аккаунт bybit.com с виртуальным балансом. Ключи из testnet.bybit.com и
    # Demo Trading НЕ взаимозаменяемы (см. pybit HTTP(testnet=..., demo=...)).
    demo: bool = False
    timeframe: str
    commission: CommissionConfig
    slippage_pct: float
    backfill_start: date


def load_exchange_config(path: Path = Path("config/exchange.yaml")) -> ExchangeConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExchangeConfig.model_validate(raw)
