from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from tradingbot.risk.config import RiskConfig
from tradingbot.strategy.ema_cross import EmaCrossParams

DurationPreset = Literal["1h", "4h", "24h", "none"]

_DURATION_HOURS: dict[DurationPreset, int | None] = {"1h": 1, "4h": 4, "24h": 24, "none": None}


def duration_preset_hours(preset: DurationPreset) -> int | None:
    """None означает "без лимита времени на сделку" (текущее поведение по умолчанию)."""
    return _DURATION_HOURS[preset]


@dataclass(frozen=True)
class AgentSettings:
    """Параметры агента, редактируемые кнопками из Telegram (Фаза 8) без рестарта процесса.

    daily_loss_limit_pct и max_drawdown_kill_switch_pct сюда намеренно не входят — это
    предохранители от слива депозита, они остаются только в config/risk.yaml (см.
    CLAUDE.md, жёсткие правила проекта); их случайное отключение прямо в чате было бы
    опаснее, чем неудобство лишнего похода в конфиг-файл.
    """

    symbol: str
    fast_period: int
    slow_period: int
    trend_filter_period: int
    risk_per_trade_pct: float
    stop_loss_pct: float
    capital_limit_usd: float | None
    duration_preset: DurationPreset
    updated_at: datetime

    def to_ema_params(self) -> EmaCrossParams:
        return EmaCrossParams(
            fast_period=self.fast_period,
            slow_period=self.slow_period,
            trend_filter_period=self.trend_filter_period,
        )


def default_agent_settings(
    *,
    symbol: str,
    strategy_params: EmaCrossParams,
    risk_config: RiskConfig,
    now: datetime | None = None,
) -> AgentSettings:
    """Сид настроек из текущих YAML при первом запуске — поведение агента не меняется,
    пока пользователь сам не поправит что-то в Telegram (capital_limit_usd=None,
    duration_preset="none" воспроизводят сегодняшнее поведение один в один)."""
    return AgentSettings(
        symbol=symbol,
        fast_period=strategy_params.fast_period,
        slow_period=strategy_params.slow_period,
        trend_filter_period=strategy_params.trend_filter_period,
        risk_per_trade_pct=risk_config.risk_per_trade_pct,
        stop_loss_pct=risk_config.stop_loss_pct,
        capital_limit_usd=None,
        duration_preset="none",
        updated_at=now or datetime.now(UTC),
    )


def read_agent_settings(db_path: Path) -> AgentSettings | None:
    """None, если строка ещё не создана (агент ни разу не запускался с этой БД) —
    вызывающий код (ops/telegram.py) должен обработать это как "настройки ещё не
    готовы", не падать."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM agent_settings WHERE id = 1").fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return AgentSettings(
        symbol=row["symbol"],
        fast_period=row["fast_period"],
        slow_period=row["slow_period"],
        trend_filter_period=row["trend_filter_period"],
        risk_per_trade_pct=row["risk_per_trade_pct"],
        stop_loss_pct=row["stop_loss_pct"],
        capital_limit_usd=row["capital_limit_usd"],
        duration_preset=row["duration_preset"],
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def load_agent_settings(db_path: Path, *, default: AgentSettings) -> AgentSettings:
    """Как read_agent_settings, но если строки ещё нет (первый запуск после апгрейда) —
    сохраняет и возвращает default, а не None. Вызывается один раз при старте
    cli.py::live_run, чтобы засеять таблицу до того, как заработает Telegram-листенер."""
    existing = read_agent_settings(db_path)
    if existing is not None:
        return existing
    save_agent_settings(db_path, default)
    return default


def save_agent_settings(db_path: Path, settings: AgentSettings) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """INSERT INTO agent_settings
               (id, symbol, fast_period, slow_period, trend_filter_period,
                risk_per_trade_pct, stop_loss_pct, capital_limit_usd, duration_preset, updated_at)
               VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 symbol = excluded.symbol,
                 fast_period = excluded.fast_period,
                 slow_period = excluded.slow_period,
                 trend_filter_period = excluded.trend_filter_period,
                 risk_per_trade_pct = excluded.risk_per_trade_pct,
                 stop_loss_pct = excluded.stop_loss_pct,
                 capital_limit_usd = excluded.capital_limit_usd,
                 duration_preset = excluded.duration_preset,
                 updated_at = excluded.updated_at""",
            (
                settings.symbol,
                settings.fast_period,
                settings.slow_period,
                settings.trend_filter_period,
                settings.risk_per_trade_pct,
                settings.stop_loss_pct,
                settings.capital_limit_usd,
                settings.duration_preset,
                settings.updated_at.isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


@dataclass(frozen=True)
class _FieldStep:
    attr: str
    step: float
    minimum: float
    maximum: float
    is_int: bool = False
    round_ndigits: int = 4


# Ключи используются как есть в callback_data кнопок Telegram ("set:risk_pct:+" и т.п.),
# см. ops/telegram.py — единственное место, откуда должны прилетать правки настроек.
ADJUSTABLE_FIELDS: dict[str, _FieldStep] = {
    "fast_period": _FieldStep("fast_period", step=1, minimum=1, maximum=500, is_int=True),
    "slow_period": _FieldStep("slow_period", step=1, minimum=2, maximum=1000, is_int=True),
    "trend_filter_period": _FieldStep(
        "trend_filter_period", step=1, minimum=3, maximum=2000, is_int=True
    ),
    "risk_pct": _FieldStep("risk_per_trade_pct", step=0.001, minimum=0.0005, maximum=0.05),
    "stop_pct": _FieldStep("stop_loss_pct", step=0.005, minimum=0.005, maximum=0.2),
    "capital_limit": _FieldStep(
        "capital_limit_usd", step=100.0, minimum=0.0, maximum=10_000_000.0, round_ndigits=2
    ),
}


def apply_field_delta(
    settings: AgentSettings,
    field_key: str,
    direction: Literal["+", "-"],
    *,
    now: datetime | None = None,
) -> AgentSettings | None:
    """Правка одного поля кнопкой +/-. Возвращает None, если результат невалиден
    (нарушает slow>fast/trend>slow или выходит за разумные границы) — в этом случае
    значение просто не меняется, вызывающий код (ops/telegram.py) не сохраняет изменение
    и показывает короткое пояснение через answerCallbackQuery."""
    step_def = ADJUSTABLE_FIELDS.get(field_key)
    if step_def is None:
        return None
    sign = 1 if direction == "+" else -1
    current = getattr(settings, step_def.attr)

    if step_def.attr == "capital_limit_usd":
        base = current if current is not None else 0.0
        raw = base + sign * step_def.step
        if raw <= 0:
            new_value: float | int | None = None
        elif raw > step_def.maximum:
            return None
        else:
            new_value = round(raw, step_def.round_ndigits)
    else:
        raw = current + sign * step_def.step
        new_value = int(round(raw)) if step_def.is_int else round(raw, step_def.round_ndigits)
        if not (step_def.minimum <= new_value <= step_def.maximum):
            return None

    # dataclasses.replace с динамическим именем поля не проверяется mypy-плагином
    # dataclasses статически (он ожидает литеральные имена полей как kwargs) —
    # корректность и так проверяется ниже через _is_valid(candidate).
    updates: dict[str, Any] = {step_def.attr: new_value, "updated_at": now or datetime.now(UTC)}
    candidate = replace(settings, **updates)
    if not _is_valid(candidate):
        return None
    return candidate


def with_duration_preset(
    settings: AgentSettings, preset: DurationPreset, *, now: datetime | None = None
) -> AgentSettings:
    return replace(settings, duration_preset=preset, updated_at=now or datetime.now(UTC))


def _is_valid(settings: AgentSettings) -> bool:
    try:
        settings.to_ema_params()
    except ValidationError:
        return False
    return True
