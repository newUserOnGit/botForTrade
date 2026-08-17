from __future__ import annotations

from pathlib import Path

import yaml

from tradingbot.strategy.base import Strategy
from tradingbot.strategy.donchian_breakout import DonchianBreakoutParams, DonchianBreakoutStrategy
from tradingbot.strategy.ema_cross import EmaCrossParams, EmaCrossStrategy

_KNOWN_STRATEGIES = ("ema_cross", "donchian_breakout")


def load_strategy(path: Path) -> tuple[Strategy, int]:
    """Читает name: из YAML стратегии и строит соответствующий класс.

    Возвращает (strategy, warmup_bars) — warmup_bars нужен вызывающему коду для
    бэктеста и проверки на look-ahead bias (find_lookahead_bias). Используется
    `tradingbot backtest run`; `validate run` и `live run` пока жёстко на ema_cross —
    walk-forward опирается на сетку параметров, специфичную для EMA-кроссовера
    (validation/param_grid.py), а live-цикл — на Telegram-панель настроек агента
    (execution/agent_settings.py), тоже завязанную на EmaCrossParams. Обобщение обоих
    на произвольную стратегию — отдельная, более крупная задача.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    name = raw.get("name")

    if name == "ema_cross":
        ema_params = EmaCrossParams.model_validate(raw["params"])
        return EmaCrossStrategy(ema_params), ema_params.trend_filter_period

    if name == "donchian_breakout":
        donchian_params = DonchianBreakoutParams.model_validate(raw["params"])
        return DonchianBreakoutStrategy(donchian_params), donchian_params.warmup_bars

    raise ValueError(
        f"Неизвестное имя стратегии {name!r} в {path} — ожидается одно из {_KNOWN_STRATEGIES}"
    )
