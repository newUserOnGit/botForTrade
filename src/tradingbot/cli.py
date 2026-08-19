from __future__ import annotations

import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import typer
from dotenv import load_dotenv

from tradingbot.backtest.engine import BacktestConfig, run_backtest
from tradingbot.backtest.lookahead_check import find_lookahead_bias
from tradingbot.backtest.metrics import compute_metrics, sanity_warnings
from tradingbot.backtest.report import write_backtest_report_html
from tradingbot.config import load_exchange_config
from tradingbot.data.interval import bybit_interval
from tradingbot.data.loader import BybitKlineClient, fetch_incremental
from tradingbot.data.report import write_quality_report_html
from tradingbot.data.storage import init_db, read_ohlcv_parquet
from tradingbot.data.validator import validate_ohlcv
from tradingbot.execution.agent_settings import default_agent_settings, load_agent_settings
from tradingbot.execution.broker import Broker
from tradingbot.execution.broker_switch import BrokerSwitch
from tradingbot.execution.bybit_broker import BybitBroker
from tradingbot.execution.config import load_execution_config
from tradingbot.execution.live_trader import DecisionResult, run_live_loop
from tradingbot.execution.paper_broker import PaperBroker
from tradingbot.execution.reconciliation import ReconciliationResult
from tradingbot.ops.baseline import load_baseline_metrics, write_baseline_metrics
from tradingbot.ops.config import load_telegram_config
from tradingbot.ops.daily_report import build_daily_report, format_daily_report_text
from tradingbot.ops.heartbeat import is_stale, read_heartbeat, write_heartbeat
from tradingbot.ops.logging_setup import configure_json_logging, log_event
from tradingbot.ops.regression import compare_to_baseline
from tradingbot.ops.telegram import (
    HttpTelegramClient,
    TelegramCommandListener,
    TelegramNotifier,
    TradingState,
)
from tradingbot.risk.config import load_risk_config
from tradingbot.risk.manager import RiskManager
from tradingbot.risk.risk_backtest import run_risk_managed_backtest
from tradingbot.strategy.ema_cross import EmaCrossStrategy, load_ema_cross_params
from tradingbot.strategy.registry import load_strategy
from tradingbot.validation.holdout import split_holdout
from tradingbot.validation.monte_carlo import run_monte_carlo
from tradingbot.validation.param_grid import build_param_grid
from tradingbot.validation.report import write_validation_report_html
from tradingbot.validation.sensitivity import run_sensitivity_analysis
from tradingbot.validation.verdict import evaluate_thresholds
from tradingbot.validation.walk_forward import run_walk_forward

DEFAULT_INITIAL_CAPITAL = 10_000.0

app = typer.Typer(
    add_completion=False,
    help="Автоматизированный торговый бот: данные, бэктест, валидация, live.",
)
data_app = typer.Typer(add_completion=False, help="Загрузка и проверка исторических данных.")
app.add_typer(data_app, name="data")
backtest_app = typer.Typer(add_completion=False, help="Бэктест стратегии.")
app.add_typer(backtest_app, name="backtest")
validate_app = typer.Typer(add_completion=False, help="Walk-forward / sensitivity / Monte Carlo.")
app.add_typer(validate_app, name="validate")
live_app = typer.Typer(
    add_completion=False, help="Live-исполнение: paper (dry-run) или реальные ордера."
)
app.add_typer(live_app, name="live")
ops_app = typer.Typer(add_completion=False, help="Эксплуатация: healthcheck и т.п.")
app.add_typer(ops_app, name="ops")
report_app = typer.Typer(add_completion=False, help="Отчёты по live/paper исполнению.")
app.add_typer(report_app, name="report")


@data_app.command("pull")
def data_pull(
    config_path: Path = typer.Option(
        Path("config/exchange.yaml"), "--config", help="Путь к конфигу биржи"
    ),
) -> None:
    """Дозагружает историю OHLCV и прогоняет проверку качества данных."""
    load_dotenv()
    cfg = load_exchange_config(config_path)
    client = BybitKlineClient(testnet=cfg.testnet)
    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"

    typer.echo(
        f"Загружаю {cfg.symbol} {cfg.timeframe} ({cfg.exchange}, category={cfg.category})..."
    )
    df = fetch_incremental(
        client,
        category=cfg.category,
        symbol=cfg.symbol,
        interval=bybit_interval(cfg.timeframe),
        timeframe=cfg.timeframe,
        storage_path=storage_path,
        backfill_start=cfg.backfill_start,
    )
    typer.echo(f"Всего свечей в кэше: {len(df)}")

    report = validate_ohlcv(df, symbol=cfg.symbol, timeframe=cfg.timeframe)
    report_path = Path("reports") / f"data_quality_{cfg.symbol}_{cfg.timeframe}.html"
    write_quality_report_html(report, report_path)

    verdict = "PASS" if report.is_clean else "FAIL"
    typer.echo(
        f"Качество данных: {verdict} "
        f"(гэпов={len(report.gaps)}, пропущено свечей={report.missing_candles_total}, "
        f"дублей={report.duplicate_count}, аномалий={len(report.anomalies)}, "
        f"нулевой объём={len(report.zero_volume_timestamps)})"
    )
    typer.echo(f"Отчёт: {report_path}")

    if not report.is_clean:
        raise typer.Exit(code=1)


@data_app.command("init-db")
def data_init_db(
    db_path: Path = typer.Option(Path("db/tradingbot.sqlite3"), "--db", help="Путь к файлу SQLite"),
) -> None:
    """Создаёт/актуализирует схему SQLite (trades, positions, equity_snapshots)."""
    init_db(db_path)
    typer.echo(f"БД готова: {db_path}")


@backtest_app.command("run")
def backtest_run(
    strategy_path: Path = typer.Option(
        Path("config/strategies/example_ma_cross.yaml"), "--strategy", help="Конфиг стратегии"
    ),
    config_path: Path = typer.Option(
        Path("config/exchange.yaml"), "--config", help="Путь к конфигу биржи"
    ),
    risk_config_path: Path = typer.Option(
        Path("config/risk.yaml"), "--risk-config", help="Конфиг риск-менеджмента"
    ),
    no_risk: bool = typer.Option(
        False,
        "--no-risk",
        help="Без риск-менеджмента: вся equity на сделку, без стопа (поведение Фазы 2-3, "
        "для сравнения/отладки — не для решений о реальной торговле).",
    ),
    report_path: Path | None = typer.Option(
        None,
        "--report",
        help="Путь к HTML-отчёту. По умолчанию reports/backtest_{symbol}_{timeframe}.html — "
        "ОБЩИЙ для всех стратегий на этот symbol/timeframe. При сравнении нескольких "
        "стратегий указывайте разные пути, иначе прогоны затрут отчёты друг друга.",
    ),
    baseline_path: Path | None = typer.Option(
        None,
        "--baseline",
        help="Путь к baseline JSON для дневного автоотчёта/regression-check. По умолчанию "
        "reports/backtest_baseline_{symbol}_{timeframe}.json — тот же файл читает "
        "`report daily`/`backtest regression-check` для ЖИВОГО бота. Если тестируете "
        "стратегию, которая сейчас не торгует live, указывайте отдельный путь, иначе "
        "затрёте прод-baseline (это уже случалось).",
    ),
) -> None:
    """Прогоняет бэктест стратегии (по name: в --strategy YAML, см. strategy/registry.py)
    и пишет HTML-отчёт.

    По умолчанию сайзинг позиции и стоп-лосс считает RiskManager (config/risk.yaml) —
    это тот же путь, которым торгует live-исполнение (Фаза 6). Перед запуском
    обязательно проверяет стратегию на look-ahead bias — расхождение останавливает
    бэктест, чтобы не публиковать метрики по стратегии, которая подсматривает в будущее.
    """
    cfg = load_exchange_config(config_path)
    strategy, warmup_bars = load_strategy(strategy_path)

    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"
    df = read_ohlcv_parquet(storage_path)
    if df.empty:
        typer.echo("Нет данных — сначала выполните `tradingbot data pull`.")
        raise typer.Exit(code=1)

    typer.echo("Проверяю стратегию на look-ahead bias...")
    lookahead_result = find_lookahead_bias(strategy, df, warmup_bars=warmup_bars)
    if not lookahead_result.passed:
        typer.echo(
            f"НАЙДЕН LOOK-AHEAD BIAS: {len(lookahead_result.mismatches)} расхождений. "
            "Бэктест остановлен."
        )
        raise typer.Exit(code=1)

    backtest_config = BacktestConfig(
        taker_fee=cfg.commission.taker,
        slippage_pct=cfg.slippage_pct,
        warmup_bars=warmup_bars,
    )

    if no_risk:
        typer.echo("Риск-менеджмент отключён (--no-risk): вся equity на сделку, без стопа.")
        result = run_backtest(df, strategy, config=backtest_config)
    else:
        risk_config = load_risk_config(risk_config_path)
        risk_manager = RiskManager(risk_config, backtest_config.initial_capital)
        result = run_risk_managed_backtest(
            df, strategy, risk_manager=risk_manager, backtest_config=backtest_config
        )

    metrics = compute_metrics(result, timeframe=cfg.timeframe)

    for warning in sanity_warnings(metrics):
        typer.echo(f"ВНИМАНИЕ: {warning}")

    report_path = report_path or Path("reports") / f"backtest_{cfg.symbol}_{cfg.timeframe}.html"
    write_backtest_report_html(
        result, metrics, df, report_path, symbol=cfg.symbol, timeframe=cfg.timeframe
    )

    if not no_risk:
        baseline_path = baseline_path or (
            Path("reports") / f"backtest_baseline_{cfg.symbol}_{cfg.timeframe}.json"
        )
        write_baseline_metrics(
            baseline_path, symbol=cfg.symbol, timeframe=cfg.timeframe, metrics=metrics
        )
        typer.echo(
            f"Бейзлайн для дневного автоотчёта обновлён: {baseline_path} "
            "(--no-risk его не трогает, это не тот прогон, которым торгует live)."
        )

    typer.echo(
        f"Сделок: {metrics.num_trades}, доходность: {metrics.total_return_pct:.2f}%, "
        f"Sharpe: {metrics.sharpe:.2f}, max DD: {metrics.max_drawdown_pct:.2f}%"
    )
    typer.echo(f"Отчёт: {report_path}")


@backtest_app.command("regression-check")
def backtest_regression_check(
    strategy_path: Path = typer.Option(
        Path("config/strategies/example_ma_cross.yaml"), "--strategy", help="Конфиг стратегии"
    ),
    config_path: Path = typer.Option(
        Path("config/exchange.yaml"), "--config", help="Путь к конфигу биржи"
    ),
    risk_config_path: Path = typer.Option(
        Path("config/risk.yaml"), "--risk-config", help="Конфиг риск-менеджмента"
    ),
    baseline_path: Path | None = typer.Option(
        None, "--baseline", help="Путь к baseline JSON (по умолчанию reports/backtest_baseline_"
        "{symbol}_{timeframe}.json, зафиксирован в git)"
    ),
    tolerance_pct: float = typer.Option(
        25.0,
        "--tolerance-pct",
        help="Допустимое относительное отклонение метрики от committed baseline, %. "
        "Намеренно щедрый допуск по умолчанию: это smoke-тест пайплайна для ежедневного "
        "CI (daily.yml), не строгая статистика на один лишний день новых данных.",
    ),
) -> None:
    """Прогоняет риск-managed бэктест на свежих данных и сравнивает метрики с
    baseline, зафиксированным в git (reports/backtest_baseline_*.json). В отличие
    от `backtest run`, НЕ перезаписывает baseline — обновление baseline это
    осознанное решение человека (снова прогнать `backtest run` и закоммитить), не
    автоматика CI. Используется в .github/workflows/daily.yml."""
    cfg = load_exchange_config(config_path)
    params = load_ema_cross_params(strategy_path)
    strategy = EmaCrossStrategy(params)

    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"
    df = read_ohlcv_parquet(storage_path)
    if df.empty:
        typer.echo("Нет данных — сначала выполните `tradingbot data pull`.")
        raise typer.Exit(code=1)

    warmup_bars = params.trend_filter_period
    lookahead_result = find_lookahead_bias(strategy, df, warmup_bars=warmup_bars)
    if not lookahead_result.passed:
        typer.echo(
            f"НАЙДЕН LOOK-AHEAD BIAS: {len(lookahead_result.mismatches)} расхождений. "
            "Регрессионная проверка остановлена."
        )
        raise typer.Exit(code=1)

    backtest_config = BacktestConfig(
        taker_fee=cfg.commission.taker, slippage_pct=cfg.slippage_pct, warmup_bars=warmup_bars
    )
    risk_config = load_risk_config(risk_config_path)
    risk_manager = RiskManager(risk_config, backtest_config.initial_capital)
    result = run_risk_managed_backtest(
        df, strategy, risk_manager=risk_manager, backtest_config=backtest_config
    )
    metrics = compute_metrics(result, timeframe=cfg.timeframe)

    resolved_baseline_path = baseline_path or (
        Path("reports") / f"backtest_baseline_{cfg.symbol}_{cfg.timeframe}.json"
    )
    baseline = load_baseline_metrics(resolved_baseline_path)
    if baseline is None:
        typer.echo(
            f"Baseline не найден: {resolved_baseline_path}. Запустите `tradingbot backtest run` "
            "и закоммитьте получившийся файл — без него не с чем сравнивать."
        )
        raise typer.Exit(code=1)

    deviations = compare_to_baseline(metrics, baseline, tolerance_pct=tolerance_pct)
    for deviation in deviations:
        status = "OK" if deviation.within_tolerance else "ПРЕВЫШЕНО"
        typer.echo(
            f"{deviation.name}: baseline={deviation.baseline:.3f} факт={deviation.actual:.3f} "
            f"[{status}, допуск ±{tolerance_pct:.0f}%]"
        )

    failed = [d for d in deviations if not d.within_tolerance]
    if failed:
        typer.echo(
            f"РЕГРЕССИЯ: {len(failed)} метрик(и) вышли за допуск. Если отклонение ожидаемо "
            "(например, из-за новых данных или рыночных условий) — прогоните "
            "`tradingbot backtest run` и осознанно закоммитьте обновлённый baseline."
        )
        raise typer.Exit(code=1)

    typer.echo("Регрессия не обнаружена.")


@validate_app.command("run")
def validate_run(
    strategy_path: Path = typer.Option(
        Path("config/strategies/example_ma_cross.yaml"), "--strategy", help="Конфиг стратегии"
    ),
    config_path: Path = typer.Option(
        Path("config/exchange.yaml"), "--config", help="Путь к конфигу биржи"
    ),
    train_months: int = typer.Option(12, "--train-months", help="Длина train-окна"),
    test_months: int = typer.Option(3, "--test-months", help="Длина test-окна"),
    holdout_months: int = typer.Option(
        3,
        "--holdout-months",
        help="Последние N месяцев истории полностью исключаются из walk-forward и "
        "sensitivity (не участвуют ни в подборе параметров, ни в их оценке). "
        "0 — отключить.",
    ),
    mc_simulations: int = typer.Option(1000, "--mc-simulations", help="Число Monte Carlo прогонов"),
) -> None:
    """Полная валидация: walk-forward -> sensitivity -> Monte Carlo -> вердикт PASS/FAIL.

    Вердикт считается по метрикам сшитого out-of-sample результата walk-forward (не по
    бэктесту на всей истории — это дало бы оптимистичный, не проверенный результат).

    Последние holdout_months данных вообще не передаются ни в walk-forward, ни в
    sensitivity — это финальный период, который не должен видеть ни подбор параметров,
    ни их оценка. Инструмент намеренно не проверяет на нём стратегию автоматически:
    смысл holdout в том, чтобы посмотреть его один раз, осознанно, перед реальным
    запуском — а не на каждом прогоне validate (иначе это просто ещё одно OOS-окно,
    а не защита от переподгонки самого процесса оптимизации).
    """
    cfg = load_exchange_config(config_path)
    base_params = load_ema_cross_params(strategy_path)
    strategy = EmaCrossStrategy(base_params)
    warmup_bars = base_params.trend_filter_period

    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"
    df = read_ohlcv_parquet(storage_path)
    if df.empty:
        typer.echo("Нет данных — сначала выполните `tradingbot data pull`.")
        raise typer.Exit(code=1)

    typer.echo("Проверяю базовую стратегию на look-ahead bias...")
    lookahead_result = find_lookahead_bias(strategy, df, warmup_bars=warmup_bars)
    if not lookahead_result.passed:
        typer.echo(
            f"НАЙДЕН LOOK-AHEAD BIAS: {len(lookahead_result.mismatches)} расхождений. "
            "Валидация остановлена."
        )
        raise typer.Exit(code=1)

    df, holdout_df = split_holdout(df, holdout_months)
    if not holdout_df.empty:
        holdout_start = holdout_df["open_time"].iloc[0].date()
        holdout_end = holdout_df["open_time"].iloc[-1].date()
        typer.echo(
            f"Holdout: последние {holdout_months} мес. ({holdout_start} - {holdout_end}, "
            f"{len(holdout_df)} баров) исключены из walk-forward и sensitivity."
        )

    backtest_config = BacktestConfig(taker_fee=cfg.commission.taker, slippage_pct=cfg.slippage_pct)
    grid_cells = build_param_grid(base_params)
    grid_params = [params for _, _, params in grid_cells]

    typer.echo(
        f"Walk-forward: train={train_months}мес, test={test_months}мес, сетка={len(grid_params)}..."
    )
    wf_result = run_walk_forward(
        df,
        param_grid=grid_params,
        timeframe=cfg.timeframe,
        backtest_config=backtest_config,
        train_months=train_months,
        test_months=test_months,
        indicator_buffer_bars=warmup_bars,
    )
    if not wf_result.windows or wf_result.combined_result is None:
        typer.echo(
            "Недостаточно истории для walk-forward: нужно минимум "
            f"{train_months + test_months} месяцев данных."
        )
        raise typer.Exit(code=1)
    combined_metrics = compute_metrics(wf_result.combined_result, timeframe=cfg.timeframe)

    typer.echo("Sensitivity-анализ...")
    sens_config = BacktestConfig(
        taker_fee=cfg.commission.taker, slippage_pct=cfg.slippage_pct, warmup_bars=warmup_bars
    )
    sens_result = run_sensitivity_analysis(
        df, base_params, timeframe=cfg.timeframe, backtest_config=sens_config
    )

    typer.echo("Monte Carlo...")
    mc_result = run_monte_carlo(
        wf_result.combined_result.trades,
        initial_capital=backtest_config.initial_capital,
        num_simulations=mc_simulations,
        seed=42,
    )

    verdict = evaluate_thresholds(combined_metrics)

    report_path = Path("reports") / f"validate_{cfg.symbol}_{cfg.timeframe}.html"
    write_validation_report_html(
        report_path,
        symbol=cfg.symbol,
        timeframe=cfg.timeframe,
        verdict=verdict,
        combined_metrics=combined_metrics,
        wf_result=wf_result,
        sens_result=sens_result,
        mc_result=mc_result,
    )

    typer.echo(
        f"OOS: сделок={combined_metrics.num_trades}, Sharpe={combined_metrics.sharpe:.2f}, "
        f"max DD={combined_metrics.max_drawdown_pct:.2f}%, PF={combined_metrics.profit_factor:.2f}"
    )
    if sens_result.is_overfit:
        typer.echo("ВНИМАНИЕ: похоже на переобучение — результат живёт в узкой точке параметров.")
    typer.echo(f"Вердикт: {'PASS' if verdict.passed else 'FAIL'}")
    for reason in verdict.reasons:
        typer.echo(f"  - {reason}")
    typer.echo(f"Отчёт: {report_path}")

    if not verdict.passed:
        raise typer.Exit(code=1)


@live_app.command("run")
def live_run(
    strategy_path: Path = typer.Option(
        Path("config/strategies/example_ma_cross.yaml"), "--strategy", help="Конфиг стратегии"
    ),
    config_path: Path = typer.Option(
        Path("config/exchange.yaml"), "--config", help="Путь к конфигу биржи"
    ),
    risk_config_path: Path = typer.Option(
        Path("config/risk.yaml"), "--risk-config", help="Конфиг риск-менеджмента"
    ),
    execution_config_path: Path = typer.Option(
        Path("config/execution.yaml"), "--execution-config", help="Конфиг исполнения"
    ),
    db_path: Path = typer.Option(Path("db/tradingbot.sqlite3"), "--db", help="Путь к файлу SQLite"),
    initial_capital: float = typer.Option(
        DEFAULT_INITIAL_CAPITAL, "--initial-capital", help="Стартовый капитал для paper-режима"
    ),
    live: bool = typer.Option(
        False,
        "--live",
        help="Реальные ордера на бирже. Без этого флага всегда paper (dry-run), "
        "независимо от config/execution.yaml.",
    ),
    max_iterations: int | None = typer.Option(
        None, "--max-iterations", help="Ограничить число циклов опроса (для отладки/тестов)"
    ),
    log_path: Path = typer.Option(
        Path("logs/tradingbot.jsonl"), "--log-path", help="Файл структурных JSON-логов решений"
    ),
    telegram_config_path: Path = typer.Option(
        Path("config/telegram.yaml"), "--telegram-config", help="Конфиг Telegram-бота"
    ),
) -> None:
    """Живой цикл: paper (dry-run, по умолчанию) или реальная торговля (--live).

    Три независимых предохранителя перед реальными ордерами: явный флаг --live,
    dry_run: false в config/execution.yaml, и явное подтверждение. Отсутствие любого
    из них — торговли не будет. Третий предохранитель (Фаза 8) выглядит по-разному в
    зависимости от Telegram: если Telegram выключен — как раньше, набор символа
    инструмента в консоли перед стартом, брокер сразу live; если включён — процесс
    всегда стартует в paper, а переключение на реальный счёт происходит кнопкой
    "Демо/Реал" в Telegram с отдельным подтверждением, в любой момент, а не только
    при старте (execution/broker_switch.py::BrokerSwitch).
    """
    load_dotenv()
    logger = configure_json_logging(log_path=log_path)
    cfg = load_exchange_config(config_path)
    risk_config = load_risk_config(risk_config_path)
    execution_config = load_execution_config(execution_config_path)
    params = load_ema_cross_params(strategy_path)
    strategy = EmaCrossStrategy(params)

    init_db(db_path)

    telegram_config = load_telegram_config(telegram_config_path)
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    telegram_enabled = bool(telegram_config.enabled and bot_token and chat_id)

    paper_broker = PaperBroker(
        db_path=db_path,
        symbol=cfg.symbol,
        strategy_name=params.model_dump_json(),
        initial_capital=initial_capital,
        taker_fee=cfg.commission.taker,
        slippage_pct=cfg.slippage_pct,
    )

    # Реальный брокер конструируется по двум статическим предохранителям (--live,
    # dry_run: false), как и раньше, но это больше не означает "сразу торговать" —
    # это делает реальный счёт ДОСТУПНЫМ для переключения (Фаза 8, BrokerSwitch).
    # Третий предохранитель (подтверждение) остаётся: в консоли, если Telegram
    # выключен (переключить рантаймом тогда всё равно нечем), или кнопкой в
    # Telegram ("Да, торгую реальными деньгами"), если он включён.
    live_broker: Broker | None = None
    if live:
        if execution_config.dry_run:
            typer.echo(
                "Передан --live, но в config/execution.yaml dry_run: true. "
                "Live-торговля не включена — это осознанный второй предохранитель, "
                "измените execution.yaml, если действительно собираетесь торговать реально."
            )
            raise typer.Exit(code=1)

        api_key = os.environ.get("BYBIT_API_KEY")
        api_secret = os.environ.get("BYBIT_API_SECRET")
        if not api_key or not api_secret:
            typer.echo(
                "BYBIT_API_KEY / BYBIT_API_SECRET не заданы в окружении (.env). Остановлено."
            )
            raise typer.Exit(code=1)

        live_broker = BybitBroker(
            api_key=api_key,
            api_secret=api_secret,
            testnet=cfg.testnet,
            demo=cfg.demo,
            category=cfg.category,
            execution_config=execution_config,
            db_path=db_path,
        )

        if not telegram_enabled:
            typer.echo(
                f"ВНИМАНИЕ: сейчас будут исполняться РЕАЛЬНЫЕ ордера на Bybit для {cfg.symbol}."
            )
            confirmation = typer.prompt(f"Наберите '{cfg.symbol}' для подтверждения")
            if confirmation != cfg.symbol:
                typer.echo("Подтверждение не совпало. Остановлено.")
                raise typer.Exit(code=1)

    broker_switch = BrokerSwitch(
        paper=paper_broker, live=live_broker, symbol=cfg.symbol, db_path=db_path
    )
    if live and not telegram_enabled:
        # Без Telegram нет кнопки, которой переключать позже — активируем сразу, как
        # раньше (сверка с биржей внутри switch_to_live как и в прошлой версии).
        switch_result = broker_switch.switch_to_live()
        if not switch_result.matches:
            typer.echo(f"РАСХОЖДЕНИЕ ПРИ СВЕРКЕ: {switch_result.detail}. Торговля не начата.")
            raise typer.Exit(code=1)

    initial_equity = broker_switch.get_equity()
    risk_manager = RiskManager(risk_config, initial_equity)
    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"

    mode = "LIVE" if broker_switch.active_mode() == "live" else "dry-run (paper)"
    typer.echo(
        f"Режим: {mode}. {cfg.symbol} {cfg.timeframe}, эквити={initial_equity:.2f}, "
        f"опрос каждые {execution_config.poll_interval_sec}с."
    )

    default_settings = default_agent_settings(
        symbol=cfg.symbol, strategy_params=params, risk_config=risk_config
    )
    load_agent_settings(db_path, default=default_settings)  # засеивает таблицу, если пуста

    state: TradingState | None = None
    notifier: TelegramNotifier | None = None
    listener: TelegramCommandListener | None = None

    if telegram_enabled:
        assert bot_token is not None
        assert chat_id is not None
        client = HttpTelegramClient(bot_token)
        notifier = TelegramNotifier(client=client, chat_id=chat_id, logger=logger)
        state = TradingState(
            symbol=cfg.symbol,
            mode=broker_switch.active_mode(),
            broker=broker_switch,
            risk_manager=risk_manager,
            db_path=db_path,
            broker_switch=broker_switch,
        )
        listener = TelegramCommandListener(
            client=client,
            allowed_chat_id=chat_id,
            state=state,
            broker_switch=broker_switch,
            poll_interval_sec=telegram_config.command_poll_interval_sec,
            logger=logger,
        )
    elif telegram_config.enabled and (not bot_token or not chat_id):
        typer.echo(
            "Telegram включён в config/telegram.yaml, но TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID "
            "не заданы в .env — алерты и команды недоступны, торговля продолжится без них."
        )

    def _log_reconciliation(result: ReconciliationResult) -> None:
        if result.matches:
            typer.echo(f"Сверка позиции: OK ({result.exchange_position.side})")
            log_event(logger, "reconciliation", ok=True, side=result.exchange_position.side)
        else:
            typer.echo(f"РАСХОЖДЕНИЕ ПРИ СВЕРКЕ: {result.detail}. Торговля не начата.")
            log_event(
                logger, "reconciliation", level=logging.ERROR, ok=False, detail=result.detail
            )
            if notifier is not None:
                notifier.send(
                    f"⚠️ Расхождение при сверке позиции: {result.detail}. Торговля не начата."
                )

    def _log_decision(result: DecisionResult) -> None:
        suffix = f" ({result.reason})" if result.reason else ""
        typer.echo(f"{result.bar_time} сигнал={result.signal} действие={result.action}{suffix}")
        level = logging.WARNING if result.action == "rejected" else logging.INFO
        log_event(
            logger,
            "decision",
            level=level,
            bar_time=str(result.bar_time),
            symbol=cfg.symbol,
            mode=broker_switch.active_mode(),
            signal=result.signal,
            action=result.action,
            reason=result.reason,
        )
        if state is None or notifier is None:
            return
        if result.action == "closed" and result.reason == "остановлено риск-менеджером":
            cause = "kill-switch" if risk_manager.kill_switch_triggered else "дневной лимит убытка"
            if state.should_alert(f"halt:{cause}"):
                notifier.send(f"🛑 Позиция закрыта принудительно: сработал {cause}.")
        elif result.action == "rejected":
            if state.should_alert(f"rejected:{result.reason}"):
                notifier.send(f"⚠️ Ордер отклонён: {result.reason}")
        else:
            state.should_alert(None)  # сбрасывает дедупликацию halt/reject после нормализации

    def _write_heartbeat(iteration: int) -> None:
        write_heartbeat(db_path, mode=broker_switch.active_mode(), iteration=iteration)

    def _snapshot_live_equity(equity: float) -> None:
        # PaperBroker пишет свои снимки сама (см. run_live_loop); этот колбэк — для
        # брокеров без своей локальной БД (BybitBroker), нужен дневному автоотчёту и
        # /pnl в Telegram одинаково для paper и live.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "INSERT INTO equity_snapshots (ts, equity, mode) VALUES (?, ?, ?)",
                (datetime.now(UTC).isoformat(), equity, broker_switch.active_mode()),
            )
            conn.commit()
        finally:
            conn.close()

    if listener is not None and notifier is not None:
        listener.start()
        notifier.send(
            f"🟢 Бот запущен: {cfg.symbol} {cfg.timeframe}, режим={mode}, "
            f"эквити={initial_equity:.2f}"
        )

    try:
        run_live_loop(
            symbol=cfg.symbol,
            timeframe=cfg.timeframe,
            category=cfg.category,
            backfill_start=cfg.backfill_start,
            storage_path=storage_path,
            db_path=db_path,
            strategy=strategy,
            risk_manager=risk_manager,
            broker=broker_switch,
            poll_interval_sec=execution_config.poll_interval_sec,
            on_reconciliation=_log_reconciliation,
            on_decision=_log_decision,
            on_heartbeat=_write_heartbeat,
            on_equity_snapshot=_snapshot_live_equity,
            is_trading_paused=(state.is_paused if state is not None else (lambda: False)),
            get_broker_mode=broker_switch.active_mode,
            get_agent_settings=lambda: load_agent_settings(db_path, default=default_settings),
            max_iterations=max_iterations,
        )
    finally:
        if listener is not None and notifier is not None:
            notifier.send(f"🔴 Бот остановлен: {cfg.symbol}, режим={mode}")
            listener.stop()


@report_app.command("daily")
def report_daily(
    config_path: Path = typer.Option(
        Path("config/exchange.yaml"), "--config", help="Путь к конфигу биржи"
    ),
    db_path: Path = typer.Option(Path("db/tradingbot.sqlite3"), "--db", help="Путь к файлу SQLite"),
    mode: str = typer.Option(
        "paper", "--mode", help="Какой режим отчитывать: paper или live"
    ),
    baseline_path: Path | None = typer.Option(
        None,
        "--baseline",
        help="Путь к baseline JSON. По умолчанию reports/backtest_baseline_"
        "{symbol}_{timeframe}.json, пишется `tradingbot backtest run`.",
    ),
    telegram_config_path: Path = typer.Option(
        Path("config/telegram.yaml"), "--telegram-config", help="Конфиг Telegram-бота"
    ),
    no_telegram: bool = typer.Option(
        False, "--no-telegram", help="Не отправлять отчёт в Telegram, только вывести в консоль."
    ),
) -> None:
    """Сделки за сегодня, PnL, отклонение от бэктест-бейзлайна. Предназначено для
    ежедневного запуска через cron/systemd timer на VPS (см. deploy/systemd/)."""
    load_dotenv()
    if mode not in ("paper", "live"):
        typer.echo("--mode должен быть paper или live")
        raise typer.Exit(code=1)

    cfg = load_exchange_config(config_path)
    resolved_baseline_path = baseline_path or (
        Path("reports") / f"backtest_baseline_{cfg.symbol}_{cfg.timeframe}.json"
    )

    init_db(db_path)
    report = build_daily_report(
        db_path, symbol=cfg.symbol, mode=mode, baseline_path=resolved_baseline_path
    )
    text = format_daily_report_text(report)
    typer.echo(text)

    if no_telegram:
        return

    telegram_config = load_telegram_config(telegram_config_path)
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if telegram_config.enabled and bot_token and chat_id:
        TelegramNotifier(client=HttpTelegramClient(bot_token), chat_id=chat_id).send(text)


@ops_app.command("healthcheck")
def ops_healthcheck(
    db_path: Path = typer.Option(Path("db/tradingbot.sqlite3"), "--db", help="Путь к файлу SQLite"),
    max_age_sec: float = typer.Option(
        180.0,
        "--max-age-sec",
        help="Максимальный допустимый возраст последнего heartbeat (сек). По умолчанию "
        "6x poll_interval_sec из config/execution.yaml (30с) — с запасом на временные "
        "задержки сети, не на зависший процесс.",
    ),
) -> None:
    """Проверяет, что live-цикл (paper или live) жив: свежий heartbeat в БД.

    Код возврата 0 — жив, 1 — heartbeat отсутствует или устарел. Предназначено для
    Docker HEALTHCHECK и systemd/мониторинга на VPS, не выводит ничего кроме итога.
    """
    heartbeat = read_heartbeat(db_path)
    if heartbeat is None:
        typer.echo("heartbeat отсутствует — live-цикл ещё не запускался или БД пуста")
        raise typer.Exit(code=1)

    if is_stale(heartbeat, max_age_sec=max_age_sec):
        typer.echo(
            f"heartbeat устарел: последний в {heartbeat.ts.isoformat()} "
            f"(режим={heartbeat.mode}, итерация={heartbeat.iteration})"
        )
        raise typer.Exit(code=1)

    typer.echo(f"OK: heartbeat {heartbeat.ts.isoformat()} (режим={heartbeat.mode})")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
