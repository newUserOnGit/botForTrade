from __future__ import annotations

import os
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
from tradingbot.execution.broker import Broker
from tradingbot.execution.bybit_broker import BybitBroker
from tradingbot.execution.config import load_execution_config
from tradingbot.execution.live_trader import DecisionResult, run_live_loop
from tradingbot.execution.paper_broker import PaperBroker
from tradingbot.execution.reconciliation import ReconciliationResult
from tradingbot.risk.config import load_risk_config
from tradingbot.risk.manager import RiskManager
from tradingbot.risk.risk_backtest import run_risk_managed_backtest
from tradingbot.strategy.ema_cross import EmaCrossStrategy, load_ema_cross_params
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
) -> None:
    """Прогоняет бэктест референсной EMA-crossover стратегии и пишет HTML-отчёт.

    По умолчанию сайзинг позиции и стоп-лосс считает RiskManager (config/risk.yaml) —
    это тот же путь, которым будет торговать live-исполнение в Фазе 6. Перед запуском
    обязательно проверяет стратегию на look-ahead bias — расхождение останавливает
    бэктест, чтобы не публиковать метрики по стратегии, которая подсматривает в будущее.
    """
    cfg = load_exchange_config(config_path)
    params = load_ema_cross_params(strategy_path)
    strategy = EmaCrossStrategy(params)

    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"
    df = read_ohlcv_parquet(storage_path)
    if df.empty:
        typer.echo("Нет данных — сначала выполните `tradingbot data pull`.")
        raise typer.Exit(code=1)

    warmup_bars = params.trend_filter_period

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

    report_path = Path("reports") / f"backtest_{cfg.symbol}_{cfg.timeframe}.html"
    write_backtest_report_html(
        result, metrics, df, report_path, symbol=cfg.symbol, timeframe=cfg.timeframe
    )

    typer.echo(
        f"Сделок: {metrics.num_trades}, доходность: {metrics.total_return_pct:.2f}%, "
        f"Sharpe: {metrics.sharpe:.2f}, max DD: {metrics.max_drawdown_pct:.2f}%"
    )
    typer.echo(f"Отчёт: {report_path}")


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
) -> None:
    """Живой цикл: paper (dry-run, по умолчанию) или реальная торговля (--live).

    Три независимых предохранителя перед реальными ордерами: явный флаг --live,
    dry_run: false в config/execution.yaml, и подтверждение в консоли (нужно набрать
    символ инструмента). Отсутствие любого из них — торговли не будет.
    """
    load_dotenv()
    cfg = load_exchange_config(config_path)
    risk_config = load_risk_config(risk_config_path)
    execution_config = load_execution_config(execution_config_path)
    params = load_ema_cross_params(strategy_path)
    strategy = EmaCrossStrategy(params)

    init_db(db_path)
    broker: Broker

    if live:
        if execution_config.dry_run:
            typer.echo(
                "Передан --live, но в config/execution.yaml dry_run: true. "
                "Live-торговля не включена — это осознанный второй предохранитель, "
                "измените execution.yaml, если действительно собираетесь торговать реально."
            )
            raise typer.Exit(code=1)

        typer.echo(f"ВНИМАНИЕ: сейчас будут исполняться РЕАЛЬНЫЕ ордера на Bybit для {cfg.symbol}.")
        confirmation = typer.prompt(f"Наберите '{cfg.symbol}' для подтверждения")
        if confirmation != cfg.symbol:
            typer.echo("Подтверждение не совпало. Остановлено.")
            raise typer.Exit(code=1)

        api_key = os.environ.get("BYBIT_API_KEY")
        api_secret = os.environ.get("BYBIT_API_SECRET")
        if not api_key or not api_secret:
            typer.echo(
                "BYBIT_API_KEY / BYBIT_API_SECRET не заданы в окружении (.env). Остановлено."
            )
            raise typer.Exit(code=1)

        broker = BybitBroker(
            api_key=api_key,
            api_secret=api_secret,
            testnet=cfg.testnet,
            category=cfg.category,
            execution_config=execution_config,
        )
        mode = "LIVE"
    else:
        broker = PaperBroker(
            db_path=db_path,
            symbol=cfg.symbol,
            strategy_name=params.model_dump_json(),
            initial_capital=initial_capital,
            taker_fee=cfg.commission.taker,
            slippage_pct=cfg.slippage_pct,
        )
        mode = "dry-run (paper)"

    initial_equity = broker.get_equity()
    risk_manager = RiskManager(risk_config, initial_equity)
    storage_path = Path("data/raw") / f"{cfg.symbol}_{cfg.timeframe}.parquet"

    typer.echo(
        f"Режим: {mode}. {cfg.symbol} {cfg.timeframe}, эквити={initial_equity:.2f}, "
        f"опрос каждые {execution_config.poll_interval_sec}с."
    )

    def _log_reconciliation(result: ReconciliationResult) -> None:
        if result.matches:
            typer.echo(f"Сверка позиции: OK ({result.exchange_position.side})")
        else:
            typer.echo(f"РАСХОЖДЕНИЕ ПРИ СВЕРКЕ: {result.detail}. Торговля не начата.")

    def _log_decision(result: DecisionResult) -> None:
        suffix = f" ({result.reason})" if result.reason else ""
        typer.echo(f"{result.bar_time} сигнал={result.signal} действие={result.action}{suffix}")

    run_live_loop(
        symbol=cfg.symbol,
        timeframe=cfg.timeframe,
        category=cfg.category,
        backfill_start=cfg.backfill_start,
        storage_path=storage_path,
        db_path=db_path,
        strategy=strategy,
        risk_manager=risk_manager,
        broker=broker,
        poll_interval_sec=execution_config.poll_interval_sec,
        on_reconciliation=_log_reconciliation,
        on_decision=_log_decision,
        max_iterations=max_iterations,
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
