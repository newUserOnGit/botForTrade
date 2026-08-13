from __future__ import annotations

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
from tradingbot.strategy.ema_cross import EmaCrossStrategy, load_ema_cross_params

app = typer.Typer(
    add_completion=False,
    help="Автоматизированный торговый бот: данные, бэктест, валидация, live.",
)
data_app = typer.Typer(add_completion=False, help="Загрузка и проверка исторических данных.")
app.add_typer(data_app, name="data")
backtest_app = typer.Typer(add_completion=False, help="Бэктест стратегии.")
app.add_typer(backtest_app, name="backtest")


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
) -> None:
    """Прогоняет бэктест референсной EMA-crossover стратегии и пишет HTML-отчёт.

    Перед запуском обязательно проверяет стратегию на look-ahead bias — расхождение
    останавливает бэктест, чтобы не публиковать метрики по стратегии, которая
    подсматривает в будущее.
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
    result = run_backtest(df, strategy, config=backtest_config)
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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
