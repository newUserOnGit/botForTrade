from __future__ import annotations

from pathlib import Path

import typer
from dotenv import load_dotenv

from tradingbot.config import load_exchange_config
from tradingbot.data.interval import bybit_interval
from tradingbot.data.loader import BybitKlineClient, fetch_incremental
from tradingbot.data.report import write_quality_report_html
from tradingbot.data.storage import init_db
from tradingbot.data.validator import validate_ohlcv

app = typer.Typer(
    add_completion=False,
    help="Автоматизированный торговый бот: данные, бэктест, валидация, live.",
)
data_app = typer.Typer(add_completion=False, help="Загрузка и проверка исторических данных.")
app.add_typer(data_app, name="data")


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
    db_path: Path = typer.Option(
        Path("db/tradingbot.sqlite3"), "--db", help="Путь к файлу SQLite"
    ),
) -> None:
    """Создаёт/актуализирует схему SQLite (trades, positions, equity_snapshots)."""
    init_db(db_path)
    typer.echo(f"БД готова: {db_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
