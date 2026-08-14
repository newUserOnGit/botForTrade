from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from tradingbot.backtest.metrics import Metrics
from tradingbot.data.storage import init_db
from tradingbot.ops.baseline import write_baseline_metrics
from tradingbot.ops.daily_report import build_daily_report, format_daily_report_text


def _db(tmp_path: Path) -> Path:
    db_path = tmp_path / "test.sqlite3"
    init_db(db_path, schema_path=Path("db/schema.sql"))
    return db_path


def _insert_snapshot(db_path: Path, *, ts: datetime, equity: float, mode: str) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO equity_snapshots (ts, equity, mode) VALUES (?, ?, ?)",
            (ts.isoformat(), equity, mode),
        )
        conn.commit()
    finally:
        conn.close()


def _metrics(**overrides: float) -> Metrics:
    base: dict[str, float] = dict(
        total_return_pct=12.0,
        cagr_pct=36.5,
        sharpe=1.5,
        sortino=1.8,
        max_drawdown_pct=-15.0,
        max_drawdown_duration_bars=100,
        profit_factor=1.4,
        win_rate_pct=45.0,
        expectancy=2.0,
        num_trades=300,
        avg_bars_in_position=10.0,
    )
    base.update(overrides)
    return Metrics(**base)  # type: ignore[arg-type]


def test_build_daily_report_without_baseline(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    report = build_daily_report(
        db_path, symbol="BTCUSDT", mode="paper", baseline_path=tmp_path / "missing.json"
    )

    assert report.baseline is None
    assert report.equity_change.pnl is None
    assert report.deviation_pct_points is None


def test_build_daily_report_with_snapshots_and_baseline(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    today_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    _insert_snapshot(db_path, ts=today_start.replace(hour=1), equity=10_000.0, mode="paper")
    _insert_snapshot(db_path, ts=today_start.replace(hour=12), equity=10_100.0, mode="paper")

    baseline_path = tmp_path / "baseline.json"
    write_baseline_metrics(baseline_path, symbol="BTCUSDT", timeframe="1h", metrics=_metrics())

    report = build_daily_report(
        db_path, symbol="BTCUSDT", mode="paper", baseline_path=baseline_path
    )

    assert report.equity_change.pnl == 100.0
    assert report.actual_pct is not None
    assert report.baseline is not None
    assert report.deviation_pct_points is not None


def test_format_daily_report_text_handles_missing_data(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    report = build_daily_report(
        db_path, symbol="BTCUSDT", mode="paper", baseline_path=tmp_path / "missing.json"
    )

    text = format_daily_report_text(report)

    assert "Нет снимков эквити" in text
    assert "Бейзлайн бэктеста не найден" in text


def test_format_daily_report_text_with_full_data(tmp_path: Path) -> None:
    db_path = _db(tmp_path)
    today_start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    _insert_snapshot(db_path, ts=today_start.replace(hour=1), equity=10_000.0, mode="paper")
    _insert_snapshot(db_path, ts=today_start.replace(hour=12), equity=9_800.0, mode="paper")

    baseline_path = tmp_path / "baseline.json"
    write_baseline_metrics(baseline_path, symbol="BTCUSDT", timeframe="1h", metrics=_metrics())

    report = build_daily_report(
        db_path, symbol="BTCUSDT", mode="paper", baseline_path=baseline_path
    )
    text = format_daily_report_text(report)

    assert "BTCUSDT" in text
    assert "-200.00" in text
    assert "отклонение сегодня" in text
