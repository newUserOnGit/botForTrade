from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from tradingbot.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from tradingbot.backtest.metrics import Metrics, compute_metrics
from tradingbot.strategy.ema_cross import EmaCrossParams, EmaCrossStrategy


@dataclass(frozen=True)
class WalkForwardWindow:
    window_index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    chosen_params: EmaCrossParams
    train_metrics: Metrics
    test_metrics: Metrics


@dataclass(frozen=True)
class WalkForwardResult:
    windows: list[WalkForwardWindow] = field(default_factory=list)
    combined_result: BacktestResult | None = None

    def summary_table(self) -> pd.DataFrame:
        rows = [
            {
                "window": w.window_index,
                "train_start": w.train_start,
                "train_end": w.train_end,
                "test_start": w.test_start,
                "test_end": w.test_end,
                "fast_period": w.chosen_params.fast_period,
                "slow_period": w.chosen_params.slow_period,
                "trend_filter_period": w.chosen_params.trend_filter_period,
                "train_sharpe": w.train_metrics.sharpe,
                "train_trades": w.train_metrics.num_trades,
                "test_sharpe": w.test_metrics.sharpe,
                "test_return_pct": w.test_metrics.total_return_pct,
                "test_max_dd_pct": w.test_metrics.max_drawdown_pct,
                "test_trades": w.test_metrics.num_trades,
            }
            for w in self.windows
        ]
        return pd.DataFrame(rows)


def run_walk_forward(
    df: pd.DataFrame,
    *,
    param_grid: list[EmaCrossParams],
    timeframe: str,
    backtest_config: BacktestConfig,
    train_months: int = 12,
    test_months: int = 3,
    indicator_buffer_bars: int = 0,
    min_trades_for_selection: int = 5,
) -> WalkForwardResult:
    """Скользящее окно train(train_months) -> test(test_months) -> сдвиг на test_months.

    На train-окне перебирает param_grid и выбирает параметры с лучшим in-sample Sharpe,
    затем тестирует их строго out-of-sample на следующем test-окне (train и test никогда
    не пересекаются). Test-окна идут сериями без пропусков и зазоров, поэтому их можно
    сшить в одну непрерывную OOS equity curve — она компаундится (каждое окно стартует с
    капитала, на котором закончилось предыдущее), как если бы этот процесс правда крутился
    вlive. Именно к ней и должны применяться пороги PASS/FAIL, а не к бэктесту на всей
    истории — там нет разделения in-sample/out-of-sample и результат неизбежно оптимистичен.

    indicator_buffer_bars бар добавляется ДО начала train/test-окна только для прогрева
    индикаторов (EMA), но не участвует в исполнении сделок (см. warmup_bars в BacktestConfig) —
    иначе в начале каждого окна EMA считалась бы "с нуля", без реальной истории до него.
    """
    open_time = df["open_time"].reset_index(drop=True)
    n = len(df)
    if n == 0:
        return WalkForwardResult()

    data_end = open_time.iloc[-1]

    windows: list[WalkForwardWindow] = []
    combined_trades = []
    equity_segments: list[pd.Series] = []
    running_capital = backtest_config.initial_capital

    train_start_ts = open_time.iloc[0]
    window_index = 0
    while True:
        train_end_ts = train_start_ts + pd.DateOffset(months=train_months)
        test_end_ts = train_end_ts + pd.DateOffset(months=test_months)
        if test_end_ts > data_end:
            break

        train_start_idx = int(open_time.searchsorted(train_start_ts, side="left"))
        train_end_idx = int(open_time.searchsorted(train_end_ts, side="left"))
        test_end_idx = int(open_time.searchsorted(test_end_ts, side="left"))

        train_ctx_start_idx = max(0, train_start_idx - indicator_buffer_bars)
        train_slice = df.iloc[train_ctx_start_idx:train_end_idx].reset_index(drop=True)
        train_warmup = train_start_idx - train_ctx_start_idx

        test_ctx_start_idx = max(0, train_end_idx - indicator_buffer_bars)
        test_slice = df.iloc[test_ctx_start_idx:test_end_idx].reset_index(drop=True)
        test_warmup = train_end_idx - test_ctx_start_idx

        if len(train_slice) < train_warmup + 2 or len(test_slice) < test_warmup + 2:
            train_start_ts += pd.DateOffset(months=test_months)
            window_index += 1
            continue

        best_params, best_train_metrics = _select_best_params(
            train_slice,
            param_grid,
            timeframe=timeframe,
            backtest_config=backtest_config,
            warmup_bars=train_warmup,
            min_trades=min_trades_for_selection,
        )

        test_cfg = replace(
            backtest_config, initial_capital=running_capital, warmup_bars=test_warmup
        )
        test_strategy = EmaCrossStrategy(best_params)
        test_result = run_backtest(test_slice, test_strategy, config=test_cfg)
        test_metrics = compute_metrics(test_result, timeframe=timeframe)

        combined_trades.extend(test_result.trades)
        equity_segments.append(test_result.equity_curve)
        running_capital = test_result.final_equity

        windows.append(
            WalkForwardWindow(
                window_index=window_index,
                train_start=open_time.iloc[train_start_idx],
                train_end=open_time.iloc[train_end_idx],
                test_start=open_time.iloc[train_end_idx],
                test_end=open_time.iloc[min(test_end_idx, n - 1)],
                chosen_params=best_params,
                train_metrics=best_train_metrics,
                test_metrics=test_metrics,
            )
        )

        train_start_ts += pd.DateOffset(months=test_months)
        window_index += 1

    if not equity_segments:
        return WalkForwardResult(windows=windows)

    combined_equity = pd.concat(equity_segments)
    combined_equity.name = "equity"
    combined_result = BacktestResult(
        equity_curve=combined_equity, trades=combined_trades, final_equity=running_capital
    )
    return WalkForwardResult(windows=windows, combined_result=combined_result)


def _select_best_params(
    train_df: pd.DataFrame,
    param_grid: list[EmaCrossParams],
    *,
    timeframe: str,
    backtest_config: BacktestConfig,
    warmup_bars: int,
    min_trades: int,
) -> tuple[EmaCrossParams, Metrics]:
    cfg = replace(backtest_config, warmup_bars=warmup_bars)
    evaluated: list[tuple[EmaCrossParams, Metrics]] = []
    for params in param_grid:
        strategy = EmaCrossStrategy(params)
        result = run_backtest(train_df, strategy, config=cfg)
        metrics = compute_metrics(result, timeframe=timeframe)
        evaluated.append((params, metrics))

    qualified = [(p, m) for p, m in evaluated if m.num_trades >= min_trades]
    pool = qualified or evaluated
    return max(pool, key=lambda pm: pm[1].sharpe)
