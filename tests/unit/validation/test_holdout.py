from __future__ import annotations

import pandas as pd

from tradingbot.validation.holdout import split_holdout


def _hourly_df(n: int) -> pd.DataFrame:
    idx = pd.date_range(pd.Timestamp("2024-01-01T00:00:00Z"), periods=n, freq="h")
    return pd.DataFrame({"open_time": idx, "close": [100.0] * n})


def test_split_holdout_removes_last_months() -> None:
    df = _hourly_df(24 * 400)  # ~400 дней

    rest, holdout = split_holdout(df, holdout_months=3)

    assert not holdout.empty
    assert rest["open_time"].max() < holdout["open_time"].min()
    assert len(rest) + len(holdout) == len(df)


def test_split_holdout_zero_months_is_noop() -> None:
    df = _hourly_df(100)

    rest, holdout = split_holdout(df, holdout_months=0)

    assert len(rest) == len(df)
    assert holdout.empty


def test_split_holdout_on_empty_df() -> None:
    df = _hourly_df(0)

    rest, holdout = split_holdout(df, holdout_months=3)

    assert rest.empty
    assert holdout.empty
