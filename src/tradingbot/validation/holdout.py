from __future__ import annotations

import pandas as pd


def split_holdout(df: pd.DataFrame, holdout_months: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Отрезает последние holdout_months от df.

    Возвращает (df без holdout, сам holdout). Если holdout_months <= 0 или данных
    меньше, чем нужно для непустого holdout, возвращает исходный df и пустой holdout —
    вызывающий код не обязан помнить про этот граничный случай.
    """
    if holdout_months <= 0 or df.empty:
        return df, df.iloc[0:0]

    holdout_start = df["open_time"].iloc[-1] - pd.DateOffset(months=holdout_months)
    mask = df["open_time"] >= holdout_start
    holdout_df = df[mask]
    rest_df = df[~mask].reset_index(drop=True)
    return rest_df, holdout_df
