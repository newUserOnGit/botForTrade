from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from tradingbot.data.interval import timeframe_delta


@dataclass
class Gap:
    after: pd.Timestamp
    before: pd.Timestamp
    missing_candles: int


Severity = Literal["structural", "statistical"]


@dataclass
class Anomaly:
    open_time: pd.Timestamp
    reason: str
    severity: Severity


@dataclass
class DataQualityReport:
    symbol: str
    timeframe: str
    total_candles: int
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    gaps: list[Gap] = field(default_factory=list)
    duplicate_count: int = 0
    zero_volume_timestamps: list[pd.Timestamp] = field(default_factory=list)
    anomalies: list[Anomaly] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        # Статистические выбросы (крупные, но настоящие движения рынка вроде обвалов
        # 2021/2022) не должны валить пайплайн — это сигнал на ручной просмотр отчёта,
        # а не признак повреждённых данных. Валят только структурные нарушения OHLC,
        # гэпы и дубликаты.
        return (
            not self.gaps
            and self.duplicate_count == 0
            and not any(a.severity == "structural" for a in self.anomalies)
        )

    @property
    def missing_candles_total(self) -> int:
        return sum(g.missing_candles for g in self.gaps)


def validate_ohlcv(
    df: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    anomaly_return_std: float = 8.0,
) -> DataQualityReport:
    """Проверяет OHLCV-датафрейм на пропуски, дубликаты, нулевые объёмы и аномальные свечи.

    Дубликаты считаются на исходных данных (до дедупа), остальные проверки — на
    отсортированных уникальных свечах, чтобы не путать дубликат с гэпом.
    """
    if df.empty:
        return DataQualityReport(
            symbol=symbol, timeframe=timeframe, total_candles=0, start=None, end=None
        )

    delta = timeframe_delta(timeframe)
    duplicate_count = int(df["open_time"].duplicated().sum())

    deduped = df.drop_duplicates(subset="open_time").sort_values("open_time").reset_index(drop=True)

    gaps: list[Gap] = []
    diffs = deduped["open_time"].diff()
    for idx in range(1, len(deduped)):
        gap = diffs.iloc[idx]
        if gap > delta:
            missing = int(gap / delta) - 1
            gaps.append(
                Gap(
                    after=deduped["open_time"].iloc[idx - 1],
                    before=deduped["open_time"].iloc[idx],
                    missing_candles=missing,
                )
            )

    zero_volume_timestamps = deduped.loc[deduped["volume"] == 0, "open_time"].tolist()

    anomalies: list[Anomaly] = []
    structural_bad = deduped[
        (deduped["high"] < deduped["low"])
        | (deduped["open"] > deduped["high"])
        | (deduped["open"] < deduped["low"])
        | (deduped["close"] > deduped["high"])
        | (deduped["close"] < deduped["low"])
        | (deduped[["open", "high", "low", "close"]] <= 0).any(axis=1)
    ]
    structural_reason = (
        "структурное нарушение OHLC (high<low, open/close вне диапазона либо цена <= 0)"
    )
    for _, row in structural_bad.iterrows():
        anomalies.append(
            Anomaly(open_time=row["open_time"], reason=structural_reason, severity="structural")
        )

    returns = deduped["close"].pct_change()
    std = returns.std()
    if std and std > 0:
        z_scores = (returns - returns.mean()) / std
        structural_times = {a.open_time for a in anomalies}
        outlier_mask = z_scores.abs() > anomaly_return_std
        for ts in deduped.loc[outlier_mask, "open_time"]:
            if ts not in structural_times:
                reason = f"скачок доходности свечи > {anomaly_return_std} std"
                anomalies.append(Anomaly(open_time=ts, reason=reason, severity="statistical"))

    anomalies.sort(key=lambda a: a.open_time)

    return DataQualityReport(
        symbol=symbol,
        timeframe=timeframe,
        total_candles=len(deduped),
        start=deduped["open_time"].iloc[0],
        end=deduped["open_time"].iloc[-1],
        gaps=gaps,
        duplicate_count=duplicate_count,
        zero_volume_timestamps=zero_volume_timestamps,
        anomalies=anomalies,
    )
