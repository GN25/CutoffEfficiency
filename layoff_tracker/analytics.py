from __future__ import annotations

import numpy as np
import pandas as pd


def _zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    std = s.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


def _common_aggregates(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    grouped = df.groupby(by, dropna=False).agg(
        n_events=("event_id", "count"),
        layoffs_total=("layoffs", "sum"),
        avg_layoffs=("layoffs", "mean"),
        avg_car_1d=("car_1d", "mean"),
        avg_car_5d=("car_5d", "mean"),
        avg_car_20d=("car_20d", "mean"),
        median_car_20d=("car_20d", "median"),
        win_rate_20d=("car_20d", lambda s: (s > 0).mean()),
    )
    return grouped.reset_index()


def build_analytics_tables(
    event_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if event_results.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    sector_summary = _common_aggregates(event_results, ["sector"])
    sector_summary["paradox_score"] = (
        0.7 * _zscore(sector_summary["avg_car_20d"])
        + 0.3 * _zscore(np.log1p(sector_summary["layoffs_total"]))
    )
    sector_summary = sector_summary.sort_values(
        ["paradox_score", "avg_car_20d"], ascending=False
    ).reset_index(drop=True)

    size_summary = _common_aggregates(event_results, ["size_bucket"])
    size_summary["paradox_score"] = (
        0.75 * _zscore(size_summary["avg_car_20d"])
        + 0.25 * _zscore(np.log1p(size_summary["layoffs_total"]))
    )
    size_summary = size_summary.sort_values(
        ["paradox_score", "avg_car_20d"], ascending=False
    ).reset_index(drop=True)

    company_leaderboard = _common_aggregates(
        event_results,
        ["company", "ticker", "sector", "size_bucket"],
    )
    company_leaderboard["reward_per_1000_layoffs"] = (
        company_leaderboard["avg_car_20d"] / (company_leaderboard["avg_layoffs"] / 1000)
    )
    company_leaderboard["reward_per_1000_layoffs"] = company_leaderboard[
        "reward_per_1000_layoffs"
    ].replace([np.inf, -np.inf], np.nan)

    company_leaderboard["paradox_score"] = (
        0.65 * _zscore(company_leaderboard["avg_car_20d"])
        + 0.25 * _zscore(company_leaderboard["win_rate_20d"])
        + 0.10 * _zscore(np.log1p(company_leaderboard["layoffs_total"]))
    )
    company_leaderboard = company_leaderboard.sort_values(
        ["paradox_score", "avg_car_20d"], ascending=False
    ).reset_index(drop=True)

    return sector_summary, size_summary, company_leaderboard
