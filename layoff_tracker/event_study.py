from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from layoff_tracker.config import EventStudyConfig
from layoff_tracker.market_data import fetch_price_history


WINDOWS = (1, 3, 5, 10, 20)


def _fit_market_model(benchmark_returns: pd.Series, stock_returns: pd.Series) -> tuple[float, float]:
    x = benchmark_returns.astype(float)
    y = stock_returns.astype(float)

    x_var = x.var(ddof=0)
    if pd.isna(x_var) or x_var == 0:
        return 0.0, 1.0

    cov_xy = ((x - x.mean()) * (y - y.mean())).mean()
    beta = cov_xy / x_var
    alpha = y.mean() - beta * x.mean()
    return float(alpha), float(beta)


def _window_metric(series: pd.Series, points: int, agg: str = "sum") -> float:
    if len(series) < points:
        return np.nan

    s = series.iloc[:points]
    if agg == "sum":
        return float(s.sum())
    if agg == "product":
        return float((1 + s).prod() - 1)
    raise ValueError(f"Unsupported aggregation: {agg}")


def _calculate_metrics(
    abnormal_returns: pd.Series,
    stock_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "event_day_ar": float(abnormal_returns.iloc[0]) if not abnormal_returns.empty else np.nan,
    }

    for win in WINDOWS:
        metrics[f"car_{win}d"] = _window_metric(abnormal_returns, win, agg="sum")
        stock_bh = _window_metric(stock_returns, win, agg="product")
        benchmark_bh = _window_metric(benchmark_returns, win, agg="product")
        if pd.isna(stock_bh) or pd.isna(benchmark_bh):
            metrics[f"bhar_{win}d"] = np.nan
        else:
            metrics[f"bhar_{win}d"] = float(stock_bh - benchmark_bh)

    return metrics


def _prepare_download_window(events: pd.DataFrame, cfg: EventStudyConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    min_event = pd.Timestamp(events["announcement_date"].min()).normalize()
    max_event = pd.Timestamp(events["announcement_date"].max()).normalize()

    start = min_event - BDay(cfg.estimation_window_days + cfg.pre_event_buffer_days + 30)
    end = max_event + BDay(cfg.post_event_days + 10)
    return pd.Timestamp(start), pd.Timestamp(end)


def run_event_study(
    events: pd.DataFrame,
    cfg: EventStudyConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if events.empty:
        return pd.DataFrame(), pd.DataFrame()

    benchmark = cfg.benchmark_ticker.upper()
    download_tickers: Iterable[str] = list(events["ticker"].unique()) + [benchmark]
    start_date, end_date = _prepare_download_window(events, cfg)

    prices = fetch_price_history(download_tickers, start_date, end_date)
    if prices.empty or benchmark not in prices.columns:
        raise RuntimeError("No benchmark price series available. Check ticker and network access.")

    returns = prices.pct_change().dropna(how="all")
    benchmark_returns = returns[benchmark]

    rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, object]] = []

    for event in events.itertuples(index=False):
        ticker = str(event.ticker).upper()
        if ticker not in returns.columns:
            skipped_rows.append(
                {
                    "event_id": event.event_id,
                    "ticker": ticker,
                    "reason": "ticker_price_series_unavailable",
                }
            )
            continue

        merged = (
            pd.concat(
                [returns[ticker], benchmark_returns],
                axis=1,
                keys=["stock_return", "benchmark_return"],
            )
            .dropna()
            .sort_index()
        )

        if merged.empty:
            skipped_rows.append(
                {
                    "event_id": event.event_id,
                    "ticker": ticker,
                    "reason": "insufficient_joint_returns",
                }
            )
            continue

        event_date = pd.Timestamp(event.announcement_date).normalize()
        event_idx = int(merged.index.searchsorted(event_date, side="left"))
        if event_idx >= len(merged):
            skipped_rows.append(
                {
                    "event_id": event.event_id,
                    "ticker": ticker,
                    "reason": "event_after_available_data",
                }
            )
            continue

        event_trading_date = merged.index[event_idx]
        estimation_end_idx = event_idx - cfg.pre_event_buffer_days - 1
        estimation_start_idx = estimation_end_idx - cfg.estimation_window_days + 1
        event_end_idx = event_idx + cfg.post_event_days

        if estimation_start_idx < 0:
            skipped_rows.append(
                {
                    "event_id": event.event_id,
                    "ticker": ticker,
                    "reason": "not_enough_history_for_estimation",
                }
            )
            continue

        if event_end_idx >= len(merged):
            skipped_rows.append(
                {
                    "event_id": event.event_id,
                    "ticker": ticker,
                    "reason": "not_enough_post_event_history",
                }
            )
            continue

        estimation_window = merged.iloc[estimation_start_idx : estimation_end_idx + 1]
        if len(estimation_window) < cfg.min_estimation_points:
            skipped_rows.append(
                {
                    "event_id": event.event_id,
                    "ticker": ticker,
                    "reason": "too_few_estimation_points",
                }
            )
            continue

        alpha, beta = _fit_market_model(
            estimation_window["benchmark_return"],
            estimation_window["stock_return"],
        )

        event_window = merged.iloc[event_idx : event_end_idx + 1]
        expected = alpha + beta * event_window["benchmark_return"]
        abnormal = event_window["stock_return"] - expected

        metrics = _calculate_metrics(
            abnormal_returns=abnormal,
            stock_returns=event_window["stock_return"],
            benchmark_returns=event_window["benchmark_return"],
        )

        rows.append(
            {
                "event_id": event.event_id,
                "company": event.company,
                "ticker": ticker,
                "sector": event.sector,
                "size_bucket": event.size_bucket,
                "announcement_date": event_date,
                "trading_date": event_trading_date,
                "announcement_to_trading_gap_days": int(
                    (event_trading_date.normalize() - event_date).days
                ),
                "layoffs": float(event.layoffs),
                "market_cap_billion": float(event.market_cap_billion)
                if not pd.isna(event.market_cap_billion)
                else np.nan,
                "alpha": alpha,
                "beta": beta,
                "estimation_points": int(len(estimation_window)),
                "event_window_points": int(len(event_window)),
                **metrics,
            }
        )

    event_results = pd.DataFrame(rows)
    skipped = pd.DataFrame(skipped_rows)
    return event_results, skipped
