from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from layoff_tracker.analytics import build_analytics_tables
from layoff_tracker.config import EventStudyConfig
from layoff_tracker.data_io import load_layoff_events, save_dataframe
from layoff_tracker.event_study import run_event_study
from layoff_tracker.market_data import fetch_market_caps_billion
from layoff_tracker.models import add_size_bucket_column


OUTPUT_FILES = {
    "events_enriched": "events_enriched.csv",
    "event_results": "event_results.csv",
    "skipped_events": "skipped_events.csv",
    "sector_summary": "sector_summary.csv",
    "size_summary": "size_summary.csv",
    "company_leaderboard": "company_leaderboard.csv",
}


def _enrich_missing_market_caps(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    missing_mask = out["market_cap_billion"].isna() | (out["market_cap_billion"] <= 0)
    if not missing_mask.any():
        return out

    missing_tickers = out.loc[missing_mask, "ticker"].unique().tolist()
    cap_map = fetch_market_caps_billion(missing_tickers)
    out.loc[missing_mask, "market_cap_billion"] = out.loc[missing_mask, "ticker"].map(cap_map)
    return out


def run_pipeline(
    events_path: str | Path,
    output_dir: str | Path = "outputs",
    benchmark: str = "SPY",
    estimation_window_days: int = 120,
    pre_event_buffer_days: int = 5,
    post_event_days: int = 20,
    min_estimation_points: int = 60,
    enrich_market_caps: bool = True,
) -> dict[str, object]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    events = load_layoff_events(events_path)
    if enrich_market_caps:
        events = _enrich_missing_market_caps(events)
    events = add_size_bucket_column(events)

    cfg = EventStudyConfig(
        estimation_window_days=estimation_window_days,
        pre_event_buffer_days=pre_event_buffer_days,
        post_event_days=post_event_days,
        min_estimation_points=min_estimation_points,
        benchmark_ticker=benchmark,
    )
    event_results, skipped_events = run_event_study(events, cfg)

    if event_results.empty:
        skipped_note = ""
        if not skipped_events.empty:
            skipped_note = f" Skipped reasons: {skipped_events['reason'].value_counts().to_dict()}"
        raise RuntimeError("No event studies were computed." + skipped_note)

    sector_summary, size_summary, company_leaderboard = build_analytics_tables(event_results)

    save_dataframe(events, output_path / OUTPUT_FILES["events_enriched"])
    save_dataframe(event_results, output_path / OUTPUT_FILES["event_results"])
    save_dataframe(skipped_events, output_path / OUTPUT_FILES["skipped_events"])
    save_dataframe(sector_summary, output_path / OUTPUT_FILES["sector_summary"])
    save_dataframe(size_summary, output_path / OUTPUT_FILES["size_summary"])
    save_dataframe(company_leaderboard, output_path / OUTPUT_FILES["company_leaderboard"])

    return {
        "events_enriched": events,
        "event_results": event_results,
        "skipped_events": skipped_events,
        "sector_summary": sector_summary,
        "size_summary": size_summary,
        "company_leaderboard": company_leaderboard,
        "output_dir": output_path,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
