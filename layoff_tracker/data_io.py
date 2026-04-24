from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_EVENT_COLUMNS = [
    "company",
    "ticker",
    "sector",
    "announcement_date",
    "layoffs",
]

EVENT_OUTPUT_COLUMNS = [
    "event_id",
    "company",
    "ticker",
    "sector",
    "announcement_date",
    "layoffs",
    "market_cap_billion",
    "source_url",
    "notes",
]


def load_layoff_events(events_path: str | Path) -> pd.DataFrame:
    path = Path(events_path)
    if not path.exists():
        raise FileNotFoundError(f"Events file not found: {path}")

    events = pd.read_csv(path)
    events = events.rename(columns={c: c.strip().lower() for c in events.columns})

    missing = [c for c in REQUIRED_EVENT_COLUMNS if c not in events.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    events["company"] = events["company"].astype(str).str.strip()
    events["ticker"] = (
        events["ticker"]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"[^A-Z.\-]", "", regex=True)
    )
    events["sector"] = events["sector"].astype(str).str.strip()

    events["announcement_date"] = pd.to_datetime(
        events["announcement_date"], errors="coerce"
    ).dt.tz_localize(None)
    invalid_dates = events["announcement_date"].isna().sum()
    if invalid_dates:
        raise ValueError(f"Found {invalid_dates} invalid announcement_date values")

    events["layoffs"] = pd.to_numeric(events["layoffs"], errors="coerce")
    events = events[events["layoffs"].notna()].copy()
    events["layoffs"] = events["layoffs"].clip(lower=0)

    if "market_cap_billion" not in events.columns:
        events["market_cap_billion"] = np.nan
    events["market_cap_billion"] = pd.to_numeric(
        events["market_cap_billion"], errors="coerce"
    )

    if "source_url" not in events.columns:
        events["source_url"] = ""
    if "notes" not in events.columns:
        events["notes"] = ""

    if "event_id" not in events.columns:
        events["event_id"] = [f"EVT-{i:04d}" for i in range(1, len(events) + 1)]
    else:
        events["event_id"] = events["event_id"].fillna("").astype(str).str.strip()
        missing_id_mask = events["event_id"] == ""
        generated_ids = [f"EVT-{i:04d}" for i in range(1, missing_id_mask.sum() + 1)]
        events.loc[missing_id_mask, "event_id"] = generated_ids

    events = events.sort_values("announcement_date").reset_index(drop=True)
    return events[EVENT_OUTPUT_COLUMNS]


def save_dataframe(df: pd.DataFrame, output_path: str | Path) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path
