from __future__ import annotations

import pandas as pd


def market_cap_to_size_bucket(market_cap_billion: float | int | None) -> str:
    if market_cap_billion is None or pd.isna(market_cap_billion):
        return "Unknown"

    cap = float(market_cap_billion)
    if cap < 0.3:
        return "Nano"
    if cap < 2:
        return "Micro"
    if cap < 10:
        return "Small"
    if cap < 50:
        return "Mid"
    if cap < 200:
        return "Large"
    return "Mega"


def add_size_bucket_column(
    df: pd.DataFrame,
    market_cap_column: str = "market_cap_billion",
    output_column: str = "size_bucket",
) -> pd.DataFrame:
    out = df.copy()
    out[output_column] = out[market_cap_column].apply(market_cap_to_size_bucket)
    return out
