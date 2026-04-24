from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import yfinance as yf


def _normalize_tickers(tickers: Iterable[str]) -> list[str]:
    symbols = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not symbols:
        raise ValueError("At least one ticker is required")
    return symbols


def _extract_close_prices(data: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()

    if isinstance(data.columns, pd.MultiIndex):
        level0 = data.columns.get_level_values(0)
        if "Close" in level0:
            close = data["Close"].copy()
        elif "Adj Close" in level0:
            close = data["Adj Close"].copy()
        else:
            raise ValueError("Could not find Close prices in downloaded market data")

        if isinstance(close, pd.Series):
            close = close.to_frame(name=symbols[0])
    else:
        if "Close" in data.columns:
            close = data[["Close"]].copy()
        elif "Adj Close" in data.columns:
            close = data[["Adj Close"]].copy()
        else:
            raise ValueError("Could not find Close prices in downloaded market data")
        close.columns = [symbols[0]]

    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.columns = [str(c).upper() for c in close.columns]
    close = close.sort_index().dropna(how="all")
    return close


def fetch_price_history(
    tickers: Iterable[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    symbols = _normalize_tickers(tickers)
    raw = yf.download(
        symbols,
        start=pd.Timestamp(start_date).date().isoformat(),
        end=(pd.Timestamp(end_date) + pd.Timedelta(days=1)).date().isoformat(),
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    return _extract_close_prices(raw, symbols)


def fetch_market_caps_billion(tickers: Iterable[str]) -> dict[str, float]:
    caps: dict[str, float] = {}
    for symbol in _normalize_tickers(tickers):
        market_cap = np.nan
        try:
            ticker_obj = yf.Ticker(symbol)
            fast_info = getattr(ticker_obj, "fast_info", None)
            if fast_info:
                market_cap = fast_info.get("market_cap") or fast_info.get("marketCap")
            if market_cap is None or pd.isna(market_cap):
                info = ticker_obj.info or {}
                market_cap = info.get("marketCap")
        except Exception:
            market_cap = np.nan

        if market_cap is None or pd.isna(market_cap) or float(market_cap) <= 0:
            caps[symbol] = np.nan
        else:
            caps[symbol] = float(market_cap) / 1_000_000_000

    return caps
