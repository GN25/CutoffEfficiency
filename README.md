# Layoff To Stock Paradox Tracker

A quant event-study project that measures whether equity markets reward layoff announcements.

## What It Does

- Tracks layoff announcement events by company, sector, and company size.
- Runs an event-study around each announcement date.
- Computes abnormal returns versus a benchmark (default: `SPY`) using a market model.
- Publishes a leaderboard of companies whose layoffs are followed by the strongest positive post-event returns.
- Provides a Streamlit dashboard for a live, refreshable view.

## Core Outputs

After running the pipeline, CSV files are generated in `outputs/`:

- `events_enriched.csv`: Input events enriched with normalized fields and size buckets.
- `event_results.csv`: Event-level return metrics.
- `sector_summary.csv`: Aggregated metrics by sector.
- `size_summary.csv`: Aggregated metrics by company size bucket.
- `company_leaderboard.csv`: Ranked company leaderboard with paradox scoring.

## Methodology (Short)

For each layoff event:

1. Map the announcement date to the next available trading day.
2. Estimate alpha/beta using an estimation window before the event.
3. Compute abnormal returns in the post-event window:
   - Expected return: `alpha + beta * benchmark_return`
   - Abnormal return: `stock_return - expected_return`
4. Aggregate cumulative abnormal returns (CAR) over 1D/3D/5D/10D/20D windows.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run the quant pipeline:

```bash
layoff-tracker run \
  --events data/sample/layoff_events.csv \
  --output outputs \
  --benchmark SPY
```

Launch the live dashboard:

```bash
streamlit run app.py
```

Generate publication-ready plots from the latest run:

```bash
python scripts/generate_publication_plots.py \
  --output-dir outputs \
  --figures-dir outputs/figures
```

## Data Contract

The event CSV must contain these columns:

- `company` (string)
- `ticker` (string)
- `sector` (string)
- `announcement_date` (YYYY-MM-DD)
- `layoffs` (numeric)

Optional columns:

- `event_id`
- `market_cap_billion`
- `source_url`
- `notes`

## Notes

- This project is for research and educational use.
- Layoff event timestamps are simplified to announcement dates (not intraday release times).
- Always validate with your own dataset and assumptions before making investment decisions.
# CutoffEfficiency
