from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from layoff_tracker.pipeline import run_pipeline

DEFAULT_EVENTS_PATH = Path("data/sample/layoff_events.csv")
DEFAULT_OUTPUT_DIR = Path("outputs")


@st.cache_data(ttl=1800, show_spinner=False)
def load_dashboard_data(
    events_path: str,
    output_dir: str,
    benchmark: str,
    estimation_window: int,
    pre_buffer: int,
    post_window: int,
    min_estimation_points: int,
    enrich_market_caps: bool,
) -> dict[str, object]:
    return run_pipeline(
        events_path=events_path,
        output_dir=output_dir,
        benchmark=benchmark,
        estimation_window_days=estimation_window,
        pre_event_buffer_days=pre_buffer,
        post_event_days=post_window,
        min_estimation_points=min_estimation_points,
        enrich_market_caps=enrich_market_caps,
    )


def as_percent(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{x * 100:.2f}%"


def format_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.insert(0, "rank", range(1, len(out) + 1))

    pct_cols = ["avg_car_1d", "avg_car_5d", "avg_car_20d", "median_car_20d", "win_rate_20d"]
    for col in pct_cols:
        out[col] = (out[col] * 100).round(2)

    out["reward_per_1000_layoffs"] = out["reward_per_1000_layoffs"].round(3)
    out["paradox_score"] = out["paradox_score"].round(3)
    out["avg_layoffs"] = out["avg_layoffs"].round(0)
    out["layoffs_total"] = out["layoffs_total"].round(0)
    return out


def main() -> None:
    st.set_page_config(
        page_title="Layoff To Stock Paradox Tracker",
        page_icon="📉",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --sand: #fff8e8;
            --mint: #d4f4ea;
            --ink: #1f2933;
            --accent: #b45309;
            --accent2: #0f766e;
            --card: rgba(255, 255, 255, 0.82);
        }

        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Space Grotesk', sans-serif;
            color: var(--ink);
            background: radial-gradient(circle at 15% 10%, var(--mint) 0%, transparent 35%),
                        radial-gradient(circle at 88% 20%, #ffe4b4 0%, transparent 35%),
                        var(--sand);
        }

        .stMetric {
            background: var(--card);
            border: 1px solid rgba(15, 118, 110, 0.18);
            border-radius: 14px;
            padding: 8px;
            box-shadow: 0 10px 22px rgba(15, 118, 110, 0.08);
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 1.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Layoff To Stock Paradox Tracker")
    st.caption(
        "Event-study leaderboard tracking who cuts jobs and gets rewarded by the market."
    )

    with st.sidebar:
        st.subheader("Run Settings")
        events_path = st.text_input("Events CSV", value=str(DEFAULT_EVENTS_PATH))
        output_dir = st.text_input("Output directory", value=str(DEFAULT_OUTPUT_DIR))
        benchmark = st.text_input("Benchmark ticker", value="SPY")

        estimation_window = int(
            st.number_input("Estimation window (days)", min_value=60, max_value=252, value=120)
        )
        pre_buffer = int(st.number_input("Pre-event buffer (days)", min_value=1, max_value=20, value=5))
        post_window = int(st.number_input("Post-event window (days)", min_value=5, max_value=40, value=20))
        min_points = int(st.number_input("Minimum estimation points", min_value=40, max_value=200, value=60))
        enrich_caps = st.checkbox("Live-enrich missing market caps", value=True)

        if st.button("Refresh With Latest Prices", type="primary"):
            st.cache_data.clear()

    with st.spinner("Running event study and updating leaderboard..."):
        bundle = load_dashboard_data(
            events_path=events_path,
            output_dir=output_dir,
            benchmark=benchmark,
            estimation_window=estimation_window,
            pre_buffer=pre_buffer,
            post_window=post_window,
            min_estimation_points=min_points,
            enrich_market_caps=enrich_caps,
        )

    events = bundle["event_results"]
    leaderboard = bundle["company_leaderboard"]
    sector_summary = bundle["sector_summary"]
    size_summary = bundle["size_summary"]
    skipped = bundle["skipped_events"]

    if events.empty:
        st.error("No event-study rows were computed. Check event dates or ticker availability.")
        st.stop()

    st.write(f"Last refresh (UTC): {bundle['run_timestamp_utc']}")

    filter_col1, filter_col2, filter_col3 = st.columns([1.4, 1.4, 2.2])
    sectors = sorted(events["sector"].dropna().unique().tolist())
    sizes = sorted(events["size_bucket"].dropna().unique().tolist())

    with filter_col1:
        selected_sectors = st.multiselect("Sector", options=sectors, default=sectors)
    with filter_col2:
        selected_sizes = st.multiselect("Company size", options=sizes, default=sizes)
    with filter_col3:
        min_layoff = int(events["layoffs"].min())
        max_layoff = int(events["layoffs"].max())
        selected_layoffs = st.slider(
            "Layoff count range",
            min_value=min_layoff,
            max_value=max_layoff,
            value=(min_layoff, max_layoff),
        )

    filtered_events = events[
        events["sector"].isin(selected_sectors)
        & events["size_bucket"].isin(selected_sizes)
        & events["layoffs"].between(selected_layoffs[0], selected_layoffs[1])
    ].copy()

    filtered_lb = leaderboard[
        leaderboard["sector"].isin(selected_sectors)
        & leaderboard["size_bucket"].isin(selected_sizes)
        & leaderboard["avg_layoffs"].between(selected_layoffs[0], selected_layoffs[1])
    ].copy()

    if filtered_events.empty or filtered_lb.empty:
        st.warning("Filters currently return no rows. Widen your filter selection.")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tracked Events", f"{len(filtered_events):,}")
    m2.metric("Mean CAR 20D", as_percent(filtered_events["car_20d"].mean()))
    m3.metric("Positive CAR 20D", as_percent((filtered_events["car_20d"] > 0).mean()))
    m4.metric("Total Layoffs", f"{int(filtered_events['layoffs'].sum()):,}")

    tab1, tab2, tab3 = st.tabs(["Leaderboard", "Sector and Size", "Event Tape"])

    with tab1:
        top_n = filtered_lb.head(15).sort_values("paradox_score", ascending=True)
        fig_top = px.bar(
            top_n,
            x="paradox_score",
            y="company",
            orientation="h",
            color="avg_car_20d",
            color_continuous_scale=["#b91c1c", "#f59e0b", "#0f766e"],
            hover_data=["ticker", "n_events", "layoffs_total", "avg_car_20d"],
            title="Top Paradox Score Companies",
        )
        fig_top.update_layout(height=520)
        st.plotly_chart(fig_top, use_container_width=True)

        scatter = px.scatter(
            filtered_lb,
            x="layoffs_total",
            y="avg_car_20d",
            size="n_events",
            color="sector",
            hover_name="company",
            hover_data=["ticker", "paradox_score", "win_rate_20d"],
            title="Layoff Scale vs Average CAR 20D",
        )
        st.plotly_chart(scatter, use_container_width=True)

        display_lb = format_leaderboard(filtered_lb)
        st.dataframe(display_lb, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Filtered Leaderboard CSV",
            data=display_lb.to_csv(index=False).encode("utf-8"),
            file_name="filtered_company_leaderboard.csv",
            mime="text/csv",
        )

    with tab2:
        sector_chart = px.bar(
            sector_summary[sector_summary["sector"].isin(selected_sectors)].sort_values(
                "paradox_score", ascending=False
            ),
            x="sector",
            y="avg_car_20d",
            color="paradox_score",
            color_continuous_scale=["#f3f4f6", "#b45309", "#0f766e"],
            title="Sector Average CAR 20D",
        )
        st.plotly_chart(sector_chart, use_container_width=True)

        size_chart = px.bar(
            size_summary[size_summary["size_bucket"].isin(selected_sizes)].sort_values(
                "paradox_score", ascending=False
            ),
            x="size_bucket",
            y="avg_car_20d",
            color="paradox_score",
            color_continuous_scale=["#f3f4f6", "#b45309", "#0f766e"],
            title="Company Size Average CAR 20D",
        )
        st.plotly_chart(size_chart, use_container_width=True)

        heat_source = filtered_events.pivot_table(
            index="sector", columns="size_bucket", values="car_20d", aggfunc="mean"
        )
        if not heat_source.empty:
            heatmap = px.imshow(
                heat_source,
                text_auto=".2%",
                aspect="auto",
                color_continuous_scale=["#7f1d1d", "#fef3c7", "#0f766e"],
                title="Sector x Size Heatmap (Mean CAR 20D)",
            )
            st.plotly_chart(heatmap, use_container_width=True)

    with tab3:
        tape = filtered_events.sort_values("announcement_date", ascending=False).copy()
        for col in ["event_day_ar", "car_1d", "car_3d", "car_5d", "car_20d"]:
            tape[col] = (tape[col] * 100).round(2)

        st.dataframe(
            tape[
                [
                    "announcement_date",
                    "trading_date",
                    "company",
                    "ticker",
                    "sector",
                    "size_bucket",
                    "layoffs",
                    "event_day_ar",
                    "car_1d",
                    "car_3d",
                    "car_5d",
                    "car_20d",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        if not skipped.empty:
            st.subheader("Skipped Events")
            st.dataframe(skipped, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
