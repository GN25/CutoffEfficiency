from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy import stats


BG = "#fbf7ef"
PANEL = "#fffdf8"
TEXT = "#102a43"
MUTED = "#486581"
GRID = "#d9c8a3"
POS = "#0a9396"
MID = "#ee9b00"
NEG = "#ae2012"
NAVY = "#005f73"


def setup_theme() -> None:
    sns.set_theme(style="ticks")
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "savefig.facecolor": BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "font.family": "sans-serif",
            "font.sans-serif": ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"],
            "axes.titleweight": "bold",
            "axes.linewidth": 1.0,
            "axes.titlepad": 12,
        }
    )


def load_data(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    event_results = pd.read_csv(
        output_dir / "event_results.csv",
        parse_dates=["announcement_date", "trading_date"],
    )
    company = pd.read_csv(output_dir / "company_leaderboard.csv")
    sector = pd.read_csv(output_dir / "sector_summary.csv")
    size = pd.read_csv(output_dir / "size_summary.csv")
    return event_results, company, sector, size


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def pct_tick(x: float, _pos: int) -> str:
    return f"{x * 100:.0f}%"


def pvalue_stars(pvalue: float) -> str:
    if pd.isna(pvalue):
        return "n/a"
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.10:
        return "*"
    return "ns"


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def style_axis_card(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.grid(True, axis="y", color=GRID, alpha=0.12, linewidth=0.8)
    ax.grid(True, axis="x", color=GRID, alpha=0.25, linewidth=0.8, linestyle="--")
    for spine in ax.spines.values():
        spine.set_color("#ccb68e")
        spine.set_alpha(0.5)


def add_footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.99, 0.01, text, ha="right", va="bottom", fontsize=9, color=MUTED)


def title_block(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.97, title, fontsize=22, fontweight="bold", color=TEXT, va="top")
    fig.text(0.02, 0.935, subtitle, fontsize=11.5, color=MUTED, va="top")


def add_confidence_band(ax: plt.Axes) -> None:
    ymin, ymax = ax.get_ylim()
    ax.axhspan(0, ymax, color=POS, alpha=0.05, zorder=0)
    ax.axhspan(ymin, 0, color=NEG, alpha=0.04, zorder=0)


def plot_company_scoreboard(company_leaderboard: pd.DataFrame, out_dir: Path) -> Path:
    top = company_leaderboard.nlargest(12, "paradox_score").sort_values(
        "paradox_score", ascending=True
    ).reset_index(drop=True)
    top["rank"] = range(len(top), 0, -1)

    fig, ax = plt.subplots(figsize=(9, 10.8))
    fig.patch.set_facecolor(BG)
    style_axis_card(ax)

    cmap = LinearSegmentedColormap.from_list("reward_map", [NEG, MID, POS, NAVY])
    norm = plt.Normalize(top["avg_car_20d"].min(), top["avg_car_20d"].max())
    colors = [cmap(norm(v)) for v in top["avg_car_20d"]]

    bars = ax.barh(top["company"], top["paradox_score"], color=colors, edgecolor="#264653", alpha=0.92)

    x_left = -0.22
    x_right = float(top["paradox_score"].max()) + 1.05
    ax.set_xlim(x_left, x_right)

    for bar, row in zip(bars, top.itertuples(index=False)):
        ax.text(
            x_left + 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"#{int(row.rank)}",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=MUTED,
        )

        ax.text(
            bar.get_width() + 0.035,
            bar.get_y() + bar.get_height() / 2,
            f"CAR20D {pct(row.avg_car_20d)} | layoffs {int(row.layoffs_total):,}",
            va="center",
            ha="left",
            fontsize=9.5,
            color=TEXT,
        )

    title_block(
        fig,
        "Who Cuts Jobs and Gets Rewarded Most?",
        "Top companies by paradox score. Bar color encodes average CAR20D.",
    )
    ax.set_xlabel("Paradox score (higher means stronger reward)")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.35)
    ax.grid(axis="y", alpha=0.05)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{x:.1f}"))

    add_footer(
        fig,
        "Source: Layoff To Stock Paradox Tracker | Window: CAR20D vs SPY",
    )
    fig.subplots_adjust(top=0.86, left=0.22, right=0.95)

    out_path = out_dir / "study_01_company_scoreboard.png"
    save_figure(fig, out_path)
    return out_path


def plot_sector_significance(event_results: pd.DataFrame, out_dir: Path) -> Path:
    records: list[dict[str, float | str]] = []
    for sector, grp in event_results.groupby("sector"):
        values = grp["car_20d"].dropna().astype(float)
        n = len(values)
        mean = values.mean() if n else np.nan
        sem = values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        pvalue = np.nan
        if n > 1:
            _, pvalue = stats.ttest_1samp(values, popmean=0.0)

        records.append(
            {
                "sector": sector,
                "n": n,
                "mean_car_20d": mean,
                "ci95": 1.96 * sem if not pd.isna(sem) else np.nan,
                "pvalue": pvalue,
                "stars": pvalue_stars(pvalue),
            }
        )

    stat_df = pd.DataFrame(records).sort_values("mean_car_20d", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    fig.patch.set_facecolor(BG)
    style_axis_card(ax)

    y_pos = np.arange(len(stat_df))
    colors = [POS if v >= 0 else NEG for v in stat_df["mean_car_20d"]]

    for y, mean, color in zip(y_pos, stat_df["mean_car_20d"], colors):
        ax.hlines(y=y, xmin=0, xmax=mean, color=color, linewidth=8, alpha=0.25, zorder=1)

    ax.errorbar(
        x=stat_df["mean_car_20d"],
        y=y_pos,
        xerr=stat_df["ci95"],
        fmt="o",
        markersize=10,
        markerfacecolor=NAVY,
        markeredgecolor="#16324f",
        ecolor="#16324f",
        elinewidth=1.4,
        capsize=5,
        zorder=3,
    )

    ax.axvline(0, color="#2f3d4c", linewidth=1.2, alpha=0.9)

    for idx, row in enumerate(stat_df.itertuples(index=False)):
        val = float(row.mean_car_20d)
        label_x = val + 0.02 if val >= 0 else val - 0.02
        ha = "left" if val >= 0 else "right"
        ax.text(
            label_x,
            idx,
            f"{pct(val)}  {row.stars}  (n={int(row.n)})",
            ha=ha,
            va="center",
            fontsize=9.5,
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#fff7e3", "edgecolor": "#dcc79e", "alpha": 0.92},
        )

    title_block(
        fig,
        "Sector Reward Is Uneven",
        "Dots show mean CAR20D with 95% CI. Stars: one-sample t-test vs 0.",
    )
    ax.set_yticks(y_pos, labels=stat_df["sector"])
    ax.set_xlabel("Mean CAR20D")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

    limit = max(abs(float(stat_df["mean_car_20d"].min())), abs(float(stat_df["mean_car_20d"].max()))) + 0.1
    ax.set_xlim(-limit, limit)
    add_footer(fig, "Stars: *** p<0.01, ** p<0.05, * p<0.10, ns not significant")
    fig.subplots_adjust(top=0.85, left=0.28, right=0.95)

    out_path = out_dir / "study_02_sector_significance.png"
    save_figure(fig, out_path)
    return out_path


def plot_layoff_vs_reward(event_results: pd.DataFrame, out_dir: Path) -> Path:
    df = event_results.copy()
    df = df[df["layoffs"].notna() & (df["layoffs"] > 0) & df["car_20d"].notna()].copy()

    market_caps = df["market_cap_billion"].copy()
    market_caps = market_caps.fillna(market_caps.median())
    marker_sizes = np.clip(np.sqrt(market_caps) * 70, 40, 450)

    sectors = sorted(df["sector"].dropna().unique())
    palette = sns.color_palette("Set2", n_colors=len(sectors))
    color_map = {sector: palette[i] for i, sector in enumerate(sectors)}

    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    fig.patch.set_facecolor(BG)
    style_axis_card(ax)

    for sector in sectors:
        part = df[df["sector"] == sector]
        ax.scatter(
            part["layoffs"],
            part["car_20d"],
            s=marker_sizes.loc[part.index],
            c=[color_map[sector]],
            label=sector,
            alpha=0.82,
            edgecolor="#2f3d4c",
            linewidth=0.9,
        )

    log_x = np.log10(df["layoffs"].values)
    y = df["car_20d"].values
    slope, intercept = np.polyfit(log_x, y, deg=1)
    x_line = np.linspace(df["layoffs"].min(), df["layoffs"].max(), 200)
    y_line = intercept + slope * np.log10(x_line)
    ax.plot(x_line, y_line, linestyle="--", linewidth=2.3, color="#0f172a", alpha=0.9)

    corr = float(np.corrcoef(log_x, y)[0, 1])
    ax.text(
        0.02,
        0.95,
        f"Correlation(log layoffs, CAR20D): {corr:.2f}",
        transform=ax.transAxes,
        fontsize=11,
        color=TEXT,
        va="top",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#fff3d5", "edgecolor": "#d9cfb7"},
    )

    callouts = pd.concat(
        [
            df.nlargest(3, "car_20d"),
            df.nsmallest(2, "car_20d"),
        ]
    ).drop_duplicates("event_id")

    for row in callouts.itertuples(index=False):
        ax.annotate(
            f"{row.ticker} {pct(row.car_20d)}",
            xy=(row.layoffs, row.car_20d),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9.2,
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": "#d9cfb7"},
            arrowprops={"arrowstyle": "-", "color": "#6b7280", "lw": 0.8},
        )

    ax.set_xscale("log")
    y_pad = 0.06
    ax.set_ylim(float(df["car_20d"].min()) - y_pad, float(df["car_20d"].max()) + y_pad)
    add_confidence_band(ax)
    ax.axhline(0, color="#2f3d4c", linewidth=1, alpha=0.7)
    title_block(
        fig,
        "Scale Does Not Guarantee Reward",
        "One dot per layoff event. Bubble size tracks market cap, dashed line is fitted trend.",
    )
    ax.set_xlabel("Layoffs (log scale)")
    ax.set_ylabel("CAR20D")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)
    fig.subplots_adjust(top=0.86, left=0.09, right=0.95)
    add_footer(fig, "Trendline fit on log10(layoffs) and CAR20D")

    out_path = out_dir / "study_03_layoff_scale_vs_reward.png"
    save_figure(fig, out_path)
    return out_path


def plot_sector_size_heatmap(event_results: pd.DataFrame, out_dir: Path) -> Path:
    mean_map = event_results.pivot_table(
        index="sector",
        columns="size_bucket",
        values="car_20d",
        aggfunc="mean",
    )
    count_map = event_results.pivot_table(
        index="sector",
        columns="size_bucket",
        values="car_20d",
        aggfunc="count",
    )

    size_order = ["Mega", "Large", "Mid", "Small", "Micro", "Nano", "Unknown"]
    cols = [c for c in size_order if c in mean_map.columns] + [
        c for c in mean_map.columns if c not in size_order
    ]
    mean_map = mean_map.reindex(columns=cols)
    count_map = count_map.reindex(columns=cols)

    mean_map = mean_map.loc[mean_map.mean(axis=1).sort_values(ascending=False).index]
    count_map = count_map.loc[mean_map.index]

    annot = mean_map.copy().astype(object)
    for r in mean_map.index:
        for c in mean_map.columns:
            val = mean_map.loc[r, c]
            n = count_map.loc[r, c]
            annot.loc[r, c] = "" if pd.isna(val) else f"{val * 100:.1f}%\n(n={int(n)})"

    fig, ax = plt.subplots(figsize=(10.2, 7.8))
    fig.patch.set_facecolor(BG)
    style_axis_card(ax)

    cmap = LinearSegmentedColormap.from_list("heat", [NEG, "#f9efe0", POS])

    sns.heatmap(
        mean_map,
        annot=annot,
        fmt="",
        linewidths=1.2,
        linecolor="#f4ead6",
        cmap=cmap,
        center=0,
        cbar_kws={"label": "Mean CAR20D"},
        ax=ax,
    )

    for text in ax.texts:
        label = text.get_text()
        if not label:
            continue
        value_str = label.split("%", 1)[0]
        try:
            val = float(value_str) / 100
        except ValueError:
            continue
        text.set_fontsize(9.2)
        text.set_fontweight("bold" if abs(val) >= 0.10 else "normal")
        text.set_color("white" if abs(val) >= 0.10 else TEXT)

    title_block(
        fig,
        "Where the Paradox Is Strongest",
        "Heatmap of mean CAR20D by sector and size. Labels include event counts.",
    )
    ax.set_xlabel("Company size bucket")
    ax.set_ylabel("Sector")
    add_footer(fig, "Darker teal indicates stronger positive post-layoff abnormal returns")
    fig.subplots_adjust(top=0.84, left=0.2, right=0.95)

    out_path = out_dir / "study_04_sector_size_heatmap.png"
    save_figure(fig, out_path)
    return out_path


def plot_distribution_and_momentum(event_results: pd.DataFrame, out_dir: Path) -> Path:
    df = event_results.sort_values("announcement_date").copy()
    car20 = df["car_20d"].dropna()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 10.6), gridspec_kw={"hspace": 0.33})
    fig.patch.set_facecolor(BG)
    style_axis_card(ax1)
    style_axis_card(ax2)

    sns.histplot(car20, bins=11, stat="density", color="#2563eb", alpha=0.6, ax=ax1)
    sns.kdeplot(car20, color=NAVY, linewidth=2.5, fill=True, alpha=0.15, ax=ax1)
    ax1.axvline(0, color="#2f3d4c", linestyle="--", linewidth=1.2)
    ax1.axvline(car20.mean(), color=POS, linestyle="-", linewidth=2.0, label=f"mean {pct(car20.mean())}")
    ax1.axvline(
        car20.median(), color=MID, linestyle="-", linewidth=2.0, label=f"median {pct(car20.median())}"
    )
    ax1.set_title("Distribution of CAR20D", fontsize=14)
    ax1.set_xlabel("CAR20D")
    ax1.set_ylabel("Density")
    ax1.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax1.legend(loc="upper left")

    df["event_order"] = np.arange(1, len(df) + 1)
    df["rolling5"] = df["car_20d"].rolling(5, min_periods=3).mean()

    ax2.fill_between(df["event_order"], 0, df["rolling5"], color=POS, alpha=0.12)
    ax2.plot(df["event_order"], df["rolling5"], color=POS, linewidth=2.8, label="rolling mean (5 events)")

    dot_colors = [POS if v >= 0 else NEG for v in df["car_20d"]]
    ax2.scatter(
        df["event_order"],
        df["car_20d"],
        color=dot_colors,
        alpha=0.75,
        s=64,
        edgecolor="#334e68",
        linewidth=0.5,
        label="event CAR20D",
    )

    ax2.axhline(0, color="#2f3d4c", linestyle="--", linewidth=1.2)
    ax2.set_title("Momentum of the Paradox Over Time", fontsize=14)
    ax2.set_xlabel("Event sequence")
    ax2.set_ylabel("CAR20D")
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax2.legend(loc="lower right")

    positive_share = (car20 > 0).mean()
    title_block(
        fig,
        "Is This Effect Persistent or Noise?",
        f"Sample summary: mean {pct(car20.mean())}, median {pct(car20.median())}, positive events {positive_share:.1%}",
    )
    add_footer(fig, "Top panel: distribution | Bottom panel: rolling trend across event sequence")
    fig.subplots_adjust(top=0.86, left=0.11, right=0.95)

    out_path = out_dir / "study_05_distribution_and_momentum.png"
    save_figure(fig, out_path)
    return out_path


def write_caption_pack(
    event_results: pd.DataFrame,
    company_leaderboard: pd.DataFrame,
    sector_summary: pd.DataFrame,
    out_dir: Path,
) -> Path:
    mean_car = event_results["car_20d"].mean()
    pos_share = (event_results["car_20d"] > 0).mean()
    top_company = company_leaderboard.iloc[0]
    top_sector = sector_summary.sort_values("avg_car_20d", ascending=False).iloc[0]

    caption = f"""# Study Caption Pack

## Option 1: Contrarian Hook
Markets keep rewarding layoffs more often than people expect.
In this sample, average CAR20D is {pct(mean_car)} and {pos_share:.1%} of events are positive.
Top paradox name: {top_company['company']} ({top_company['ticker']}) at {pct(top_company['avg_car_20d'])} average CAR20D.

## Option 2: Sector Angle
The strongest sector in this sample is {top_sector['sector']} with mean CAR20D of {pct(top_sector['avg_car_20d'])}.
This does not prove causality, but it does show where market reaction has been most favorable.

## Option 3: Methodology-First
New event-study project: Layoff To Stock Paradox Tracker.
- Benchmark-adjusted returns (market model)
- Post-event windows up to 20 trading days
- Leaderboard by company, sector, and company size

The paradox remains: the market often prices cuts as margin expansion before growth uncertainty.
"""

    out_path = out_dir / "study_caption_pack.md"
    out_path.write_text(caption)
    return out_path


def build_publication_plots(output_dir: Path, figures_dir: Path) -> list[Path]:
    event_results, company, sector, _size = load_data(output_dir)

    paths = [
        plot_company_scoreboard(company, figures_dir),
        plot_sector_significance(event_results, figures_dir),
        plot_layoff_vs_reward(event_results, figures_dir),
        plot_sector_size_heatmap(event_results, figures_dir),
        plot_distribution_and_momentum(event_results, figures_dir),
        write_caption_pack(event_results, company, sector, figures_dir),
    ]
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication-ready chart assets from tracker outputs"
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory with event_results.csv and summary files")
    parser.add_argument(
        "--figures-dir",
        default="outputs/figures",
        help="Directory where figure assets and caption pack will be written",
    )
    return parser.parse_args()


def main() -> None:
    setup_theme()
    args = parse_args()
    output_dir = Path(args.output_dir)
    figures_dir = Path(args.figures_dir)

    paths = build_publication_plots(output_dir, figures_dir)
    print("Generated figure assets:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
