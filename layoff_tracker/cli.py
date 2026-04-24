from __future__ import annotations

import argparse

from layoff_tracker.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="layoff-tracker",
        description="Layoff To Stock Paradox Tracker quant pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Run event-study calculations and refresh output CSVs"
    )
    run_parser.add_argument("--events", required=True, help="Path to layoff event CSV")
    run_parser.add_argument("--output", default="outputs", help="Output directory")
    run_parser.add_argument("--benchmark", default="SPY", help="Benchmark ticker")
    run_parser.add_argument(
        "--estimation-window",
        type=int,
        default=120,
        help="Estimation window size in trading days",
    )
    run_parser.add_argument(
        "--pre-buffer",
        type=int,
        default=5,
        help="Gap days before event for model estimation",
    )
    run_parser.add_argument(
        "--post-window",
        type=int,
        default=20,
        help="Post-event horizon for CAR/BHAR metrics",
    )
    run_parser.add_argument(
        "--min-estimation-points",
        type=int,
        default=60,
        help="Minimum observations required to fit alpha/beta",
    )
    run_parser.add_argument(
        "--skip-market-cap-enrichment",
        action="store_true",
        help="Disable live market cap fetch for missing values",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        bundle = run_pipeline(
            events_path=args.events,
            output_dir=args.output,
            benchmark=args.benchmark,
            estimation_window_days=args.estimation_window,
            pre_event_buffer_days=args.pre_buffer,
            post_event_days=args.post_window,
            min_estimation_points=args.min_estimation_points,
            enrich_market_caps=not args.skip_market_cap_enrichment,
        )

        event_count = len(bundle["event_results"])
        skipped_count = len(bundle["skipped_events"])
        company_count = len(bundle["company_leaderboard"])
        output_dir = bundle["output_dir"]

        print("Layoff To Stock Paradox Tracker run complete")
        print(f"- Event studies computed: {event_count}")
        print(f"- Events skipped: {skipped_count}")
        print(f"- Companies ranked: {company_count}")
        print(f"- Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
