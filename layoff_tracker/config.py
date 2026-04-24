from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EventStudyConfig:
    estimation_window_days: int = 120
    pre_event_buffer_days: int = 5
    post_event_days: int = 20
    min_estimation_points: int = 60
    benchmark_ticker: str = "SPY"


@dataclass(frozen=True)
class PipelineConfig:
    events_path: Path
    output_dir: Path = Path("outputs")
    enrich_market_caps: bool = True
    study: EventStudyConfig = field(default_factory=EventStudyConfig)
