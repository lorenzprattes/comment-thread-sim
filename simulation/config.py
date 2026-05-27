"""Runtime configuration for a single simulation run."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class SimulationConfig:
    # what we're simulating
    subreddit: str
    submissions_parquet: str
    comments_parquet: str

    # window the LLM sees as "the world" at tick 0
    seed_start: datetime
    seed_end: datetime

    # window used to build agent profiles (history + activity rates)
    profile_start: datetime
    profile_end: datetime

    # run-time loop
    simulation_days: int = 7
    ticks_per_day: int = 288  # one tick per 5 minutes
    feed_size: int = 25
    seed: int = 42

    # how much per-user history is shown to the LLM
    max_trace_posts: int = 10
    max_trace_comments: int = 20

    # how many agents to instantiate (top-N by activity in the profile window)
    max_agents: int = 50

    # retries on parse failure for each LLM turn
    max_retries: int = 3

    # how many same-tick agent decisions to dispatch in parallel against the LLM
    max_concurrent: int = 16

    # output
    output_dir: str = "runs"

    def __post_init__(self) -> None:
        if self.simulation_days < 1:
            raise ValueError("simulation_days must be >= 1")
        if self.ticks_per_day < 1:
            raise ValueError("ticks_per_day must be >= 1")
        if self.feed_size < 1:
            raise ValueError("feed_size must be >= 1")
        if self.max_agents < 1:
            raise ValueError("max_agents must be >= 1")
        if self.max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")
        if self.seed_start >= self.seed_end:
            raise ValueError("seed_start must be before seed_end")
        if self.profile_start >= self.profile_end:
            raise ValueError("profile_start must be before profile_end")

    @property
    def total_ticks(self) -> int:
        return self.simulation_days * self.ticks_per_day
