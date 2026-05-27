"""mostly etrypoint, builds agents, instantiates llm, runs sim and writes into ouput dir
also wires up config and cmd args
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .config import SimulationConfig
from .engine import SimulationEngine, write_run_metadata
from .llm import DEFAULT_OPENROUTER_MODEL, EchoClient, LLMClient, OpenAIClient
from .profiles import ProfileWindow, build_agent_profiles


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# pick up OPENROUTER_API_KEY etc. from .env at the project root
load_dotenv(PROJECT_ROOT / ".env")


def _parse_dt(s: str) -> datetime:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).replace(tzinfo=None)
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _default_parquet_paths(subreddit: str) -> tuple[Path, Path]:
    base = PROJECT_ROOT / "data" / "parquet" / subreddit
    return base / "submissions.parquet", base / "comments.parquet"


def _build_llm(args: argparse.Namespace) -> LLMClient:
    if args.llm == "echo":
        return EchoClient()
    if args.llm == "openai":
        return OpenAIClient(
            model=args.model,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    raise ValueError(f"unknown llm backend: {args.llm}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a single simulation.")
    parser.add_argument("--subreddit", required=True, help="e.g. whowouldwin")
    parser.add_argument("--submissions", type=Path, help="override path to submissions.parquet")
    parser.add_argument("--comments", type=Path, help="override path to comments.parquet")

    parser.add_argument("--seed-start", type=_parse_dt, required=True, help="ISO date for world-state window start")
    parser.add_argument("--seed-end", type=_parse_dt, required=True, help="ISO date for world-state window end (exclusive)")
    parser.add_argument("--profile-start", type=_parse_dt, help="ISO date for profile window start (defaults to --seed-start)")
    parser.add_argument("--profile-end", type=_parse_dt, help="ISO date for profile window end (defaults to --seed-end)")

    parser.add_argument("--days", type=int, default=7, help="simulation length in days")
    parser.add_argument("--ticks-per-day", type=int, default=288)
    parser.add_argument("--feed-size", type=int, default=25)
    parser.add_argument("--max-agents", type=int, default=50, help="top-N most-active users to simulate")
    parser.add_argument("--max-retries", type=int, default=3, help="LLM retries per turn on parse failure")
    parser.add_argument("--max-concurrent", type=int, default=16, help="same-tick agents dispatched in parallel")
    parser.add_argument("--max-trace-posts", type=int, default=10)
    parser.add_argument("--max-trace-comments", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--llm", choices=["echo", "openai"], default="openai")
    parser.add_argument("--model", default=DEFAULT_OPENROUTER_MODEL)
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint base url")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)

    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--run-id", default=None, help="defaults to a timestamp")

    args = parser.parse_args()

    submissions_path = args.submissions or _default_parquet_paths(args.subreddit)[0]
    comments_path = args.comments or _default_parquet_paths(args.subreddit)[1]
    for p in (submissions_path, comments_path):
        if not p.is_file():
            print(f"parquet file not found: {p}", file=sys.stderr)
            return 2

    profile_start = args.profile_start or args.seed_start
    profile_end = args.profile_end or args.seed_end

    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%S")
    output_dir = args.output_root / args.subreddit / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building agent profiles ({profile_start.date()} → {profile_end.date()})...")
    agents_data = build_agent_profiles(
        submissions_path=str(submissions_path),
        comments_path=str(comments_path),
        window=ProfileWindow(start=profile_start, end=profile_end),
        max_agents=args.max_agents,
        max_trace_posts=args.max_trace_posts,
        max_trace_comments=args.max_trace_comments,
    )
    print(f"  {len(agents_data['users'])} agents")

    agents_path = output_dir / "core_agents.json"
    with agents_path.open("w", encoding="utf-8") as f:
        json.dump(agents_data, f, ensure_ascii=False, indent=2)

    config = SimulationConfig(
        subreddit=args.subreddit,
        submissions_parquet=str(submissions_path),
        comments_parquet=str(comments_path),
        seed_start=args.seed_start,
        seed_end=args.seed_end,
        profile_start=profile_start,
        profile_end=profile_end,
        simulation_days=args.days,
        ticks_per_day=args.ticks_per_day,
        feed_size=args.feed_size,
        seed=args.seed,
        max_trace_posts=args.max_trace_posts,
        max_trace_comments=args.max_trace_comments,
        max_agents=args.max_agents,
        max_retries=args.max_retries,
        max_concurrent=args.max_concurrent,
        output_dir=str(output_dir),
    )

    llm = _build_llm(args)
    engine = SimulationEngine(config, agents_data, llm, str(output_dir))

    print(f"Running {config.simulation_days} days × {config.ticks_per_day} ticks/day "
          f"({config.total_ticks} ticks) on {len(engine.agents)} agents...")
    t0 = time.monotonic()
    stats = engine.run(progress_callback=_make_progress(config.total_ticks, t0))
    elapsed = time.monotonic() - t0

    write_run_metadata(str(output_dir), config, stats | {"elapsed_seconds": round(elapsed, 1)})
    print(f"\nDone. ok={stats['actions_ok']} fail={stats['actions_fail']} "
          f"elapsed={elapsed:.1f}s")
    print(f"Output: {output_dir}")
    return 0


_BAR_WIDTH = 24


def _make_progress(total_ticks: int, t0: float):
    """Returns a callback that prints a small progress bar with ETA."""
    last_print = [0.0]

    def cb(*, tick: int, ok: int, fail: int) -> None:
        now = time.monotonic()
        # Throttle to ~5 updates/sec so we don't spam the terminal.
        if now - last_print[0] < 0.2 and tick != total_ticks:
            return
        last_print[0] = now

        frac = tick / total_ticks if total_ticks else 1.0
        filled = int(_BAR_WIDTH * frac)
        bar = "█" * filled + "░" * (_BAR_WIDTH - filled)
        elapsed = now - t0
        eta = (elapsed / frac - elapsed) if frac > 0 else 0.0
        print(
            f"\r  [{bar}] {tick}/{total_ticks} "
            f"| ok={ok} fail={fail} "
            f"| {elapsed:5.1f}s elapsed | ETA {eta:5.1f}s",
            end="",
            flush=True,
        )

    return cb

if __name__ == "__main__":
    sys.exit(main())
