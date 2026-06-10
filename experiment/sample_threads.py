"""Build sample for experiment, we require a certain amount of comments, and threads are split into low/mid/high and sampled evenly.we select the amount of threads per bracket with --per-bracket. we then write the files to not have to resample for multiple models

    uv run python -m experiment.sample_threads
    uv run python -m experiment.sample_threads --per-bracket 30
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from experiment.data import PROJECT_ROOT, load_scored_comments, load_scored_submissions

BRACKETS = ("low", "mid", "high")


def build_thread_table(sub: str, seed_n: int, outcome_window: int) -> pl.DataFrame:
    """One row per eligible thread with its seed toxicity and length."""
    comments = load_scored_comments(sub)
    scored_subs = load_scored_submissions(sub).select(pl.col("id").alias("submission_id"))

    sizes = comments.group_by("submission_id").agg(pl.len().alias("thread_len"))
    eligible = sizes.filter(pl.col("thread_len") >= seed_n + outcome_window)

    seed_tox = (
        comments.filter(pl.col("position") <= seed_n)
        .group_by("submission_id")
        .agg(pl.col("toxicity").mean().alias("seed_toxicity"))
    )
    return (
        eligible.join(seed_tox, on="submission_id", how="inner")
        .join(scored_subs, on="submission_id", how="inner")  # require scored submission
    )


def assign_brackets(table: pl.DataFrame) -> pl.DataFrame:
    lo, hi = np.percentile(table["seed_toxicity"].to_numpy(), [100 / 3, 200 / 3])
    return table.with_columns(
        pl.when(pl.col("seed_toxicity") <= lo).then(pl.lit("low"))
        .when(pl.col("seed_toxicity") <= hi).then(pl.lit("mid"))
        .otherwise(pl.lit("high"))
        .alias("seed_bracket")
    )


def sample_threads(table: pl.DataFrame, per_bracket: int, rng_seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(rng_seed)
    parts = []
    for b in BRACKETS:
        cell = table.filter(pl.col("seed_bracket") == b)
        take = min(per_bracket, len(cell))
        if len(cell) < per_bracket:
            print(f"  [warn] bracket {b} has only {len(cell)} threads, wanted {per_bracket}")
        idx = rng.choice(len(cell), size=take, replace=False)
        parts.append(cell[idx.tolist()])
    return pl.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subreddit", default="whowouldwin")
    ap.add_argument("--seed-n", type=int, default=3, help="number of seed comments")
    ap.add_argument("--outcome-window", type=int, default=5, help="post-seed comments measured (M)")
    ap.add_argument("--per-bracket", type=int, default=30, help="threads sampled per toxicity tercile")
    ap.add_argument("--rng-seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    table = assign_brackets(build_thread_table(args.subreddit, args.seed_n, args.outcome_window))
    print(f"{args.subreddit}: {len(table)} eligible threads "
          f"(>= {args.seed_n + args.outcome_window} comments)")

    sample = sample_threads(table, args.per_bracket, args.rng_seed).with_columns(
        pl.lit(args.subreddit).alias("subreddit"),
        pl.lit(args.seed_n).alias("seed_n"),
        pl.lit(args.outcome_window).alias("outcome_window"),
    )

    out_path = args.out or (PROJECT_ROOT / "experiment" / f"sample_{args.subreddit}.parquet")
    sample.write_parquet(out_path)
    print(sample.group_by("seed_bracket").len().sort("seed_bracket"))
    print(f"Sampled {len(sample)} threads -> {out_path}")


if __name__ == "__main__":
    main()
