"""combine the files to have a single row of all necessary stuff"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from simulation.profiles import BOT_SUFFIX, NON_USER_AUTHORS, PLACEHOLDER_BODIES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "parquet"
SCORES_DIR = DATA_DIR / "scores"


def load_scored_comments(sub: str) -> pl.DataFrame:
    """Raw comments + toxicity, sorted chronologically, with a 1-based position per thread.

    Bot/deleted authors and placeholder bodies are dropped BEFORE numbering, so
    seeds, brackets, author sequences and outcomes are all human comments with real text.
    """
    comments = pl.read_parquet(DATA_DIR / sub / "comments.parquet")
    scores = pl.read_parquet(SCORES_DIR / sub / "comments.parquet")
    return (
        comments.join(scores.select("id", "toxicity"), on="id", how="inner")
        .filter(
            pl.col("author").is_not_null(),
            ~pl.col("author").is_in(NON_USER_AUTHORS),
            ~pl.col("author").str.ends_with(BOT_SUFFIX),
            ~pl.col("body").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_lowercase()
            .is_in(PLACEHOLDER_BODIES),
        )
        .sort("created_utc")
        .with_columns(pl.col("id").cum_count().over("submission_id").alias("position"))
    )


def load_scored_submissions(sub: str) -> pl.DataFrame:
    """Submissions + toxicity (scored on title + selftext)."""
    raw = pl.read_parquet(DATA_DIR / sub / "submissions.parquet")
    scores = pl.read_parquet(SCORES_DIR / sub / "submissions.parquet")
    return raw.join(
        scores.select(pl.col("id"), pl.col("toxicity").alias("submission_toxicity")),
        on="id",
        how="inner",
    )
