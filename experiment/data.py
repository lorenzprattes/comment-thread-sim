"""combine the files to have a single row of all necessary stuff"""

from __future__ import annotations

from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "parquet"
SCORES_DIR = DATA_DIR / "scores"


def load_scored_comments(sub: str) -> pl.DataFrame:
    """Raw comments + toxicity, sorted chronologically, with a 1-based position per thread."""
    comments = pl.read_parquet(DATA_DIR / sub / "comments.parquet")
    scores = pl.read_parquet(SCORES_DIR / sub / "comments.parquet")
    return (
        comments.join(scores.select("id", "toxicity"), on="id", how="inner")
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
