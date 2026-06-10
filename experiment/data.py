"""combine the files to have a single row of all necessary stuff"""

from __future__ import annotations

from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "parquet"
SCORES_DIR = DATA_DIR / "scores"

_NON_USER_AUTHORS = ("[deleted]", "[removed]", "AutoModerator")
_BOT_SUFFIX = "_bot"
_PLACEHOLDER_BODIES = ("[deleted]", "[removed]", "")


def load_scored_comments(sub: str, clean: bool = True) -> pl.DataFrame:
    """Raw comments + toxicity, sorted chronologically, with a 1-based position per thread.

    clean=True drops bot/deleted authors and placeholder bodies BEFORE numbering, so
    seeds, brackets, author sequences and outcomes are all human comments with real
    text. clean=False keeps the raw numbering (needed to evaluate pre-v2 runs).
    """
    comments = pl.read_parquet(DATA_DIR / sub / "comments.parquet")
    scores = pl.read_parquet(SCORES_DIR / sub / "comments.parquet")
    out = comments.join(scores.select("id", "toxicity"), on="id", how="inner")
    if clean:
        out = out.filter(
            pl.col("author").is_not_null(),
            ~pl.col("author").is_in(_NON_USER_AUTHORS),
            ~pl.col("author").str.ends_with(_BOT_SUFFIX),
            ~pl.col("body").cast(pl.Utf8).fill_null("").str.strip_chars().str.to_lowercase()
            .is_in(_PLACEHOLDER_BODIES),
        )
    return (
        out.sort("created_utc")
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
