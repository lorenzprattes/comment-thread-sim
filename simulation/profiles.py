"""Build per-user agent profiles from parquet for a certain time window.

For each user we take their recent posts and comments, the empirical post/comment split.
additionally a 24-bin hourly activity rate so the engine can decide when they "wake up"

we only keep the top n users to not stretch the simulation to far
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import polars as pl

from .core import HOURS_PER_DAY


TRACE_TEXT_CAP = 200
PARENT_CONTEXT_CAP = 100
DEFAULT_HOURLY_RATE = 1.0 / HOURS_PER_DAY

# used to remove inflated deleted/removed accs + known site-wide bot
_NON_USER_AUTHORS = ("[deleted]", "[removed]", "AutoModerator")
# anything matching this suffix is treated as a bot account and dropped
_BOT_SUFFIX = "_bot"


@dataclass
class ProfileWindow:
    start: datetime
    end: datetime

    @property
    def span_days(self) -> float:
        return max((self.end - self.start).total_seconds() / 86400.0, 1.0)


def build_agent_profiles(
    submissions_path: str,
    comments_path: str,
    window: ProfileWindow,
    max_agents: int,
    max_trace_posts: int = 10,
    max_trace_comments: int = 20,
) -> dict[str, Any]:
    submissions = _load_submissions(submissions_path, window)
    comments = _load_comments(comments_path, window)

    chosen = _top_n_users(submissions, comments, max_agents)

    users: dict[str, Any] = {}
    for user_id in chosen:
        users[user_id] = _build_one_profile(
            user_id, submissions, comments, window,
            max_trace_posts, max_trace_comments,
        )

    return {"core_users": chosen, "users": users}


def _load_submissions(path: str, window: ProfileWindow) -> pl.DataFrame:
    df = pl.read_parquet(path)
    renames = {}
    if "id" in df.columns:
        renames["id"] = "post_id"
    if "author" in df.columns:
        renames["author"] = "author_id"
    df = df.rename(renames)
    return (
        df.filter(
            (pl.col("created_utc") >= window.start) & (pl.col("created_utc") < window.end),
        )
        .filter(pl.col("author_id").is_not_null())
        .filter(~pl.col("author_id").is_in(_NON_USER_AUTHORS))
        .filter(~pl.col("author_id").str.ends_with(_BOT_SUFFIX))
        .sort("created_utc")
    )


def _load_comments(path: str, window: ProfileWindow) -> pl.DataFrame:
    df = pl.read_parquet(path)
    renames = {}
    if "id" in df.columns:
        renames["id"] = "comment_id"
    if "link_id" in df.columns:
        renames["link_id"] = "post_id"
    if "author" in df.columns:
        renames["author"] = "author_id"
    df = df.rename(renames)

    df = df.filter(
        (pl.col("created_utc") >= window.start) & (pl.col("created_utc") < window.end),
    )
    df = df.filter(pl.col("author_id").is_not_null())
    df = df.filter(~pl.col("author_id").is_in(_NON_USER_AUTHORS))
    df = df.filter(~pl.col("author_id").str.ends_with(_BOT_SUFFIX))
    df = df.with_columns(pl.col("body").cast(pl.Utf8).fill_null("").str.strip_chars())
    df = df.filter(
        ~pl.col("body").str.to_lowercase().is_in(["[deleted]", "[removed]", ""]),
    )
    return df.sort("created_utc")


def _top_n_users(
    submissions: pl.DataFrame,
    comments: pl.DataFrame,
    max_agents: int,
) -> list[str]:
    sub_counts = submissions.group_by("author_id").agg(pl.len().alias("n_posts"))
    cmt_counts = comments.group_by("author_id").agg(pl.len().alias("n_comments"))

    counts = (
        sub_counts.join(cmt_counts, on="author_id", how="full", coalesce=True)
        .with_columns(
            pl.col("n_posts").fill_null(0),
            pl.col("n_comments").fill_null(0),
        )
        .with_columns((pl.col("n_posts") + pl.col("n_comments")).alias("total"))
        .filter(pl.col("total") > 0)
        .sort("total", descending=True)
    )

    if counts.is_empty():
        return []
    return counts.head(max_agents).get_column("author_id").to_list()


def _build_one_profile(
    user_id: str,
    submissions: pl.DataFrame,
    comments: pl.DataFrame,
    window: ProfileWindow,
    max_trace_posts: int,
    max_trace_comments: int,
) -> dict[str, Any]:
    user_posts = submissions.filter(pl.col("author_id") == user_id)
    user_comments = comments.filter(pl.col("author_id") == user_id)

    timestamps = pl.concat([
        user_posts.get_column("created_utc"),
        user_comments.get_column("created_utc"),
    ])
    hourly_rates = _compute_hourly_rates(timestamps, window.span_days)

    recent_posts = []
    for row in user_posts.tail(max_trace_posts).iter_rows(named=True):
        title = str(row.get("title") or "")
        body = str(row.get("selftext") or "")
        recent_posts.append({
            "text": _truncate(f"{title} -- {body}", TRACE_TEXT_CAP),
            "parent_context": None,
            "is_post": True,
        })

    recent_comments = []
    for row in user_comments.tail(max_trace_comments).iter_rows(named=True):
        body = _truncate(str(row.get("body") or ""), TRACE_TEXT_CAP)
        parent_ctx = _lookup_parent_context(
            str(row.get("parent_id") or ""), submissions, comments,
        )
        recent_comments.append({
            "text": body,
            "parent_context": parent_ctx,
            "is_post": False,
        })

    return {
        "recent_posts": recent_posts,
        "recent_comments": recent_comments,
        "activation": {"hourly_rates": [round(r, 6) for r in hourly_rates]},
    }


def _compute_hourly_rates(timestamps: pl.Series, span_days: float) -> list[float]:
    """Daily event rate × per-hour fraction. Returns 24 floats (events/hour)."""
    ts = timestamps.drop_nulls()
    n = ts.len()
    if n == 0:
        return [DEFAULT_HOURLY_RATE] * HOURS_PER_DAY

    daily_rate = n / max(span_days, 1.0)

    hours = ts.dt.hour().to_list()
    counts = [0] * HOURS_PER_DAY
    for h in hours:
        counts[h] += 1
    total = sum(counts)
    if total == 0:
        return [DEFAULT_HOURLY_RATE] * HOURS_PER_DAY
    weights = [c / total for c in counts]
    return [w * daily_rate for w in weights]


def _lookup_parent_context(
    parent_id: str,
    submissions: pl.DataFrame,
    comments: pl.DataFrame,
) -> str | None:
    raw_id = parent_id
    if raw_id.startswith("t3_") or raw_id.startswith("t1_"):
        raw_id = raw_id[3:]

    post_match = submissions.filter(pl.col("post_id") == raw_id)
    if not post_match.is_empty():
        row = post_match.row(0, named=True)
        title = str(row.get("title") or "")
        body = str(row.get("selftext") or "")
        return _truncate(f"{title} -- {body}", PARENT_CONTEXT_CAP)

    cmt_match = comments.filter(pl.col("comment_id") == raw_id)
    if not cmt_match.is_empty():
        row = cmt_match.row(0, named=True)
        return _truncate(str(row.get("body") or ""), PARENT_CONTEXT_CAP)

    return None


def _truncate(text: str, cap: int) -> str:
    text = text.strip()
    if len(text) <= cap:
        return text
    return text[:cap].rstrip() + "..."
