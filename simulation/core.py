"""Data structs for the simulation where the world is a list of posts plus, per post, an ordered list of comments.
Seed content (the stuff displayed when agents first are spawned) comes from the real data. Anything
agents generate during a run gets appended.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime

import polars as pl


HOURS_PER_DAY = 24
MINUTES_PER_HOUR = 60
MINUTES_PER_DAY = HOURS_PER_DAY * MINUTES_PER_HOUR


@dataclass
class UserTrace:
    """A single acition from the seed data."""

    text: str
    parent_context: str | None
    is_post: bool
    subreddit: str = ""


@dataclass
class User:
    """The user profile."""

    username: str
    trace_posts: list[UserTrace]
    trace_comments: list[UserTrace]
    hourly_rates: list[float]

    def __post_init__(self) -> None:
        if len(self.hourly_rates) != HOURS_PER_DAY:
            raise ValueError(
                f"hourly_rates must have {HOURS_PER_DAY} entries, got {len(self.hourly_rates)}"
            )


class SimulatedAgent:
    """The agent implementation."""

    def __init__(self, user: User, seed: int) -> None:
        self.user = user
        self._rng = random.Random(seed)

    @property
    def username(self) -> str:
        return self.user.username

    def has_opportunity(self, current_hour: int, ticks_per_day: int) -> bool:
        # Bernoulli draw of the hour-of-day activity Poisson rate from the user.
        rate = self.user.hourly_rates[current_hour]
        if rate <= 0:
            return False
        minutes_per_tick = MINUTES_PER_DAY / ticks_per_day
        lambda_tick = rate * minutes_per_tick / MINUTES_PER_HOUR
        return self._rng.random() < lambda_tick


@dataclass
class Post:
    post_id: str
    author: str
    title: str
    body: str
    tick: int
    is_real: bool


@dataclass
class Comment:
    comment_id: str
    post_id: str
    parent_id: str  # post_id for top-level replies, comment_id otherwise
    author: str
    body: str
    tick: int
    is_real: bool


# Reddit fullnames look like t3_<id> (submission) or t1_<id> (comment).
_FULLNAME_PREFIX_PATTERN = r"^t[13]_"
_DELETED_MARKERS = {"[deleted]", "[removed]", ""}


@dataclass
class WorldState:
    posts: list[Post] = field(default_factory=list)
    comments_by_post: dict[str, list[Comment]] = field(default_factory=dict)
    post_index: dict[str, Post] = field(default_factory=dict)

    def seed_from_parquet(
        self,
        submissions_path: str,
        comments_path: str,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> None:
        submissions = _normalize_submissions(pl.read_parquet(submissions_path))
        comments = _normalize_comments(pl.read_parquet(comments_path))

        if start is not None:
            submissions = submissions.filter(pl.col("created_utc") >= start)
            comments = comments.filter(pl.col("created_utc") >= start)
        if end is not None:
            submissions = submissions.filter(pl.col("created_utc") < end)
            comments = comments.filter(pl.col("created_utc") < end)

        submissions = submissions.sort("created_utc", nulls_last=False)
        comments = comments.sort("created_utc", nulls_last=False)

        for row in submissions.iter_rows(named=True):
            post = Post(
                post_id=str(row["post_id"]),
                author=str(row.get("author_id") or ""),
                title=str(row.get("title") or ""),
                body=str(row.get("selftext") or ""),
                tick=-1,
                is_real=True,
            )
            self.posts.append(post)
            self.post_index[post.post_id] = post
            self.comments_by_post.setdefault(post.post_id, [])

        for row in comments.iter_rows(named=True):
            body = str(row.get("body") or "").strip()
            if body.lower() in _DELETED_MARKERS:
                continue
            post_id = str(row["post_id"])
            comment = Comment(
                comment_id=str(row["comment_id"]),
                post_id=post_id,
                parent_id=str(row.get("parent_id") or post_id),
                author=str(row.get("author_id") or ""),
                body=body,
                tick=-1,
                is_real=True,
            )
            self.comments_by_post.setdefault(post_id, []).append(comment)

    def add_post(self, post: Post) -> None:
        self.posts.append(post)
        self.post_index[post.post_id] = post
        self.comments_by_post.setdefault(post.post_id, [])

    def add_comment(self, comment: Comment) -> None:
        self.comments_by_post.setdefault(comment.post_id, []).append(comment)

    def get_feed(self, n: int = 25) -> list[Post]:
        return list(reversed(self.posts[-n:]))

    def get_thread(self, post_id: str) -> list[Comment]:
        return sorted(self.comments_by_post.get(post_id, []), key=lambda c: c.tick)

    def comment_count(self, post_id: str) -> int:
        return len(self.comments_by_post.get(post_id, []))

#cause reddit data is a mess lol
def _normalize_submissions(df: pl.DataFrame) -> pl.DataFrame:
    renames = {}
    if "id" in df.columns:
        renames["id"] = "post_id"
    if "author" in df.columns:
        renames["author"] = "author_id"
    df = df.rename(renames)

    if "post_id" not in df.columns:
        raise ValueError("submissions parquet is missing the post id column")
    return df

#cause reddit data is a mess lol
def _normalize_comments(df: pl.DataFrame) -> pl.DataFrame:
    # Strip t3_/t1_ prefixes so link_id and parent_id are joinable as raw ids.
    if "link_id" in df.columns:
        df = df.with_columns(
            pl.col("link_id").cast(pl.Utf8).str.replace(_FULLNAME_PREFIX_PATTERN, ""),
        )
    if "parent_id" in df.columns:
        df = df.with_columns(
            pl.col("parent_id").cast(pl.Utf8).str.replace(_FULLNAME_PREFIX_PATTERN, ""),
        )

    renames = {}
    if "id" in df.columns:
        renames["id"] = "comment_id"
    if "link_id" in df.columns:
        renames["link_id"] = "post_id"
    if "author" in df.columns:
        renames["author"] = "author_id"
    df = df.rename(renames)

    required = {"comment_id", "post_id", "author_id", "body", "parent_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"comments parquet is missing columns: {sorted(missing)}")
    return df
