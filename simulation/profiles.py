"""Build agent profiles from the data."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl


TRACE_TEXT_CAP = 200
PARENT_CONTEXT_CAP = 100

_NON_USER_AUTHORS = ("[deleted]", "[removed]", "AutoModerator")
_BOT_SUFFIX = "_bot"


def _normalize_submissions(path: str) -> pl.DataFrame:
    """Load + rename submission columns, drop non-user/bot authors."""
    df = pl.read_parquet(path)
    renames = {}
    if "id" in df.columns:
        renames["id"] = "post_id"
    if "author" in df.columns:
        renames["author"] = "author_id"
    df = df.rename(renames)
    return (
        df.filter(pl.col("author_id").is_not_null())
        .filter(~pl.col("author_id").is_in(_NON_USER_AUTHORS))
        .filter(~pl.col("author_id").str.ends_with(_BOT_SUFFIX))
    )


def _normalize_comments(path: str) -> pl.DataFrame:
    """Load + rename comment columns, drop non-user/bot/deleted."""
    df = pl.read_parquet(path)
    renames = {}
    if "id" in df.columns:
        renames["id"] = "comment_id"
    if "link_id" in df.columns:
        renames["link_id"] = "post_id"
    if "author" in df.columns:
        renames["author"] = "author_id"
    df = df.rename(renames)
    df = df.filter(pl.col("author_id").is_not_null())
    df = df.filter(~pl.col("author_id").is_in(_NON_USER_AUTHORS))
    df = df.filter(~pl.col("author_id").str.ends_with(_BOT_SUFFIX))
    df = df.with_columns(pl.col("body").cast(pl.Utf8).fill_null("").str.strip_chars())
    return df.filter(~pl.col("body").str.to_lowercase().is_in(["[deleted]", "[removed]", ""]))


def build_profiles_for_authors(
    submissions_norm: pl.DataFrame,
    comments_norm: pl.DataFrame,
    authors: list[str],
    before: datetime,
    max_trace_posts: int = 10,
    max_trace_comments: int = 20,
) -> dict[str, Any]:
    """Profiles for an explicit author list using only activity before `before`."""
    subs = submissions_norm.filter(pl.col("created_utc") < before)
    cmts = comments_norm.filter(pl.col("created_utc") < before)

    users: dict[str, Any] = {}
    for author in authors:
        if author in users:
            continue
        if not author or author in _NON_USER_AUTHORS or author.endswith(_BOT_SUFFIX):
            users[author] = _empty_profile()
            continue
        users[author] = _build_one_profile(author, subs, cmts, max_trace_posts, max_trace_comments)
    return {"users": users}


def _empty_profile() -> dict[str, Any]:
    return {"recent_posts": [], "recent_comments": []}


def _build_one_profile(
    user_id: str,
    submissions: pl.DataFrame,
    comments: pl.DataFrame,
    max_trace_posts: int,
    max_trace_comments: int,
) -> dict[str, Any]:
    user_posts = submissions.filter(pl.col("author_id") == user_id)
    user_comments = comments.filter(pl.col("author_id") == user_id)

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
        parent_ctx = _lookup_parent_context(str(row.get("parent_id") or ""), submissions, comments)
        recent_comments.append({
            "text": body,
            "parent_context": parent_ctx,
            "is_post": False,
        })

    return {"recent_posts": recent_posts, "recent_comments": recent_comments}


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
