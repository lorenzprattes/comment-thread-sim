"""Data structs for the simulation, plus small helpers shared across modules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class UserTrace:
    text: str
    parent_context: str | None
    is_post: bool


@dataclass
class User:
    username: str
    trace_posts: list[UserTrace]
    trace_comments: list[UserTrace]


@dataclass
class Post:
    post_id: str
    author: str
    title: str
    body: str


@dataclass
class Comment:
    comment_id: str
    post_id: str
    parent_id: str  # post_id for top-level replies, comment_id otherwise
    author: str
    body: str


def truncate(text: str, cap: int) -> str:
    text = text.strip()
    if len(text) <= cap:
        return text
    return text[:cap].rstrip() + "..."
