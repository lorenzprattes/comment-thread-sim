"""Data structs for the simulation."""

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


class SimulatedAgent:
    def __init__(self, user: User) -> None:
        self.user = user

    @property
    def username(self) -> str:
        return self.user.username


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
