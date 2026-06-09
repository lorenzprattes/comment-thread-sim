"""Thread-scoped simulation engine.

One run = one real thread. The world is a single submission + its first N seed
comments. We then replay the ground-truth author sequence (so each agent
comments exactly as often as in reality); for each event the agent sees its
persona + the submission + the thread so far, and writes the next comment.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from .core import Comment, Post, SimulatedAgent, User, UserTrace
from .llm import LLMClient
from .prompts import build_reply_messages
from .strategy import _is_valid_reply, parse_reply, strip_think


@dataclass
class SimComment:
    comment_id: str
    author: str
    body: str
    position: int           # 1-based position in the thread (seeds included)
    parent_id: str


def _build_user(username: str, profile: dict) -> User:
    def _traces(raw: list, default_is_post: bool) -> list[UserTrace]:
        out = []
        for item in raw:
            if isinstance(item, dict):
                out.append(UserTrace(
                    text=item.get("text", ""),
                    parent_context=item.get("parent_context"),
                    is_post=item.get("is_post", default_is_post),
                ))
            elif isinstance(item, str):
                out.append(UserTrace(text=item, parent_context=None, is_post=default_is_post))
        return out
    return User(
        username=username,
        trace_posts=_traces(profile.get("recent_posts", []), True),
        trace_comments=_traces(profile.get("recent_comments", []), False),
    )


class ThreadSimulation:
    def __init__(
        self,
        submission: Post,
        seed_comments: list[Comment],
        author_sequence: list[str],
        profiles: dict[str, dict],
        llm: LLMClient,
        subreddit: str,
        max_retries: int = 3,
        max_sim_length: int | None = 30,
        thread_head: int = 15,
        thread_tail: int = 15,
    ) -> None:
        self.submission = submission
        self.llm = llm
        self.subreddit = subreddit
        self.max_retries = max_retries
        self.thread_head = thread_head
        self.thread_tail = thread_tail

        self.comments: list[Comment] = list(seed_comments)

        if max_sim_length is not None:
            author_sequence = author_sequence[:max_sim_length]
        self.author_sequence = author_sequence

        self.agents = {
            name: SimulatedAgent(_build_user(name, profiles.get(name, {})))
            for name in set(author_sequence)
        }

    def run(self) -> list[SimComment]:
        out: list[SimComment] = []
        for author in self.author_sequence:
            agent = self.agents[author]
            try:
                comment = self._one_reply(agent)
            except Exception:
                break
            if comment is None:
                continue
            self.comments.append(comment)
            out.append(SimComment(
                comment_id=comment.comment_id,
                author=author,
                body=comment.body,
                position=len(self.comments),
                parent_id=comment.parent_id,
            ))
        return out

    def _one_reply(self, agent: SimulatedAgent) -> Comment | None:
        messages, flat = build_reply_messages(
            agent.user, self.submission, self.comments, self.subreddit,
            self.thread_head, self.thread_tail,
        )
        for _ in range(self.max_retries):
            raw = self.llm.chat(messages)
            cleaned = strip_think(raw)
            target_comment, body = parse_reply(cleaned, flat)
            if _is_valid_reply(body):
                parent_id = (
                    target_comment.comment_id
                    if target_comment is not None
                    else self.submission.post_id
                )
                return Comment(
                    comment_id=str(uuid.uuid4()),
                    post_id=self.submission.post_id,
                    parent_id=parent_id,
                    author=agent.username,
                    body=body,
                    tick=len(self.comments),
                    is_real=False,
                )
        return None
