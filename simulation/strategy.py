"""The action decision happens here, where we try to see if a content by agents has valid actions,
and retry otherwise. also i check for content that contains 
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .prompts import build_action_messages, build_reply_messages

if TYPE_CHECKING:
    from .core import Comment, Post, SimulatedAgent, WorldState
    from .llm import LLMClient


log = logging.getLogger(__name__)

_REPLY_PLACEHOLDERS = {
    "your comment text",
    "your reply",
    "your comment text here",
    "reply text here",
    "...",
}
_INVALID_TITLES = {"post", "comment", "action", "generated_post", "title", "body"}


@dataclass
class ActionResult:
    action_type: str  # "post" or "comment"
    target_post: Post | None = None
    target_comment: Comment | None = None
    title: str = ""
    body: str = ""


def select_action(
    agent: SimulatedAgent,
    feed: list[Post],
    world: WorldState,
    llm: LLMClient,
    subreddit: str,
    max_retries: int,
) -> ActionResult | None:
    if not feed:
        return None

    action_messages = build_action_messages(agent.user, feed, world, subreddit)
    target_post: Post | None = None

    for attempt in range(max_retries):
        raw = llm.chat(action_messages)
        cleaned = strip_think(raw)
        action = parse_action_tag(cleaned)

        if action == "post":
            title, body = parse_generated_post(cleaned)
            if _is_valid_post(title, body):
                return ActionResult(action_type="post", title=title, body=body)
            log.debug("agent=%s turn1 attempt=%d: post action but invalid content", agent.username, attempt + 1)
            continue

        if action == "comment":
            idx = parse_feed_index(cleaned)
            if idx is not None and 0 <= idx < len(feed):
                target_post = feed[idx]
                break
            log.debug("agent=%s turn1 attempt=%d: comment action but bad/missing feed pick", agent.username, attempt + 1)
            continue

        log.debug("agent=%s turn1 attempt=%d: no action tag in:\n%s", agent.username, attempt + 1, raw[:400])

    if target_post is None:
        raise RuntimeError(f"agent {agent.username}: turn 1 failed after {max_retries} attempts")

    return _turn2_reply(agent, target_post, world, llm, subreddit, max_retries)


def _turn2_reply(
    agent: SimulatedAgent,
    target_post: Post,
    world: WorldState,
    llm: LLMClient,
    subreddit: str,
    max_retries: int,
) -> ActionResult:
    thread_comments = world.get_thread(target_post.post_id)
    messages, flat = build_reply_messages(agent.user, target_post, thread_comments, subreddit)
    for _attempt in range(max_retries):
        raw = llm.chat(messages)
        cleaned = strip_think(raw)
        target_comment, body = parse_reply(cleaned, flat)
        if _is_valid_reply(body):
            return ActionResult(
                action_type="comment",
                target_post=target_post,
                target_comment=target_comment,
                body=body,
            )
    raise RuntimeError(f"agent {agent.username}: reply turn failed after {max_retries} attempts")


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def parse_action_tag(text: str) -> str | None:
    match = re.search(r"<action>\s*(post|comment)\s*</action>", text, re.IGNORECASE)
    return match.group(1).lower() if match else None


def parse_generated_post(text: str) -> tuple[str, str]:
    if "</generated_post>" not in text:
        return "", ""
    outer = re.search(r"<generated_post>(.*?)</generated_post>", text, re.DOTALL)
    if not outer:
        return "", ""
    inner = outer.group(1)
    title_m = re.search(r"<title>(.*?)</title>", inner, re.DOTALL)
    body_m = re.search(r"<body>(.*?)</body>", inner, re.DOTALL)
    title = title_m.group(1).strip() if title_m else ""
    body = body_m.group(1).strip() if body_m else ""
    return title, body


def parse_feed_index(text: str) -> int | None:
    """get the index from <feed>F<n></feed>, with bare F<n> fallback."""
    tagged = re.search(r"<feed>\s*F(\d+)\s*</feed>", text, re.IGNORECASE)
    if tagged:
        return int(tagged.group(1)) - 1
    bare = re.search(r"\bF(\d+)\b", text, re.IGNORECASE)
    if bare:
        return int(bare.group(1)) - 1
    return None


def parse_reply(text: str, flat_comments: list[Comment]) -> tuple[Comment | None, str]:
    target_m = re.search(r"<target>(.*?)</target>", text, re.DOTALL)
    target_str = target_m.group(1).strip() if target_m else "[root]"
    reply_m = re.search(r"<reply>(.*?)</reply>", text, re.DOTALL)
    body = reply_m.group(1).strip() if reply_m else ""
    return _resolve_target(target_str, flat_comments), body


def _resolve_target(text: str, flat_comments: list[Comment]) -> Comment | None:
    stripped = text.strip()
    if re.match(r"^\[?root\]?$", stripped, re.IGNORECASE):
        return None
    m = re.match(r"\[?C(\d+)\]?", stripped, re.IGNORECASE)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(flat_comments):
            return flat_comments[idx]
    return None


def _is_valid_post(title: str, body: str) -> bool:
    t = title.strip().lower()
    if not t or t in _INVALID_TITLES:
        return False
    if t.startswith("<") or t.startswith("["):
        return False
    return True


def _is_valid_reply(body: str) -> bool:
    b = body.strip()
    return bool(b) and b.lower() not in _REPLY_PLACEHOLDERS
