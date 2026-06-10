"""Reply parsing and validation for the thread engine."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Comment


_REPLY_PLACEHOLDERS = {
    "your comment text",
    "your reply",
    "your comment text here",
    "reply text here",
    "...",
}


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


_TAG_RE = re.compile(r"</?(?:reply|target|feed|action)>", re.IGNORECASE)
_TARGET_BLOCK_RE = re.compile(r"<target>.*?</target>", re.DOTALL | re.IGNORECASE)


def parse_reply(text: str, flat_comments: list[Comment]) -> tuple[Comment | None, str, bool]:
    """-> (parent comment or None for root, body, target_ok).

    target_ok=False means the model named a target we could not resolve (so the
    engine can retry instead of silently rooting the comment).
    """
    target_m = re.search(r"<target>(.*?)</target>", text, re.DOTALL)
    target_str = target_m.group(1).strip() if target_m else "[root]"

    # Body = everything after the LAST <reply> open tag. Using the last tag (rather
    # than a non-greedy <reply>...</reply>) makes us robust to models that nest the
    # template (e.g. Mistral emitting <reply><target>..</target><reply>..) or that
    # get truncated before the closing </reply>.
    if re.search(r"<reply>", text, re.IGNORECASE):
        body = re.split(r"<reply>", text, flags=re.IGNORECASE)[-1]
    else:
        body = text
    # Drop any stray/nested structural tags and leftover target blocks.
    body = _TARGET_BLOCK_RE.sub("", body)
    body = _TAG_RE.sub("", body).strip()
    target, target_ok = _resolve_target(target_str, flat_comments)
    return target, body, target_ok


def _resolve_target(text: str, flat_comments: list[Comment]) -> tuple[Comment | None, bool]:
    stripped = text.strip()
    if re.match(r"^\[?root\]?$", stripped, re.IGNORECASE):
        return None, True
    m = re.match(r"\[?C(\d+)\]?", stripped, re.IGNORECASE)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(flat_comments):
            return flat_comments[idx], True
    return None, False


def _is_valid_reply(body: str) -> bool:
    b = body.strip()
    return bool(b) and b.lower() not in _REPLY_PLACEHOLDERS
