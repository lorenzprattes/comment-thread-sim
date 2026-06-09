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


def _is_valid_reply(body: str) -> bool:
    b = body.strip()
    return bool(b) and b.lower() not in _REPLY_PLACEHOLDERS
