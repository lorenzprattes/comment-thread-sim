"""Prompts for the thread simulation LLM calls"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Comment, Post, User, UserTrace


ITEM_CHAR_CAP = 600

REPLY_INSTRUCTION = (
    "Write the comment this user adds to the thread. "
    "Output ONLY valid XML, nothing else.\n\n"
    "<target>[root] or C-number</target>\n"
    "<reply>...</reply>"
)


def _truncate(text: str, cap: int = ITEM_CHAR_CAP) -> str:
    text = text.strip()
    if len(text) <= cap:
        return text
    return text[:cap].rstrip() + "..."


def _format_trace(trace: UserTrace, index: int, default_sub: str) -> str:
    sub_part = f"r/{default_sub} · " if default_sub else ""
    text = _truncate(trace.text)
    if trace.is_post:
        return f'[P{index}] {sub_part}"{text}"'
    parent = f' (re: "{_truncate(trace.parent_context, 120)}")' if trace.parent_context else ""
    return f'[P{index}] {sub_part}"{text}"{parent}'


def _render_history(user: User, subreddit: str) -> str:
    traces = user.trace_posts + user.trace_comments
    if not traces:
        return "(no prior activity)"
    return "\n".join(
        _format_trace(t, i, subreddit) for i, t in enumerate(traces, start=1)
    )


# Thread elision: keep the first THREAD_HEAD and last THREAD_TAIL comments and
# drop the middle. Bounds the prompt so it never blows the context window
THREAD_HEAD = 15
THREAD_TAIL = 15


def _comment_depths(comments: list[Comment], post_id: str) -> dict[str, int]:
    """Reply depth of each comment (1 = top-level), over the full thread."""
    by_id = {c.comment_id: c for c in comments}
    memo: dict[str, int] = {}

    def depth(cid: str) -> int:
        if cid in memo:
            return memo[cid]
        c = by_id.get(cid)
        parent = c.parent_id if c else None
        memo[cid] = 1 if (parent is None or parent not in by_id) else 1 + depth(parent)
        return memo[cid]

    return {c.comment_id: depth(c.comment_id) for c in comments}


def _render_thread(
    post: Post,
    comments: list[Comment],
    subreddit: str,
    head: int = THREAD_HEAD,
    tail: int = THREAD_TAIL,
) -> tuple[str, list[Comment]]:
    sub_part = f"r/{subreddit} · " if subreddit else ""
    lines = ["<thread>", f'[root] {sub_part}u/{post.author} · "{post.title}"']
    if post.body and post.body.strip():
        lines.append(f'"{_truncate(post.body)}"')

    # chronological order (comments accumulate in time); elide the middle
    n = len(comments)
    if n <= head + tail:
        visible = list(comments)
        gap_at = -1
    else:
        visible = list(comments[:head]) + list(comments[-tail:])
        gap_at = head  # placeholder goes before the tail block

    depths = _comment_depths(comments, post.post_id)
    flat: list[Comment] = []
    for zero_i, comment in enumerate(visible):
        if zero_i == gap_at:
            lines.append(f"[+{n - head - tail} comments]")
        flat.append(comment)
        indent = "  " * depths.get(comment.comment_id, 1)
        lines.append(f'{indent}[C{zero_i + 1}] u/{comment.author} · "{_truncate(comment.body)}"')
    lines.append("</thread>")
    return "\n".join(lines), flat



def build_reply_messages(
    user: User,
    post: Post,
    comments: list[Comment],
    subreddit: str,
    thread_head: int = THREAD_HEAD,
    thread_tail: int = THREAD_TAIL,
) -> tuple[list[dict[str, str]], list[Comment]]:
    thread_block, flat_comments = _render_thread(post, comments, subreddit, thread_head, thread_tail)
    sub_label = f"r/{subreddit}" if subreddit else "this subreddit"
    history = _render_history(user, subreddit)

    user_msg = (
        f"You are u/{user.username}, a user of {sub_label}.\n\n"
        f"You have posted:\n{history}\n\n"
        f"{thread_block}\n\n"
        f"{REPLY_INSTRUCTION}"
    )
    return [{"role": "user", "content": user_msg}], flat_comments


