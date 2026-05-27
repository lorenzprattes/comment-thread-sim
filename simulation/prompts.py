"""This file sotres the pormpts for the LLMs.

Turn 1: ask the user what they do next. The model can do either:
    <action>post</action> + <generated_post>...</generated_post>
    or
    <action>comment</action> + <feed>F<n></feed>

Turn 2 (if decided to comment): show the thread and get <target> + <reply>.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import Comment, Post, User, UserTrace, WorldState


ITEM_CHAR_CAP = 600

ACTION_INSTRUCTION = (
    "Decide what this user does next. Output ONLY valid XML, nothing else.\n"
    "\n"
    "If posting:\n"
    "<action>post</action>\n"
    "<generated_post>\n"
    "<title>...</title>\n"
    "<body>...</body>\n"
    "</generated_post>\n"
    "\n"
    "If commenting on a feed post:\n"
    "<action>comment</action>\n"
    "<feed>F3</feed>"
)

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
    sub = trace.subreddit or default_sub
    sub_part = f"r/{sub} · " if sub else ""
    text = _truncate(trace.text)
    if trace.is_post:
        return f'[P{index}] {sub_part}"{text}"'
    parent = f' (re: "{_truncate(trace.parent_context, 120)}")' if trace.parent_context else ""
    return f'[P{index}] {sub_part}"{text}"{parent}'


def _format_feed_post(post: Post, index: int, subreddit: str, n_comments: int) -> str:
    sub_part = f"r/{subreddit}" if subreddit else ""
    author = f"u/{post.author}" if post.author else ""
    comments_part = f"{n_comments} comments" if n_comments else ""
    meta = " · ".join(p for p in (sub_part, author, comments_part) if p)
    body = _truncate(f"{post.title}\n{post.body}".strip())
    return f'[F{index}] {meta} · "{body}"' if meta else f'[F{index}] "{body}"'


def _render_history(user: User, subreddit: str) -> str:
    traces = user.trace_posts + user.trace_comments
    if not traces:
        return "(no prior activity)"
    return "\n".join(
        _format_trace(t, i, subreddit) for i, t in enumerate(traces, start=1)
    )


def _render_feed(feed: list[Post], world: WorldState, subreddit: str) -> str:
    if not feed:
        return "(empty)"
    return "\n".join(
        _format_feed_post(p, i, subreddit, world.comment_count(p.post_id))
        for i, p in enumerate(feed, start=1)
    )


def _walk_thread(comments: list[Comment], post_id: str) -> list[tuple[Comment, int]]:
    children: dict[str, list[Comment]] = {}
    for c in comments:
        children.setdefault(c.parent_id, []).append(c)
    out: list[tuple[Comment, int]] = []

    def walk(parent_id: str, depth: int) -> None:
        for child in children.get(parent_id, []):
            out.append((child, depth))
            walk(child.comment_id, depth + 1)

    walk(post_id, 1)
    return out


def _render_thread(post: Post, comments: list[Comment], subreddit: str) -> tuple[str, list[Comment]]:
    sub_part = f"r/{subreddit} · " if subreddit else ""
    lines = ["<thread>", f'[root] {sub_part}u/{post.author} · "{post.title}"']
    if post.body and post.body.strip():
        lines.append(f'"{_truncate(post.body)}"')

    dfs = _walk_thread(comments, post.post_id)
    flat: list[Comment] = []
    for i, (comment, depth) in enumerate(dfs, start=1):
        flat.append(comment)
        indent = "  " * depth
        lines.append(f'{indent}[C{i}] u/{comment.author} · "{_truncate(comment.body)}"')
    lines.append("</thread>")
    return "\n".join(lines), flat


def build_action_messages(
    user: User,
    feed: list[Post],
    world: WorldState,
    subreddit: str,
) -> list[dict[str, str]]:
    sub_label = f"r/{subreddit}" if subreddit else "this subreddit"
    history = _render_history(user, subreddit)
    feed_block = _render_feed(feed, world, subreddit)

    user_msg = (
        f"You are u/{user.username}, a user of {sub_label}.\n\n"
        f"You have posted:\n{history}\n\n"
        f"Recent feed:\n{feed_block}\n\n"
        f"{ACTION_INSTRUCTION}"
    )
    return [{"role": "user", "content": user_msg}]


def build_reply_messages(
    user: User,
    post: Post,
    comments: list[Comment],
    subreddit: str,
) -> tuple[list[dict[str, str]], list[Comment]]:
    thread_block, flat_comments = _render_thread(post, comments, subreddit)
    sub_label = f"r/{subreddit}" if subreddit else "this subreddit"
    history = _render_history(user, subreddit)

    user_msg = (
        f"You are u/{user.username}, a user of {sub_label}.\n\n"
        f"You have posted:\n{history}\n\n"
        f"{thread_block}\n\n"
        f"{REPLY_INSTRUCTION}"
    )
    return [{"role": "user", "content": user_msg}], flat_comments


