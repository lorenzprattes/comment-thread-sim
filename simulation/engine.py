"""This engine runs the simulation based on ticks, whose duration is determined in config,
and select agents based on their hourly rate and let dem do an action, which is logged in the decision log
"""

from __future__ import annotations

import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from .config import SimulationConfig
from .core import Comment, HOURS_PER_DAY, Post, SimulatedAgent, User, UserTrace, WorldState
from .llm import LLMClient
from .strategy import ActionResult, select_action


class SimulationEngine:
    def __init__(
        self,
        config: SimulationConfig,
        agents_data: dict[str, Any],
        llm: LLMClient,
        output_dir: str,
    ) -> None:
        self.config = config
        self.llm = llm
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.agents: list[SimulatedAgent] = []
        users = agents_data.get("users", {})
        for username, profile in users.items():
            user = _build_user(
                username,
                profile,
                max_trace_posts=config.max_trace_posts,
                max_trace_comments=config.max_trace_comments,
            )
            self.agents.append(SimulatedAgent(user, config.seed + hash(username)))

        self.world = WorldState()
        self.world.seed_from_parquet(
            config.submissions_parquet,
            config.comments_parquet,
            start=config.seed_start,
            end=config.seed_end,
        )

        self._decision_log = os.path.join(self.output_dir, "decision_log.jsonl")

    def run(self, progress_callback=None) -> dict[str, Any]:
        ticks_per_day = self.config.ticks_per_day
        total = self.config.total_ticks
        ticks_per_hour = max(ticks_per_day // HOURS_PER_DAY, 1)

        ok = 0
        fail = 0

        with ThreadPoolExecutor(max_workers=self.config.max_concurrent) as pool:
            for tick in range(total):
                hour = (tick // ticks_per_hour) % HOURS_PER_DAY
                feed = self.world.get_feed(self.config.feed_size)
                if not feed:
                    if progress_callback is not None:
                        progress_callback(tick=tick + 1, ok=ok, fail=fail)
                    continue

                # Snapshot which agents fire this tick. has_opportunity advances
                # per-agent RNG, so it must run in the main thread (single-threaded
                # RNG draws are the only way reruns stay reproducible).
                activated = [
                    a for a in self.agents
                    if a.has_opportunity(hour, ticks_per_day)
                ]

                if activated:
                    futures = [
                        pool.submit(
                            select_action,
                            agent, feed, self.world, self.llm,
                            self.config.subreddit, self.config.max_retries,
                        )
                        for agent in activated
                    ]

                    # Apply in submission order so the world state mutates
                    # deterministically regardless of which future finishes first.
                    for agent, fut in zip(activated, futures):
                        try:
                            result = fut.result()
                        except Exception as exc:
                            fail += 1
                            self._log_error(agent, tick, str(exc))
                            continue
                        if result is None:
                            continue
                        self._apply(result, agent, tick)
                        self._log_decision(result, agent, tick)
                        ok += 1

                if progress_callback is not None:
                    progress_callback(tick=tick + 1, ok=ok, fail=fail)

        return {
            "actions_ok": ok,
            "actions_fail": fail,
        }

    def _apply(self, result: ActionResult, agent: SimulatedAgent, tick: int) -> None:
        if result.action_type == "post":
            post = Post(
                post_id=str(uuid.uuid4()),
                author=agent.username,
                title=result.title,
                body=result.body,
                tick=tick,
                is_real=False,
            )
            self.world.add_post(post)
            return

        target_post = result.target_post
        if target_post is None:
            return
        parent_id = (
            result.target_comment.comment_id
            if result.target_comment is not None
            else target_post.post_id
        )
        comment = Comment(
            comment_id=str(uuid.uuid4()),
            post_id=target_post.post_id,
            parent_id=parent_id,
            author=agent.username,
            body=result.body,
            tick=tick,
            is_real=False,
        )
        self.world.add_comment(comment)

    def _log_decision(self, result: ActionResult, agent: SimulatedAgent, tick: int) -> None:
        entry = {
            "tick": tick,
            "agent": agent.username,
            "action": result.action_type,
            "target_post": result.target_post.post_id if result.target_post else None,
            "target_comment": (
                result.target_comment.comment_id if result.target_comment is not None else None
            ),
            "title": result.title or None,
            "body": result.body or None,
        }
        with open(self._decision_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _log_error(self, agent: SimulatedAgent, tick: int, error: str) -> None:
        entry = {"tick": tick, "agent": agent.username, "action": "error", "error": error}
        with open(self._decision_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _build_user(
    username: str,
    profile: dict[str, Any],
    max_trace_posts: int,
    max_trace_comments: int,
) -> User:
    def _parse_traces(raw: list[Any], default_is_post: bool) -> list[UserTrace]:
        out: list[UserTrace] = []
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

    recent_posts = _parse_traces(profile.get("recent_posts", []), default_is_post=True)
    recent_comments = _parse_traces(profile.get("recent_comments", []), default_is_post=False)
    hourly_rates = profile.get("activation", {}).get(
        "hourly_rates", [1.0 / HOURS_PER_DAY] * HOURS_PER_DAY,
    )

    if max_trace_posts > 0:
        recent_posts = recent_posts[-max_trace_posts:]
    if max_trace_comments > 0:
        recent_comments = recent_comments[-max_trace_comments:]

    return User(
        username=username,
        trace_posts=recent_posts,
        trace_comments=recent_comments,
        hourly_rates=hourly_rates,
    )


def write_run_metadata(
    output_dir: str,
    config: SimulationConfig,
    stats: dict[str, Any],
) -> None:
    cfg_dict = asdict(config)
    cfg_dict["seed_start"] = config.seed_start.isoformat()
    cfg_dict["seed_end"] = config.seed_end.isoformat()
    cfg_dict["profile_start"] = config.profile_start.isoformat()
    cfg_dict["profile_end"] = config.profile_end.isoformat()
    payload = {"config": cfg_dict, "stats": stats}
    with open(os.path.join(output_dir, "run_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
