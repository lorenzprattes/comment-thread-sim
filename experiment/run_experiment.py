"""Run the simulation over a selection of threads

We multithread the runs, and each one is one thread with sequential comment gen.

Use:
for testing:
    uv run python -m experiment.run_experiment --backend echo --limit 3

locally:
    uv run python -m experiment.run_experiment --backend vllm --model Qwen/Qwen2.5-7B-Instruct --reps 2
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

from experiment.data import load_scored_comments, load_scored_submissions
from simulation.core import Comment, Post
from simulation.llm import EchoClient, OpenAIClient
from simulation.profiles import (
    _normalize_comments,
    _normalize_submissions,
    build_profiles_for_authors,
)
from simulation.engine import ThreadSimulation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

_FULLNAME_PREFIX = ("t1_", "t3_")
VLLM_DEFAULT_BASE_URL = "http://localhost:8000/v1"
VLLM_DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _strip_prefix(fullname: str) -> str:
    for p in _FULLNAME_PREFIX:
        if fullname.startswith(p):
            return fullname[len(p):]
    return fullname


def _build_llm(args):
    if args.backend == "echo":
        return EchoClient()
    if args.backend == "vllm":
        return OpenAIClient(
            model=args.model or VLLM_DEFAULT_MODEL,
            base_url=args.base_url or VLLM_DEFAULT_BASE_URL,
            api_key="dummy",  # vLLM ignores it
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            repetition_penalty=args.repetition_penalty,
            frequency_penalty=args.frequency_penalty,
            presence_penalty=args.presence_penalty,
            chat_template_kwargs={"enable_thinking": False} if args.no_think else None,
        )
    raise ValueError(args.backend)


def _git_state() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _make_post(row: dict) -> Post:
    return Post(
        post_id=str(row["submission_id"]),
        author=str(row.get("author") or ""),
        title=str(row.get("title") or ""),
        body=str(row.get("selftext") or ""),
        tick=-1,
        is_real=True,
    )


def _make_seed_comment(row: dict) -> Comment:
    return Comment(
        comment_id=str(row["id"]),
        post_id=str(row["submission_id"]),
        parent_id=_strip_prefix(str(row.get("parent_id") or row["submission_id"])),
        author=str(row.get("author") or ""),
        body=str(row.get("body") or ""),
        tick=int(row["position"]),
        is_real=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subreddit", default="whowouldwin")
    ap.add_argument("--roster", default=None, help="roster parquet (default experiment/roster_<sub>.parquet)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--backend", default="echo", choices=("echo", "vllm"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--repetition-penalty", type=float, default=None, help="vLLM repetition_penalty (e.g. 1.2); curbs verbatim looping")
    ap.add_argument("--frequency-penalty", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--no-think", action="store_true", help="disable Qwen3-style thinking via chat_template_kwargs")
    ap.add_argument("--max-sim-length", type=int, default=None, help="cap simulated post-seed comments per thread (default: none — match real thread length)")
    ap.add_argument("--thread-head", type=int, default=15, help="comments kept from the start of the thread shown to agents")
    ap.add_argument("--thread-tail", type=int, default=15, help="comments kept from the end of the thread shown to agents")
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--max-concurrent", type=int, default=16, help="parallel thread x rep runs")
    ap.add_argument("--max-trace-posts", type=int, default=10)
    ap.add_argument("--max-trace-comments", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="only first K roster threads (debug)")
    ap.add_argument("--output-root", default=str(PROJECT_ROOT / "runs" / "experiment"))
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()

    roster_path = args.roster or (PROJECT_ROOT / "experiment" / f"roster_{args.subreddit}.parquet")
    roster = pl.read_parquet(roster_path)
    if args.limit:
        roster = roster.head(args.limit)
    seed_n = int(roster["seed_n"][0])

    print(f"Loading {args.subreddit} data + profiles...")
    comments = load_scored_comments(args.subreddit)
    submissions = load_scored_submissions(args.subreddit)
    subs_norm = _normalize_submissions(str(PROJECT_ROOT / "data" / "parquet" / args.subreddit / "submissions.parquet"))
    cmts_norm = _normalize_comments(str(PROJECT_ROOT / "data" / "parquet" / args.subreddit / "comments.parquet"))

    sub_index = {r["id"]: r for r in submissions.iter_rows(named=True)}
    llm = _build_llm(args)

    # build the (thread x rep) job list
    jobs = []
    for r in roster.iter_rows(named=True):
        for rep in range(args.reps):
            jobs.append((r, rep))

    def run_one(job):
        meta, rep = job
        sid = meta["submission_id"]
        sub_row = sub_index.get(sid)
        if sub_row is None:
            return [], None
        thread = comments.filter(pl.col("submission_id") == sid).sort("position")
        seed_rows = thread.head(seed_n)
        rest_rows = thread.slice(seed_n)

        post = _make_post({**sub_row, "submission_id": sid})
        seed_comments = [_make_seed_comment(row) for row in seed_rows.iter_rows(named=True)]

        author_sequence = rest_rows["author"].to_list()
        before = sub_row["created_utc"]
        profiles = build_profiles_for_authors(
            subs_norm, cmts_norm, author_sequence, before,
            args.max_trace_posts, args.max_trace_comments,
        )["users"]

        sim = ThreadSimulation(
            submission=post,
            seed_comments=seed_comments,
            author_sequence=author_sequence,
            profiles=profiles,
            llm=llm,
            subreddit=args.subreddit,
            max_retries=args.max_retries,
            max_sim_length=args.max_sim_length,
            thread_head=args.thread_head,
            thread_tail=args.thread_tail,
        )
        out = sim.run()
        stats = {"submission_id": sid, "rep": rep, "seed_bracket": meta["seed_bracket"], **sim.stats}
        return [
            {
                "subreddit": args.subreddit,
                "submission_id": sid,
                "rep": rep,
                "position": c.position,
                "comment_id": c.comment_id,
                "author": c.author,
                "body": c.body,
                "parent_id": c.parent_id,
                "seed_bracket": meta["seed_bracket"],
            }
            for c in out
        ], stats

    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%S")
    out_dir = Path(args.output_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running {len(jobs)} thread x rep jobs (backend={args.backend})...")
    t0 = time.monotonic()
    records, stats_rows, done, failed = [], [], 0, 0
    with ThreadPoolExecutor(max_workers=args.max_concurrent) as pool:
        futures = [pool.submit(run_one, j) for j in jobs]
        for fut in as_completed(futures):
            try:
                recs, stats = fut.result()
                records.extend(recs)
                if stats is not None:
                    stats_rows.append(stats)
            except Exception as exc:
                failed += 1
                print(f"  [job failed] {exc}")
            done += 1
            if done % 10 == 0 or done == len(jobs):
                rate = done / (time.monotonic() - t0)
                print(f"  {done}/{len(jobs)} jobs ({rate:.1f}/s), {len(records)} comments")

    out_path = out_dir / "comments.parquet"
    pl.DataFrame(records).write_parquet(out_path)
    pl.DataFrame(stats_rows).write_parquet(out_dir / "thread_stats.parquet")

    metadata = {
        "subreddit": args.subreddit,
        "roster": str(roster_path),
        "n_threads": roster.height,
        "reps": args.reps,
        "backend": args.backend,
        "model": args.model or (VLLM_DEFAULT_MODEL if args.backend == "vllm" else "default"),
        "seed_n": seed_n,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "frequency_penalty": args.frequency_penalty,
        "presence_penalty": args.presence_penalty,
        "no_think": args.no_think,
        "max_sim_length": args.max_sim_length,
        "thread_head": args.thread_head,
        "thread_tail": args.thread_tail,
        "n_comments": len(records),
        "jobs": len(jobs),
        "failed": failed,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "git": _git_state(),
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"\nDone: {len(records)} comments from {len(jobs)} jobs in {metadata['elapsed_seconds']}s")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
