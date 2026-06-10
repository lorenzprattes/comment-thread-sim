"""score comments with detoxify.

Usage:  uv run python scripts/score_toxicity.py
        uv run python scripts/score_toxicity.py --device cpu
"""

import argparse
import time
from pathlib import Path

import polars as pl
import torch
from detoxify import Detoxify

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "parquet"
SCORES_DIR = DATA_DIR / "scores"
BATCH_SIZE = 512

TOXICITY_COLS = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack"]


def score_batch(model: Detoxify, texts: list[str]) -> dict[str, list[float]]:
    clean = [t if (t and isinstance(t, str)) else " " for t in texts]
    with torch.no_grad():
        results = model.predict(clean)
    return {k: (v if isinstance(v, list) else [v]) for k, v in results.items()}


def score_all(model: Detoxify, ids: list[str], texts: list[str]) -> pl.DataFrame:
    out_ids: list[str] = []
    out_scores: dict[str, list[float]] = {c: [] for c in TOXICITY_COLS}
    for start in range(0, len(texts), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(texts))
        scores = score_batch(model, texts[start:end])
        out_ids.extend(ids[start:end])
        for c in TOXICITY_COLS:
            out_scores[c].extend(scores[c])

    return pl.DataFrame({"id": out_ids, **out_scores})


def build_text(df: pl.DataFrame, table: str) -> pl.DataFrame:
    #Add a `text` column: comment body, or submission title + selftext.
    if table == "comments":
        return df.with_columns(pl.col("body").alias("text"))
    # Submissions: title + selftext, dropping [removed]/[deleted] placeholders
    return df.with_columns(
        pl.concat_str(
            pl.col("title").fill_null(""),
            pl.when(pl.col("selftext").is_in(["[removed]", "[deleted]"]) | pl.col("selftext").is_null())
            .then(pl.lit(""))
            .otherwise(pl.col("selftext")),
            separator=" ",
        )
        .str.strip_chars()
        .alias("text")
    )


# (table, source file, output file)
TABLES = [
    ("comments", "comments.parquet", "comments.parquet"),
    ("submissions", "submissions.parquet", "submissions.parquet"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    args = ap.parse_args()

    print(f"Loading model on {args.device}...")
    model = Detoxify("original", device=args.device)

    for sub in ("whowouldwin",):
      for table, src_name, out_name in TABLES:
        src_path = DATA_DIR / sub / src_name
        out_path = SCORES_DIR / sub / out_name
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if not src_path.exists():
            continue

        df = build_text(pl.read_parquet(src_path), table)

        # Skip already-scored IDs
        done_ids: set[str] = set()
        if out_path.exists():
            done_ids = set(pl.read_parquet(out_path, columns=["id"])["id"].to_list())

        remaining = df.filter(~pl.col("id").is_in(done_ids))
        if len(remaining) == 0:
            print(f"[skip] {sub}/{table} — already complete ({len(done_ids)} rows)")
            continue

        ids = remaining["id"].to_list()
        texts = remaining["text"].to_list()
        n = len(texts)
        print(f"\n[scoring] {sub}/{table} — {n} rows ({len(done_ids)} already done)")

        t0 = time.time()
        CHUNK = 50_000
        for chunk_start in range(0, n, CHUNK):
            chunk_end = min(chunk_start + CHUNK, n)
            chunk_ids = ids[chunk_start:chunk_end]
            chunk_texts = texts[chunk_start:chunk_end]

            print(f"  chunk {chunk_start:>7d}–{chunk_end:<7d} ...", end="", flush=True)
            ct = time.time()
            scores_df = score_all(model, chunk_ids, chunk_texts)
            scores_df = scores_df.with_columns(
                pl.lit(sub).alias("subreddit"),
                pl.lit(table).alias("table"),
            )
            for c in TOXICITY_COLS:
                scores_df = scores_df.with_columns(pl.col(c).cast(pl.Float32))

            if out_path.exists():
                existing = pl.read_parquet(out_path)
                scores_df = pl.concat([existing, scores_df])
            scores_df.write_parquet(out_path)

            elapsed_chunk = time.time() - ct
            elapsed_total = time.time() - t0
            done_so_far = chunk_end
            print(f"  {elapsed_chunk:.1f}s ({done_so_far / elapsed_total:.0f} rows/s cumulative)")

        elapsed = time.time() - t0
        print(f"  done: {n} rows in {elapsed:.1f}s ({n / elapsed:.0f} rows/s)")

    print("\nAll scoring complete!")


if __name__ == "__main__":
    main()
