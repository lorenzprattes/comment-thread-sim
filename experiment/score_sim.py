"""Score comments using detoxifym, defaults to cpu but can use gpu with --device cuda:N

use with:
    uv run python -m experiment.score_sim runs/experiment/<run_id>/comments.parquet
    uv run python -m experiment.score_sim runs/experiment/<run_id>/comments.parquet --device cuda:0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl
import torch
from detoxify import Detoxify

TOXICITY_COLS = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack"]
BATCH = 256


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("comments", help="path to a runs comments.parquet")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:N")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    in_path = Path(args.comments)
    df = pl.read_parquet(in_path).with_columns(
        (pl.col("submission_id") + "_" + pl.col("rep").cast(pl.Utf8) + "_" + pl.col("position").cast(pl.Utf8)).alias("id")
    )

    print(f"Scoring {len(df)} simulated comments on {args.device}...")
    model = Detoxify("original", device=args.device)

    texts = df["body"].to_list()
    cols: dict[str, list[float]] = {c: [] for c in TOXICITY_COLS}
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            chunk = [t if (t and isinstance(t, str)) else " " for t in texts[i : i + BATCH]]
            res = model.predict(chunk)
            for c in TOXICITY_COLS:
                vals = res[c]
                cols[c].extend(vals if isinstance(vals, list) else [vals])

    scores = pl.DataFrame({"id": df["id"], **{c: cols[c] for c in TOXICITY_COLS}})
    for c in TOXICITY_COLS:
        scores = scores.with_columns(pl.col(c).cast(pl.Float32))

    out = df.join(scores, on="id", how="left")
    out_path = Path(args.out) if args.out else in_path.with_name("scores.parquet")
    out.write_parquet(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
