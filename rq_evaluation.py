"""Evaluate the gabm against Reddit threads.
Run with:  uv run marimo edit rq_evaluation.py
"""

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell
def _():
    from collections import Counter
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    PROJECT_ROOT = mo.notebook_dir() or Path.cwd()
    RUNS_DIR = PROJECT_ROOT / "runs" / "experiment"

    # GABM runs to evaluate: label -> scores.parquet (output of experiment.score_sim)
    RUNS = {
        "Qwen2.5-7B": RUNS_DIR / "qwen_full" / "scores.parquet",
        "Mistral-Nemo-12B": RUNS_DIR / "nemo_full" / "scores.parquet",
    }
    SUBREDDIT = "whowouldwin"
    SEED_N = 3  # seed length; outcome = the whole rest of the thread (all post-seed comments)
    BRACKETS = ("low", "mid", "high")
    return (
        BRACKETS,
        Counter,
        PROJECT_ROOT,
        RUNS,
        SEED_N,
        SUBREDDIT,
        alt,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # GABM vs. real threads

    Each simulation run reproduces **one real thread**: the real participants
    (built from their pre-thread history) are reactivated in their real order,
    the first **N = 3** comments are kept verbatim as a fixed seed, and every
    later comment is generated. We then ask whether the simulated threads match
    the real ones on **structure** (RQ1) and **toxicity dynamics** (RQ2).

    The observational baseline this reproduces — toxic seeds precede toxic
    threads on real data — lives in `analysis.py`.
    """)
    return


@app.cell
def _(RUNS, mo, pl):
    # Load each GABM run's scored comments, tagged with a model label.
    _frames = []
    _missing = []
    for _label, _path in RUNS.items():
        if not _path.exists():
            _missing.append(_label)
            continue
        _df = pl.read_parquet(_path).with_columns(pl.lit(_label).alias("model"))
        _frames.append(_df)

    gabm = pl.concat(_frames, how="diagonal_relaxed")

    _warn = f"\n\n**Missing runs (skipped): {', '.join(_missing)}**" if _missing else ""
    mo.md(
        f"Loaded **{len(gabm):,}** simulated comments from "
        f"**{gabm['model'].n_unique()}** model(s): "
        f"{', '.join(gabm['model'].unique().to_list())}.{_warn}"
    )
    return (gabm,)


@app.cell
def _(PROJECT_ROOT, SUBREDDIT, gabm, mo, pl):
    from experiment.data import load_scored_comments

    # Ground-truth comments for the simulated threads, with reply-tree parents.
    _sids = gabm["submission_id"].unique().to_list()
    gt = (
        load_scored_comments(SUBREDDIT)
        .filter(pl.col("submission_id").is_in(_sids))
        .with_columns(pl.col("parent_id").str.replace(r"^t[13]_", "").alias("parent_id"))
        .select("submission_id", pl.col("id").alias("comment_id"), "parent_id", "toxicity", "position")
    )

    # Roster gives the canonical seed bracket per thread (terciles of seed toxicity).
    brackets = (
        pl.read_parquet(PROJECT_ROOT / "experiment" / f"roster_{SUBREDDIT}.parquet")
        .select("submission_id", "seed_bracket", "seed_toxicity")
    )

    mo.md(
        f"Ground truth: **{len(gt):,}** real comments across "
        f"**{gt['submission_id'].n_unique():,}** simulated threads."
    )
    return brackets, gt


@app.cell
def _(mo):
    mo.md(r"""
    # RQ1 — reply-tree structure

    For each thread we build the reply tree from `(comment_id, parent_id)` and
    measure two shape statistics, then compare the GABM distribution against
    ground truth:

    - **max depth** — longest reply chain (root = the comment whose parent is
      the submission or otherwise outside the thread).
    - **mean branching** — mean number of direct replies among comments that
      received at least one reply.
    """)
    return


@app.cell
def _(Counter, np, pl):
    def tree_metrics(df: pl.DataFrame, group_keys: list[str], source: str) -> pl.DataFrame:
        """Per-thread max-depth and mean branching factor for one source."""
        rows = []
        for key, t in df.group_by(group_keys):
            parent = dict(zip(t["comment_id"].to_list(), t["parent_id"].to_list()))
            ids = set(parent)
            memo: dict[str, int] = {}

            def depth(n: str) -> int:
                if n in memo:
                    return memo[n]
                p = parent.get(n)
                memo[n] = 1 if (p is None or p not in parent) else 1 + depth(p)
                return memo[n]

            max_depth = max(depth(n) for n in parent)
            children = Counter(p for p in parent.values() if p in ids)
            branching = float(np.mean(list(children.values()))) if children else 0.0
            sid = key[0] if isinstance(key, tuple) else key
            rows.append({
                "source": source,
                "submission_id": sid,
                "max_depth": max_depth,
                "mean_branching": round(branching, 4),
                "n_comments": len(parent),
            })
        return pl.DataFrame(rows)

    return (tree_metrics,)


@app.cell
def _(gabm, gt, mo, pl, tree_metrics):
    # Per-thread tree metrics: one row per (model, thread) for GABM, per thread for GT.
    _parts = [tree_metrics(gt, ["submission_id"], "ground truth")]
    for _label in gabm["model"].unique().to_list():
        _g = gabm.filter(pl.col("model") == _label)
        _parts.append(tree_metrics(_g, ["submission_id", "rep"], _label))

    structure = pl.concat(_parts, how="diagonal_relaxed")

    structure_summary = (
        structure
        .group_by("source")
        .agg(
            pl.col("max_depth").mean().round(2).alias("mean_max_depth"),
            pl.col("max_depth").median().alias("median_max_depth"),
            pl.col("mean_branching").mean().round(3).alias("mean_branching"),
            pl.len().alias("n_threads"),
        )
        .sort("source")
    )

    mo.vstack([
        mo.md("### Reply-tree shape: GABM vs. ground truth"),
        mo.ui.table(structure_summary, selection=None),
    ])
    return (structure,)


@app.cell
def _(alt, mo, pl, structure):
    # Distribution of max depth per thread (proportion within each source).
    _depth = (
        structure
        .with_columns(pl.col("max_depth").clip(upper_bound=15).alias("depth_c"))
        .group_by(["source", "depth_c"])
        .agg(pl.len().alias("n"))
        .with_columns((pl.col("n") / pl.col("n").sum().over("source")).alias("prop"))
    )

    _chart = (
        alt.Chart(_depth.to_pandas())
        .mark_bar()
        .encode(
            x=alt.X("depth_c:O", title="max reply-tree depth (clipped at 15)"),
            y=alt.Y("prop:Q", title="proportion of threads"),
            color=alt.Color("source:N"),
            xOffset="source:N",
            tooltip=["source:N", "depth_c:O", "prop:Q", "n:Q"],
        )
        .properties(width=620, height=320, title="Max reply-tree depth distribution")
    )
    mo.ui.altair_chart(_chart)
    return


@app.cell
def _(SEED_N, mo):
    mo.md(
        rf"""
        # RQ2 — toxicity dynamics

        Outcome = mean toxicity of the **whole rest of the thread** (all comments
        after the seed, positions > {SEED_N}), measured identically on the GABM and on
        ground truth. We check three things:

        1. **Gradient** — does outcome toxicity rise across low → mid → high seed
           brackets (and does the GABM's `high/low` ratio match real data)?
        2. **Per-thread correspondence** — does the GABM track *which* threads turn
           more toxic (Spearman ρ, MAE between GABM and GT outcomes)?
        3. **Trajectory** — how does toxicity evolve by comment position?
        """
    )
    return


@app.cell
def _(SEED_N, brackets, gabm, gt, pl):
    def _outcomes(df, by_rep):
        win = df.filter(pl.col("position") > SEED_N)  # whole rest of the thread
        keys = ["submission_id", "rep"] if by_rep else ["submission_id"]
        return win.group_by(keys).agg(pl.col("toxicity").mean().alias("outcome"))

    # GABM per-thread outcome (averaged over reps), per model, with seed bracket.
    _g_parts = []
    for _label in gabm["model"].unique().to_list():
        _o = (
            _outcomes(gabm.filter(pl.col("model") == _label), by_rep=True)
            .group_by("submission_id").agg(pl.col("outcome").mean().alias("outcome"))
            .with_columns(pl.lit(_label).alias("source"))
        )
        _g_parts.append(_o)

    gt_outcome = _outcomes(gt, by_rep=False).with_columns(pl.lit("ground truth").alias("source"))

    outcomes = pl.concat([*_g_parts, gt_outcome], how="diagonal_relaxed").join(
        brackets.select("submission_id", "seed_bracket"), on="submission_id", how="left"
    )
    return gt_outcome, outcomes


@app.cell
def _(BRACKETS, alt, mo, outcomes, pl):
    gradient = (
        outcomes
        .group_by(["source", "seed_bracket"])
        .agg(pl.col("outcome").mean().alias("mean_outcome"), pl.len().alias("n_threads"))
        .sort(["source", "seed_bracket"])
    )

    # high/low ratio per source.
    _ratio_rows = []
    for _src in gradient["source"].unique().to_list():
        _d = gradient.filter(pl.col("source") == _src)
        _hi = _d.filter(pl.col("seed_bracket") == "high")["mean_outcome"]
        _lo = _d.filter(pl.col("seed_bracket") == "low")["mean_outcome"]
        _ratio = float(_hi[0] / _lo[0]) if (len(_hi) and len(_lo) and _lo[0]) else float("nan")
        _ratio_rows.append({"source": _src, "high/low ratio": round(_ratio, 2)})

    _bar = (
        alt.Chart(gradient.to_pandas())
        .mark_bar()
        .encode(
            x=alt.X("seed_bracket:N", sort=list(BRACKETS), title="seed toxicity bracket"),
            y=alt.Y("mean_outcome:Q", title="mean outcome toxicity (whole rest of thread)"),
            color="source:N",
            xOffset="source:N",
            tooltip=["source:N", "seed_bracket:N", "mean_outcome:Q", "n_threads:Q"],
        )
        .properties(width=520, height=340, title="Outcome toxicity by seed bracket")
    )

    mo.vstack([
        mo.ui.altair_chart(_bar),
        mo.md("### Contagion gradient (high/low seed ratio)"),
        mo.ui.table(pl.DataFrame(_ratio_rows), selection=None),
    ])
    return


@app.cell
def _(gt_outcome, mo, np, outcomes, pl):
    mo.md("## Per-thread correspondence: GABM vs. ground truth")

    from scipy import stats as _sp

    _gt = gt_outcome.select("submission_id", pl.col("outcome").alias("gt"))
    _rows = []
    for _src in outcomes["source"].unique().to_list():
        if _src == "ground truth":
            continue
        _per = (
            outcomes.filter(pl.col("source") == _src)
            .select("submission_id", pl.col("outcome").alias("gabm"))
            .join(_gt, on="submission_id", how="inner")
        )
        if len(_per) < 3:
            continue
        _rho, _p = _sp.spearmanr(_per["gabm"].to_numpy(), _per["gt"].to_numpy())
        _mae = float(np.mean(np.abs(_per["gabm"].to_numpy() - _per["gt"].to_numpy())))
        _rows.append({
            "model": _src,
            "n_threads": len(_per),
            "spearman_rho": round(_rho, 4),
            "spearman_p": f"{_p:.2e}",
            "MAE": round(_mae, 5),
            "mean_gabm": round(float(_per["gabm"].mean()), 5),
            "mean_gt": round(float(_per["gt"].mean()), 5),
        })

    mo.vstack([
        mo.md(
            "A positive, significant ρ means the GABM tracks *which* threads become "
            "more toxic; a large gap between `mean_gabm` and `mean_gt` is the "
            "magnitude suppression from model alignment."
        ),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def _(SEED_N, alt, gabm, gt, mo, pl):
    mo.md("## Toxicity trajectory by comment position")

    def _traj(df, source):
        return (
            df.filter(pl.col("position") > SEED_N)
            .group_by("position")
            .agg(pl.col("toxicity").mean().alias("mean_toxicity"), pl.len().alias("n"))
            .with_columns(pl.lit(source).alias("source"))
        )

    _parts = [_traj(gt, "ground truth")]
    for _label in gabm["model"].unique().to_list():
        _parts.append(_traj(gabm.filter(pl.col("model") == _label), _label))

    _trajectory = (
        pl.concat(_parts, how="diagonal_relaxed")
        .filter(pl.col("position") <= SEED_N + 15)
        .sort(["source", "position"])
    )

    _line = (
        alt.Chart(_trajectory.to_pandas())
        .mark_line(point=True)
        .encode(
            x=alt.X("position:Q", title="comment position in thread"),
            y=alt.Y("mean_toxicity:Q", title="mean toxicity", scale=alt.Scale(type="log")),
            color="source:N",
            tooltip=["source:N", "position:Q", "mean_toxicity:Q", "n:Q"],
        )
        .properties(width=640, height=360, title="Mean toxicity by comment position (post-seed)")
    )
    mo.ui.altair_chart(_line)
    return


if __name__ == "__main__":
    app.run()
