"""Evaluate the gabm runs against the real threads.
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

    # label -> scores.parquet (output of experiment.score_sim), missing runs are skipped.
    # v1 runs were uncapped; the shared MAX_POS window below makes all four comparable.
    RUNS = {
        "Mistral-Small-3.2-24B": RUNS_DIR / "mistral-small-3.2-24b_full" / "scores.parquet",
        "Qwen3.6-27B": RUNS_DIR / "qwen3.6-27b_full" / "scores.parquet",
        "Qwen2.5-7B (v1)": RUNS_DIR / "qwen_full" / "scores.parquet",
        "Mistral-Nemo-12B (v1)": RUNS_DIR / "nemo_full" / "scores.parquet",
    }
    SUBREDDIT = "whowouldwin"
    SEED_N = 3
    BRACKETS = ("low", "mid", "high")
    TOXIC = 0.5  # detoxify score above this = clearly toxic comment
    # the new runs cap simulation at 40 post-seed comments (--max-sim-length 40),
    # so sim AND ground truth are cut to the same window everywhere below
    MAX_POS = SEED_N + 40
    return (
        BRACKETS,
        Counter,
        MAX_POS,
        PROJECT_ROOT,
        RUNS,
        SEED_N,
        SUBREDDIT,
        TOXIC,
        alt,
        mo,
        np,
        pl,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # GABM vs real threads

    One run = one real thread: the real participants (personas from their
    pre-thread history) are replayed in their real order, the first N=3 comments
    stay verbatim as seed, everything after is generated.

    - **RQ1**: do simulated threads have the real reply-tree shape (depth, branching)?
    - **RQ2**: does toxicity propagate from the seed like in the real data?

    Mean toxicity sits near detoxify's floor, so next to means we report the
    share of clearly toxic comments (score > 0.5). That rate is what dominates
    the means anyway and is robust to floor noise. The observational baseline
    is in `analysis.py`.
    """)
    return


@app.cell
def _(MAX_POS, RUNS, mo, pl):
    _frames = []
    for _label, _path in RUNS.items():
        if _path.exists():
            _frames.append(pl.read_parquet(_path).with_columns(pl.lit(_label).alias("model")))

    gabm = pl.concat(_frames, how="diagonal_relaxed").filter(pl.col("position") <= MAX_POS)

    _missing = [l for l, p in RUNS.items() if not p.exists()]
    mo.md(
        f"Loaded **{len(gabm):,}** simulated comments from {gabm['model'].n_unique()} run(s): "
        f"{', '.join(gabm['model'].unique().sort().to_list())}."
        + (f" Missing (skipped): {', '.join(_missing)}." if _missing else "")
    )
    return (gabm,)


@app.cell
def _(MAX_POS, PROJECT_ROOT, SUBREDDIT, mo, pl):
    from experiment.data import load_scored_comments

    # roster has the canonical seed bracket per thread
    brackets = (
        pl.read_parquet(PROJECT_ROOT / "experiment" / f"roster_{SUBREDDIT}.parquet")
        .select("submission_id", "seed_bracket", "seed_toxicity")
    )

    # ground truth for all roster threads (not just the ones a sim survived on),
    # same position window as the sims
    gt = (
        load_scored_comments(SUBREDDIT)
        .filter(
            pl.col("submission_id").is_in(brackets["submission_id"].implode()),
            pl.col("position") <= MAX_POS,
        )
        .with_columns(pl.col("parent_id").str.replace(r"^t[13]_", "").alias("parent_id"))
        .select("submission_id", pl.col("id").alias("comment_id"), "parent_id", "toxicity", "position")
    )

    mo.md(f"Ground truth: **{len(gt):,}** real comments across {gt['submission_id'].n_unique():,} threads.")
    return brackets, gt


@app.cell
def _(mo):
    mo.md(r"""
    # RQ1 — reply-tree structure

    Per thread: **max depth** (longest reply chain) and **mean branching**
    (mean direct replies among comments that got any reply), GABM vs ground truth.
    """)
    return


@app.cell
def _(Counter, np, pl):
    def tree_metrics(df, group_keys, source):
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
    _parts = [tree_metrics(gt, ["submission_id"], "ground truth")]
    for _label in gabm["model"].unique().to_list():
        _parts.append(tree_metrics(gabm.filter(pl.col("model") == _label), ["submission_id", "rep"], _label))

    structure = pl.concat(_parts, how="diagonal_relaxed")

    _summary = (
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
        mo.md("### Reply-tree shape: GABM vs ground truth"),
        mo.ui.table(_summary, selection=None),
    ])
    return (structure,)


@app.cell
def _(alt, mo, pl, structure):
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

        Outcome per thread = the rest of the thread after the seed (positions > {SEED_N},
        within the shared window), as mean toxicity and as toxic-comment rate. Three checks:

        1. **Gradient** — does the outcome rise over low/mid/high seed brackets like in real data?
        2. **Per-thread correspondence** — does the GABM track *which* threads turn toxic?
        3. **Trajectory** — toxicity by comment position.
        """
    )
    return


@app.cell
def _(SEED_N, TOXIC, brackets, gabm, gt, pl):
    def _outcomes(df, by_rep):
        win = df.filter(pl.col("position") > SEED_N)
        keys = ["submission_id", "rep"] if by_rep else ["submission_id"]
        return win.group_by(keys).agg(
            pl.col("toxicity").mean().alias("outcome"),
            (pl.col("toxicity") > TOXIC).mean().alias("toxic_rate"),
        )

    # per-thread outcomes (gabm averaged over reps), tagged with source + bracket
    _parts = []
    for _label in gabm["model"].unique().to_list():
        _parts.append(
            _outcomes(gabm.filter(pl.col("model") == _label), by_rep=True)
            .group_by("submission_id")
            .agg(pl.col("outcome").mean(), pl.col("toxic_rate").mean())
            .with_columns(pl.lit(_label).alias("source"))
        )

    gt_outcome = _outcomes(gt, by_rep=False).with_columns(pl.lit("ground truth").alias("source"))

    outcomes = pl.concat([*_parts, gt_outcome], how="diagonal_relaxed").join(
        brackets.select("submission_id", "seed_bracket"), on="submission_id", how="left"
    )
    return gt_outcome, outcomes


@app.cell
def _(BRACKETS, TOXIC, alt, mo, outcomes, pl):
    gradient = (
        outcomes
        .group_by(["source", "seed_bracket"])
        .agg(
            pl.col("outcome").mean().alias("mean_toxicity"),
            pl.col("toxic_rate").mean().alias("toxic_rate"),
            pl.len().alias("n_threads"),
        )
        .sort(["source", "seed_bracket"])
    )

    # high/low ratio per source, for both metrics
    _rows = []
    for _src in gradient["source"].unique().to_list():
        _d = {r["seed_bracket"]: r for r in gradient.filter(pl.col("source") == _src).iter_rows(named=True)}
        if "low" not in _d or "high" not in _d:
            continue
        _rows.append({
            "source": _src,
            "high/low (mean)": round(_d["high"]["mean_toxicity"] / _d["low"]["mean_toxicity"], 2),
            "high/low (rate)": round(_d["high"]["toxic_rate"] / _d["low"]["toxic_rate"], 2)
            if _d["low"]["toxic_rate"] else None,
        })

    def _bar(field, title):
        return (
            alt.Chart(gradient.to_pandas())
            .mark_bar()
            .encode(
                x=alt.X("seed_bracket:N", sort=list(BRACKETS), title="seed toxicity bracket"),
                y=alt.Y(f"{field}:Q", title=title),
                color="source:N",
                xOffset="source:N",
                tooltip=["source:N", "seed_bracket:N", f"{field}:Q", "n_threads:Q"],
            )
            .properties(width=520, height=300)
        )

    mo.vstack([
        mo.ui.altair_chart(_bar("toxic_rate", f"share of comments with toxicity > {TOXIC}")),
        mo.ui.altair_chart(_bar("mean_toxicity", "mean outcome toxicity")),
        mo.md("### Contagion gradient (high/low seed ratio)"),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
        mo.ui.table(gradient, selection=None),
    ])
    return


@app.cell
def _(gt_outcome, mo, np, outcomes, pl):
    from scipy import stats as _sp

    # per-thread spearman on mean toxicity; toxic rates are too sparse per thread
    # for this (most sim threads have zero flagged comments)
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
        _rows.append({
            "model": _src,
            "n_threads": len(_per),
            "spearman_rho": round(float(_rho), 4),
            "spearman_p": f"{_p:.2e}",
            "MAE": round(float(np.mean(np.abs(_per["gabm"].to_numpy() - _per["gt"].to_numpy()))), 5),
            "mean_gabm": round(float(_per["gabm"].mean()), 5),
            "mean_gt": round(float(_per["gt"].mean()), 5),
        })

    mo.vstack([
        mo.md("## Per-thread correspondence: GABM vs ground truth"),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def _(SEED_N, alt, gabm, gt, mo, pl):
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
    mo.vstack([mo.md("## Toxicity trajectory by comment position"), mo.ui.altair_chart(_line)])
    return


@app.cell
def _(BRACKETS, SEED_N, brackets, gabm, gt, mo, pl):
    # completion check: a generation event is dropped after 3 failed parses, and a
    # thread stops early when a call errors out. if that happens more in high-toxicity
    # threads, the outcome is censored exactly where it matters — so compare how many
    # comments each model actually generated vs the real thread (same window).
    _expected = (
        gt.filter(pl.col("position") > SEED_N)
        .group_by("submission_id")
        .agg(pl.len().alias("expected"))
    )

    _rows = []
    for _label in gabm["model"].unique().to_list():
        _got = (
            gabm.filter(pl.col("model") == _label)
            .group_by("submission_id", "rep").agg(pl.len().alias("generated"))
            .group_by("submission_id").agg(pl.col("generated").mean())
        )
        # base = the full roster, so threads where the whole job failed count as 0
        _d = (
            brackets.select("submission_id", "seed_bracket")
            .join(_expected, on="submission_id", how="left")
            .join(_got, on="submission_id", how="left")
            .with_columns(pl.col("generated").fill_null(0.0))
        )
        for _b in BRACKETS:
            _x = _d.filter(pl.col("seed_bracket") == _b)
            _rows.append({
                "model": _label,
                "seed_bracket": _b,
                "completion": round(float(_x["generated"].sum() / _x["expected"].sum()), 3),
                "n_threads": len(_x),
            })

    mo.vstack([
        mo.md(
            "## Completion check\n"
            "Share of expected comments the model actually produced, per seed bracket. "
            "If completion drops in the high bracket, refusals/parse failures censor the "
            "toxic end and bias the gradient."
        ),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
