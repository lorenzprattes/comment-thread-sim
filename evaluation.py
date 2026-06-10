"""Evaluate the v2 GABM runs

Run with:  uv run marimo edit evaluation.py

writes figs to report/figures/
"""

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell
def config():
    import sys
    from collections import Counter
    from pathlib import Path

    import marimo as mo
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    PROJECT_ROOT = mo.notebook_dir() or Path.cwd()
    sys.path.insert(0, str(PROJECT_ROOT))
    FIG_DIR = PROJECT_ROOT / "report" / "figures"

    SUBREDDIT = "whowouldwin"
    SAMPLE = PROJECT_ROOT / "experiment" / f"roster_{SUBREDDIT}_v2.parquet"
    RUNS = {
        "Mistral-Small-3.2-24B": PROJECT_ROOT / "runs" / "experiment" / "mistral-small-3.2-24b_v2",
        "Qwen3.6-27B": PROJECT_ROOT / "runs" / "experiment" / "qwen3.6-27b_v2",
    }
    MODELS = list(RUNS)
    SOURCES = ["ground truth", *MODELS]

    SEED_N = 3 
    BRACKETS = ("low", "mid", "high")
    TOXIC = 0.5  # detoxify score above this classified as toxic
    MAX_POS = SEED_N + 40 
    TRAJ_MAX = SEED_N + 20 
    DEPTH_CLIP = 15

    SOURCE_COLOR = {"ground truth": "#e45756", MODELS[0]: "#4c78a8", MODELS[1]: "#f58518"}
    BRACKET_COLOR = {"low": "#54a24b", "mid": "#f58518", "high": "#e45756"}
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#666666",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 10,
    })

    def save_fig(fig, name):
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
        return fig

    return (
        BRACKETS,
        BRACKET_COLOR,
        Counter,
        DEPTH_CLIP,
        MAX_POS,
        MODELS,
        RUNS,
        SAMPLE,
        SEED_N,
        SOURCES,
        SOURCE_COLOR,
        SUBREDDIT,
        TOXIC,
        TRAJ_MAX,
        mo,
        np,
        pl,
        plt,
        save_fig,
    )


@app.cell
def data(MAX_POS, MODELS, RUNS, SAMPLE, SEED_N, SUBREDDIT, mo, pl):
    from experiment.data import load_scored_comments

    brackets = pl.read_parquet(SAMPLE).select("submission_id", "seed_bracket")

    _frames = []
    for _label, _dir in RUNS.items():
        _scores = _dir / "scores.parquet"
        if not _scores.exists():
            raise FileNotFoundError(f"missing run: {_scores}")
        _df = pl.read_parquet(_scores)
        if _df["rep"].n_unique() != 1:
            raise ValueError(f"{_label}: expected a single rep, got {_df['rep'].unique().to_list()}")
        _frames.append(_df.with_columns(pl.lit(_label).alias("model")))

    gabm = (
        pl.concat(_frames)
        .select("model", "submission_id", "comment_id", "parent_id",
                pl.col("position").cast(pl.Int64), "toxicity")
        .join(brackets, on="submission_id", how="left")
    )
    if gabm["seed_bracket"].null_count():
        raise ValueError("simulated thread missing from the sample")

    _gt = (
        load_scored_comments(SUBREDDIT)
        .filter(
            pl.col("submission_id").is_in(brackets["submission_id"].implode()),
            pl.col("position") <= MAX_POS,
        )
        .select(
            "submission_id",
            pl.col("id").alias("comment_id"),
            pl.col("parent_id").str.replace(r"^t[13]_", ""),
            pl.col("position").cast(pl.Int64),
            "toxicity",
        )
        .join(brackets, on="submission_id", how="left")
    )
    _seed = _gt.filter(pl.col("position") <= SEED_N)

    # full threads per source: the 3 real seed comments plus everything after them
    threads = pl.concat([
        _gt.with_columns(pl.lit("ground truth").alias("source")),
        *(
            pl.concat([_seed, gabm.filter(pl.col("model") == _m).drop("model")])
            .with_columns(pl.lit(_m).alias("source"))
            for _m in MODELS
        ),
    ])

    mo.md(
        f"**{len(gabm):,}** simulated comments ({gabm['model'].n_unique()} models) vs "
        f"**{len(_gt):,}** real comments across {_gt['submission_id'].n_unique():,} threads "
        f"({len(_seed):,} of them seed). Deleted accounts and bots are dropped before "
        f"numbering, so each model covers every real post-seed comment in the window."
    )
    return (threads,)


@app.cell
def rq1(Counter, mo, np, pl, threads):
    def _tree_metrics(df):
        rows = []
        for (src, sid), t in df.group_by("source", "submission_id"):
            parent = dict(zip(t["comment_id"].to_list(), t["parent_id"].to_list()))
            depth = {}
            for node in parent:
                chain = []
                while node in parent and node not in depth:
                    chain.append(node)
                    node = parent[node]
                base = depth.get(node, 0)
                for i, c in enumerate(reversed(chain), start=1):
                    depth[c] = base + i

            children = Counter(p for p in parent.values() if p in parent)
            rows.append({
                "source": src,
                "submission_id": sid,
                "max_depth": max(depth.values()),
                "branching": float(np.mean(list(children.values()))) if children else 0.0,
            })
        return pl.DataFrame(rows)

    structure = _tree_metrics(threads)

    structure_summary = (
        structure.group_by("source", maintain_order=True)
        .agg(
            pl.col("max_depth").mean().round(2).alias("mean_max_depth"),
            pl.col("max_depth").median().alias("median_max_depth"),
            pl.col("branching").mean().round(3).alias("mean_branching"),
            pl.len().alias("n_threads"),
        )
    )
    mo.ui.table(structure_summary, selection=None)
    return (structure,)


@app.cell
def rq1_wilcoxon(MODELS, mo, pl, structure):
    from scipy.stats import wilcoxon

    # the design is paired: every simulated thread replays exactly one real thread,
    # so we test the per-thread (sim - real) differences rather than pooled distributions
    _gt = structure.filter(pl.col("source") == "ground truth").select(
        "submission_id",
        pl.col("max_depth").alias("gt_depth"),
        pl.col("branching").alias("gt_branching"),
    )
    wilcoxon_rows = []
    for _m in MODELS:
        _d = structure.filter(pl.col("source") == _m).join(_gt, on="submission_id", how="inner")
        for _metric, _gt_col in (("max_depth", "gt_depth"), ("branching", "gt_branching")):
            _res = wilcoxon(_d[_metric].to_numpy(), _d[_gt_col].to_numpy())
            wilcoxon_rows.append({
                "model": _m,
                "metric": _metric,
                "n": len(_d),
                "median_diff": float((_d[_metric] - _d[_gt_col]).median()),
                "W": float(_res.statistic),
                "p": f"{_res.pvalue:.2e}",
            })
    wilcoxon_structure = pl.DataFrame(wilcoxon_rows)
    mo.vstack([
        mo.md("### Wilcoxon signed-rank: per-thread structure, model vs ground truth (paired)"),
        mo.ui.table(wilcoxon_structure, selection=None),
    ])
    return


@app.cell
def fig_depth(
    DEPTH_CLIP,
    SOURCES,
    SOURCE_COLOR,
    mo,
    np,
    pl,
    plt,
    save_fig,
    structure,
):
    _depths = list(range(1, DEPTH_CLIP + 1))
    _clipped = structure.with_columns(pl.col("max_depth").clip(upper_bound=DEPTH_CLIP))

    _fig, _ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    _x = np.arange(len(_depths))
    _w = 0.8 / len(SOURCES)
    for _i, _src in enumerate(SOURCES):
        _counts = _clipped.filter(pl.col("source") == _src)["max_depth"].value_counts()
        _lookup = dict(zip(_counts["max_depth"].to_list(), _counts["count"].to_list()))
        _total = sum(_lookup.values())
        _vals = [_lookup.get(d, 0) / _total for d in _depths]
        _ax.bar(_x + (_i - 1) * _w, _vals, _w, label=_src, color=SOURCE_COLOR[_src])
    _ax.set_xticks(_x, _depths)
    _ax.grid(axis="x", visible=False)
    _ax.set_xlabel(f"max reply-tree depth (clipped at {DEPTH_CLIP})")
    _ax.set_ylabel("proportion of threads")
    _ax.set_title("Max reply-tree depth distribution")
    _ax.legend()
    mo.vstack([mo.md("Depth and branching count the seed comments, for real and simulated threads."),
               save_fig(_fig, "reply-tree-depth")])
    return


@app.cell
def rq2_outcomes(SEED_N, TOXIC, pl, threads):
    outcomes = (
        threads.filter(pl.col("position") > SEED_N)
        .group_by("source", "submission_id", "seed_bracket")
        .agg(
            pl.col("toxicity").mean().alias("mean_tox"),
            (pl.col("toxicity") > TOXIC).mean().alias("toxic_rate"),
        )
    )
    return (outcomes,)


@app.cell
def gradient(BRACKETS, mo, outcomes, pl):
    gradient_table = (
        outcomes.group_by("source", "seed_bracket")
        .agg(
            pl.col("toxic_rate").mean().alias("toxic_rate"),
            pl.col("mean_tox").mean().alias("mean_toxicity"),
            pl.len().alias("n_threads"),
        )
        .sort("source", pl.col("seed_bracket").cast(pl.Enum(BRACKETS)))
    )

    _ratios = (
        gradient_table.pivot(on="seed_bracket", index="source", values=["toxic_rate", "mean_toxicity"])
        .select(
            "source",
            (pl.col("toxic_rate_high") / pl.col("toxic_rate_low")).round(2).alias("high/low (rate)"),
            (pl.col("mean_toxicity_high") / pl.col("mean_toxicity_low")).round(2).alias("high/low (mean)"),
        )
    )

    mo.vstack([
        mo.md("### Post-seed toxicity by seed bracket"),
        mo.ui.table(gradient_table.with_columns(pl.col("toxic_rate", "mean_toxicity").round(4)), selection=None),
        mo.ui.table(_ratios, selection=None),
    ])
    return (gradient_table,)


@app.cell
def figs_gradient(
    BRACKETS,
    SOURCES,
    SOURCE_COLOR,
    TOXIC,
    gradient_table,
    mo,
    np,
    pl,
    plt,
    save_fig,
):
    def _bars(field, ylabel, title, as_pct, name):
        _fig, _ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
        _x = np.arange(len(BRACKETS))
        _w = 0.8 / len(SOURCES)
        for _i, _src in enumerate(SOURCES):
            _g = gradient_table.filter(pl.col("source") == _src)
            _lookup = dict(zip(_g["seed_bracket"].to_list(), _g[field].to_list()))
            _ax.bar(_x + (_i - 1) * _w, [_lookup[b] for b in BRACKETS], _w,
                    label=_src, color=SOURCE_COLOR[_src])
        if as_pct:
            _ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1.0))
        _ax.set_xticks(_x, BRACKETS)
        _ax.grid(axis="x", visible=False)
        _ax.set_xlabel("seed toxicity bracket")
        _ax.set_ylabel(ylabel)
        _ax.set_title(title)
        _ax.legend(loc="upper left")
        return save_fig(_fig, name)

    mo.vstack([
        _bars("toxic_rate", f"share of comments with toxicity > {TOXIC}",
              "Toxic rate by seed bracket", True, "share-of-toxic-comments"),
        _bars("mean_toxicity", "mean outcome toxicity",
              "Mean toxicity by seed bracket", False, "mean-toxicity-comments"),
    ])
    return


@app.cell
def spearman(BRACKETS, MODELS, mo, outcomes, pl):
    from scipy.stats import spearmanr

    # spearman on per-thread mean toxicity. the pooled rho also picks up the bracket gradient itself, within-bracket shows what is left beyond that
    _gt = outcomes.filter(pl.col("source") == "ground truth").select(
        "submission_id", "seed_bracket", pl.col("mean_tox").alias("real")
    )
    _rows = []
    for _m in MODELS:
        _per = (
            outcomes.filter(pl.col("source") == _m)
            .select("submission_id", pl.col("mean_tox").alias("sim"))
            .join(_gt, on="submission_id", how="inner")
        )
        for _scope in ("pooled", *BRACKETS):
            _d = _per if _scope == "pooled" else _per.filter(pl.col("seed_bracket") == _scope)
            _res = spearmanr(_d["sim"].to_numpy(), _d["real"].to_numpy())  # type: ignore[attr-defined]
            _rows.append({"model": _m, "scope": _scope, "n": len(_d),
                          "rho": round(float(_res.statistic), 3), "p": f"{_res.pvalue:.1e}"})  # type: ignore[attr-defined]

    mo.vstack([
        mo.md("### Per-thread correspondence (Spearman, mean post-seed toxicity)"),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def figs_trajectory(
    BRACKETS,
    BRACKET_COLOR,
    SEED_N,
    SOURCES,
    TRAJ_MAX,
    mo,
    pl,
    plt,
    save_fig,
    threads,
):
    _traj = (
        threads.filter(pl.col("position").is_between(SEED_N + 1, TRAJ_MAX))
        .group_by("source", "position", "seed_bracket")
        .agg(pl.col("toxicity").mean().alias("mean_tox"))
        .sort("position")
    )

    _fig2, _axes = plt.subplots(1, len(SOURCES), figsize=(10.5, 3.8),
                                sharey=True, constrained_layout=True)
    for _ax, _src in zip(_axes, SOURCES):
        _t = _traj.filter(pl.col("source") == _src)
        for _b in BRACKETS:
            _tb = _t.filter(pl.col("seed_bracket") == _b)
            _ax.plot(_tb["position"], _tb["mean_tox"], marker="o", markersize=3.5,
                     color=BRACKET_COLOR[_b], label=_b)
        _ax.set_yscale("log")
        _ax.set_title(_src, fontsize=11, fontweight="normal")
        _ax.set_xlabel("comment position")
    _axes[0].set_ylabel("mean toxicity (log)")
    _axes[-1].legend(title="seed bracket")
    _fig2.suptitle("Toxicity trajectory by seed bracket, per source", fontweight="bold")

    mo.vstack([
               save_fig(_fig2, "rq2_trajectory_by_bracket")])
    return


@app.cell
def completion(BRACKETS, RUNS, mo, pl):
    # dropped or early-stopped generations would cut off the toxic end and bias the gradient. thread_stats has the counts per thread
    completion_table = (
        pl.concat([
            pl.read_parquet(_dir / "thread_stats.parquet").with_columns(pl.lit(_label).alias("model"))
            for _label, _dir in RUNS.items()
        ])
        .group_by("model", "seed_bracket")
        .agg(
            (pl.col("generated").sum() / pl.col("events").sum()).round(4).alias("completion"),
            pl.col("dropped").sum().alias("dropped"),
            pl.col("truncated_at_event").is_not_null().sum().alias("truncated_threads"),
            pl.len().alias("n_threads"),
        )
        .sort("model", pl.col("seed_bracket").cast(pl.Enum(BRACKETS)))
    )
    mo.vstack([
        mo.md("### Completion check"),
        mo.ui.table(completion_table, selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
