"""Observational baseline for the 2022 Reddit slice of r/whowouldwin.

Run with:  uv run marimo edit analysis.py
"""

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl

    PROJECT_ROOT = mo.notebook_dir() or Path.cwd()
    DATA_DIR = PROJECT_ROOT / "data" / "parquet"
    SCORES_DIR = DATA_DIR / "scores"
    SUB = "whowouldwin"
    return DATA_DIR, SCORES_DIR, SUB, alt, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # r/whowouldwin 2022 — observational baseline

    Slice `2022-01-01 <= created_utc < 2023-01-01`. Question: **do toxic seed
    comments precede toxic threads?** This is the effect the GABM experiment
    (`rq_evaluation.py`) is asked to reproduce.
    """)
    return


@app.cell
def _(DATA_DIR, SCORES_DIR, SUB, mo, pl):
    obs_comments = pl.read_parquet(DATA_DIR / SUB / "comments.parquet").join(
        pl.read_parquet(SCORES_DIR / SUB / "comments.parquet").select("id", "toxicity"),
        on="id",
        how="inner",
    )
    mo.md(
        f"**{len(obs_comments):,}** scored comments across "
        f"**{obs_comments['submission_id'].n_unique():,}** threads, "
        f"**{obs_comments['author'].n_unique():,}** distinct authors."
    )
    return (obs_comments,)


@app.cell
def _(mo, obs_comments, pl):
    # time-ordered 1-based position per thread; keep threads long enough to split
    obs_threads = (
        obs_comments.sort("created_utc")
        .with_columns(pl.col("id").cum_count().over("submission_id").alias("comment_position"))
        .filter(pl.len().over("submission_id") >= 5)
    )
    mo.md(
        f"**{obs_threads['submission_id'].n_unique():,}** threads with ≥ 5 comments "
        f"({len(obs_threads):,} comments)."
    )
    return (obs_threads,)


@app.cell
def _(mo):
    # N matches the GABM experiment's seed length (3); slide to explore sensitivity.
    obs_seed_n = mo.ui.slider(1, 10, value=3, label="Number of seed comments (N)")
    obs_seed_n
    return (obs_seed_n,)


@app.cell
def _(mo, np, obs_seed_n, obs_threads, pl):
    _n = obs_seed_n.value

    # per thread: mean seed (first N) vs mean rest toxicity + toxic-comment rate
    obs_thread_tox = (
        obs_threads.filter(pl.col("comment_position") <= _n)
        .group_by("submission_id")
        .agg(pl.col("toxicity").mean().alias("seed_toxicity"))
        .join(
            obs_threads.filter(pl.col("comment_position") > _n)
            .group_by("submission_id")
            .agg(
                pl.col("toxicity").mean().alias("rest_toxicity"),
                # share of clearly toxic comments — robust near detoxify's floor
                (pl.col("toxicity") > 0.5).mean().alias("rest_toxic_rate"),
            ),
            on="submission_id",
            how="inner",
        )
    )

    _terciles = np.percentile(obs_thread_tox["seed_toxicity"].to_numpy(), [33.3, 66.6])
    obs_thread_tox = obs_thread_tox.with_columns(
        pl.when(pl.col("seed_toxicity") <= _terciles[0]).then(pl.lit("low"))
        .when(pl.col("seed_toxicity") <= _terciles[1]).then(pl.lit("mid"))
        .otherwise(pl.lit("high"))
        .alias("seed_bracket")
    )

    obs_bracket_stats = (
        obs_thread_tox.group_by("seed_bracket")
        .agg(
            pl.col("seed_toxicity").mean().alias("mean_seed_toxicity"),
            pl.col("rest_toxicity").mean().alias("mean_rest_toxicity"),
            pl.col("rest_toxic_rate").mean().alias("mean_rest_toxic_rate"),
            pl.len().alias("n_threads"),
        )
        .sort("seed_bracket")
    )

    mo.vstack([
        mo.md(f"## Seed toxicity vs. subsequent toxicity (seed N = {_n})"),
        mo.ui.table(obs_bracket_stats, selection=None),
    ])
    return obs_bracket_stats, obs_thread_tox


@app.cell
def _(alt, mo, obs_bracket_stats, obs_seed_n):
    _bar = (
        alt.Chart(obs_bracket_stats.to_pandas())
        .mark_bar()
        .encode(
            x=alt.X("seed_bracket:N", sort=["low", "mid", "high"], title="Seed toxicity bracket"),
            y=alt.Y("mean_rest_toxicity:Q", title="Mean subsequent toxicity"),
            tooltip=["seed_bracket:N", "mean_rest_toxicity:Q", "mean_rest_toxic_rate:Q", "n_threads:Q"],
        )
        .properties(width=400, height=300, title=f"Subsequent toxicity by seed bracket (N={obs_seed_n.value})")
    )
    mo.ui.altair_chart(_bar)
    return


@app.cell
def _(mo, obs_thread_tox, pl):
    from scipy import stats as _sp

    _r = _sp.spearmanr(
        obs_thread_tox["seed_toxicity"].to_numpy(), obs_thread_tox["rest_toxicity"].to_numpy()
    )
    _low = obs_thread_tox.filter(pl.col("seed_bracket") == "low")
    _high = obs_thread_tox.filter(pl.col("seed_bracket") == "high")

    mo.vstack([
        mo.md("## Statistical tests"),
        mo.ui.table(
            pl.DataFrame([{
                "n_threads": len(obs_thread_tox),
                "spearman_rho": round(float(_r.statistic), 4),
                "spearman_p": f"{_r.pvalue:.2e}",
                "high/low ratio (mean)": round(
                    float(_high["rest_toxicity"].mean() / _low["rest_toxicity"].mean()), 2
                ),
                "high/low ratio (toxic rate)": round(
                    float(_high["rest_toxic_rate"].mean() / _low["rest_toxic_rate"].mean()), 2
                ),
            }]),
            selection=None,
        ),
    ])
    return


@app.cell
def _(alt, mo, obs_threads, pl):
    _traj = (
        obs_threads.filter(pl.col("comment_position") <= 30)
        .group_by("comment_position")
        .agg(pl.col("toxicity").mean().alias("mean_toxicity"), pl.len().alias("n_comments"))
        .sort("comment_position")
    )
    _line = (
        alt.Chart(_traj.to_pandas())
        .mark_line(point=True)
        .encode(
            x=alt.X("comment_position:Q", title="Comment position in thread"),
            y=alt.Y("mean_toxicity:Q", title="Mean toxicity"),
            tooltip=["comment_position:Q", "mean_toxicity:Q", "n_comments:Q"],
        )
        .properties(width=600, height=350, title="Mean toxicity by comment position")
    )
    mo.vstack([mo.md("## Toxicity trajectory over comment position"), mo.ui.altair_chart(_line)])
    return


@app.cell
def _(SCORES_DIR, SUB, mo, np, obs_thread_tox, pl):
    # Confound check: a toxic submission may cause BOTH toxic seeds and toxic
    # later comments. Control for the submission's own toxicity (title + selftext).
    from scipy import stats as _sp

    def _partial_spearman(x, y, z):
        """Spearman partial correlation of x,y controlling for z (rank-based)."""
        rx, ry, rz = (np.argsort(np.argsort(v)).astype(float) for v in (x, y, z))
        r_xy = np.corrcoef(rx, ry)[0, 1]
        r_xz = np.corrcoef(rx, rz)[0, 1]
        r_yz = np.corrcoef(ry, rz)[0, 1]
        return (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz**2) * (1 - r_yz**2))

    obs_ctrl = obs_thread_tox.join(
        pl.read_parquet(SCORES_DIR / SUB / "submissions.parquet").select(
            pl.col("id").alias("submission_id"), pl.col("toxicity").alias("submission_toxicity")
        ),
        on="submission_id",
        how="inner",
    )

    _seed = obs_ctrl["seed_toxicity"].to_numpy()
    _rest = obs_ctrl["rest_toxicity"].to_numpy()
    _subm = obs_ctrl["submission_toxicity"].to_numpy()

    mo.vstack([
        mo.md(
            "## Partial correlation: seed → rest, controlling for submission\n"
            "If the partial ρ stays close to the raw ρ, the seed effect is **not** "
            "explained away by submission toxicity."
        ),
        mo.ui.table(
            pl.DataFrame([{
                "n_threads": len(obs_ctrl),
                "rho(seed, rest) raw": round(float(_sp.spearmanr(_seed, _rest).statistic), 4),
                "rho(subm, seed)": round(float(_sp.spearmanr(_subm, _seed).statistic), 4),
                "rho(subm, rest)": round(float(_sp.spearmanr(_subm, _rest).statistic), 4),
                "rho(seed, rest | subm) PARTIAL": round(float(_partial_spearman(_seed, _rest, _subm)), 4),
            }]),
            selection=None,
        ),
    ])
    return (obs_ctrl,)


@app.cell
def _(mo, np, obs_ctrl, pl):
    # Same check, stratified: within a submission-toxicity tercile the submission
    # toxicity is roughly constant — a surviving seed effect is not its artifact.
    from scipy import stats as _sp

    _terc = np.percentile(obs_ctrl["submission_toxicity"].to_numpy(), [33.3, 66.6])
    _d = obs_ctrl.with_columns(
        pl.when(pl.col("submission_toxicity") <= _terc[0]).then(pl.lit("low"))
        .when(pl.col("submission_toxicity") <= _terc[1]).then(pl.lit("mid"))
        .otherwise(pl.lit("high"))
        .alias("subm_bracket")
    )

    _rows = []
    for _bracket in ("low", "mid", "high"):
        _s = _d.filter(pl.col("subm_bracket") == _bracket)
        if len(_s) < 30:
            continue
        _r = _sp.spearmanr(_s["seed_toxicity"].to_numpy(), _s["rest_toxicity"].to_numpy())
        _seed_terc = np.percentile(_s["seed_toxicity"].to_numpy(), [33.3, 66.6])
        _low = float(_s.filter(pl.col("seed_toxicity") <= _seed_terc[0])["rest_toxicity"].mean())
        _high = float(_s.filter(pl.col("seed_toxicity") > _seed_terc[1])["rest_toxicity"].mean())
        _rows.append({
            "subm_bracket": _bracket,
            "n_threads": len(_s),
            "spearman_rho": round(float(_r.statistic), 4),
            "spearman_p": f"{_r.pvalue:.2e}",
            "rest_tox_low_seed": round(float(_low), 5),
            "rest_tox_high_seed": round(float(_high), 5),
            "ratio": round(float(_high / _low), 2),
        })

    mo.vstack([
        mo.md("## Stratified: seed effect within submission-toxicity strata"),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def _(alt, mo, obs_thread_tox, obs_threads, pl):
    _traj = (
        obs_threads.join(obs_thread_tox.select("submission_id", "seed_bracket"), on="submission_id", how="inner")
        .filter(pl.col("comment_position") <= 30)
        .group_by(["comment_position", "seed_bracket"])
        .agg(pl.col("toxicity").mean().alias("mean_toxicity"), pl.len().alias("n_comments"))
        .sort(["seed_bracket", "comment_position"])
    )
    _line = (
        alt.Chart(_traj.to_pandas())
        .mark_line(point=True)
        .encode(
            x=alt.X("comment_position:Q", title="Comment position"),
            y=alt.Y("mean_toxicity:Q", title="Mean toxicity"),
            color=alt.Color("seed_bracket:N", sort=["low", "mid", "high"]),
            tooltip=["comment_position:Q", "mean_toxicity:Q", "seed_bracket:N", "n_comments:Q"],
        )
        .properties(width=600, height=350)
    )
    mo.vstack([mo.md("## Toxicity trajectory split by seed bracket"), mo.ui.altair_chart(_line)])
    return


if __name__ == "__main__":
    app.run()
