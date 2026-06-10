"""General analysis / data overview for the 2022 Reddit slice of whowouldwin.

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
    SUBREDDITS = ("whowouldwin",)
    return DATA_DIR, SCORES_DIR, SUBREDDITS, alt, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # r/whowouldwin 2022 — overview

    Slice of `r/whowouldwin` pulled from
    `2022-01-01 <= created_utc < 2023-01-01`.
    """)
    return


@app.cell
def _(DATA_DIR, SUBREDDITS, pl):
    submissions = pl.concat(
        pl.read_parquet(DATA_DIR / sub / "submissions.parquet") for sub in SUBREDDITS
    )
    comments = pl.concat(
        pl.read_parquet(DATA_DIR / sub / "comments.parquet") for sub in SUBREDDITS
    )
    return comments, submissions


@app.cell
def _(comments, mo, pl, submissions):
    def _agg(df, label):
        return df.group_by("subreddit").agg(
            pl.len().alias(f"{label}_rows"),
            pl.col("author").n_unique().alias(f"{label}_distinct_authors"),
            pl.col("created_utc").min().alias(f"{label}_first"),
            pl.col("created_utc").max().alias(f"{label}_last"),
        )

    _overview = (
        _agg(submissions, "subs")
        .join(_agg(comments, "cmt"), on="subreddit", how="full", coalesce=True)
        .sort("subreddit")
    )
    mo.vstack([mo.md("## Subreddit summary"), mo.ui.table(_overview, selection=None)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    # Observational baseline: do toxic seeds precede toxic threads?
    """)
    return


@app.cell
def _(DATA_DIR, SCORES_DIR, SUBREDDITS, mo, pl):
    # Comments joined with their toxicity scores.
    _dfs = []
    for _sub in SUBREDDITS:
        _scores_path = SCORES_DIR / _sub / "comments.parquet"
        if not _scores_path.exists():
            mo.md(f"**Warning**: No scores for {_sub} yet — skipping.")
            continue
        _comments = pl.read_parquet(DATA_DIR / _sub / "comments.parquet")
        _scores = pl.read_parquet(_scores_path)
        _dfs.append(_comments.join(_scores.select("id", "toxicity"), on="id", how="inner"))

    obs_comments = pl.concat(_dfs)
    mo.md(f"Loaded **{len(obs_comments):,}** scored comments across {len(_dfs)} subreddits.")
    return (obs_comments,)


@app.cell
def _(mo, obs_comments, pl):
    mo.md("## Building thread structure")

    # Order comments within each thread by time -> 1-based position.
    obs_threads = (
        obs_comments
        .sort("created_utc")
        .with_columns(pl.col("id").cum_count().over("submission_id").alias("comment_position"))
    )

    # Keep threads long enough for a meaningful seed/rest split.
    _sizes = obs_threads.group_by("submission_id").agg(pl.len().alias("thread_len"))
    obs_min_thread_len = 5
    _valid = _sizes.filter(pl.col("thread_len") >= obs_min_thread_len)
    obs_threads = obs_threads.join(_valid.select("submission_id", "thread_len"), on="submission_id", how="inner")

    mo.md(f"""
    - Total threads with >= {obs_min_thread_len} comments: **{_valid.shape[0]:,}**
    - Total comments in those threads: **{len(obs_threads):,}**
    - Median thread length: **{_valid['thread_len'].median():.0f}**
    """)
    return (obs_threads,)


@app.cell
def _(mo):
    # N matches the GABM experiment's seed length (3); slide to explore sensitivity.
    obs_seed_n = mo.ui.slider(1, 10, value=3, label="Number of seed comments (N)")
    obs_seed_n
    return (obs_seed_n,)


@app.cell
def _(mo, np, obs_seed_n, obs_threads, pl):
    mo.md(f"## Seed toxicity vs. subsequent toxicity (seed N = {obs_seed_n.value})")

    _n = obs_seed_n.value

    # Mean seed (first N) and mean subsequent (rest) toxicity per thread.
    _seed_tox = (
        obs_threads.filter(pl.col("comment_position") <= _n)
        .group_by("submission_id")
        .agg(pl.col("toxicity").mean().alias("seed_toxicity"))
    )
    _rest_tox = (
        obs_threads.filter(pl.col("comment_position") > _n)
        .group_by("submission_id")
        .agg(
            pl.col("toxicity").mean().alias("rest_toxicity"),
            # share of clearly toxic comments — robust near detoxify's floor
            (pl.col("toxicity") > 0.5).mean().alias("rest_toxic_rate"),
            pl.len().alias("rest_count"),
        )
    )

    obs_thread_tox = _seed_tox.join(_rest_tox, on="submission_id", how="inner")

    _sub_map = obs_threads.select("submission_id", "subreddit").unique(subset=["submission_id"])
    obs_thread_tox = obs_thread_tox.join(_sub_map, on="submission_id", how="left")

    # Bin seed toxicity into terciles (low / mid / high).
    _terciles = np.percentile(obs_thread_tox["seed_toxicity"].to_numpy(), [33.3, 66.6])
    obs_thread_tox = obs_thread_tox.with_columns(
        pl.when(pl.col("seed_toxicity") <= _terciles[0]).then(pl.lit("low"))
        .when(pl.col("seed_toxicity") <= _terciles[1]).then(pl.lit("mid"))
        .otherwise(pl.lit("high"))
        .alias("seed_bracket")
    )

    obs_bracket_stats = (
        obs_thread_tox
        .group_by(["seed_bracket", "subreddit"])
        .agg(
            pl.col("rest_toxicity").mean().alias("mean_rest_toxicity"),
            pl.col("rest_toxicity").median().alias("median_rest_toxicity"),
            pl.col("rest_toxic_rate").mean().alias("mean_rest_toxic_rate"),
            pl.col("seed_toxicity").mean().alias("mean_seed_toxicity"),
            pl.len().alias("n_threads"),
        )
        .sort(["subreddit", "seed_bracket"])
    )

    mo.vstack([
        mo.md("### Mean subsequent toxicity by seed bracket"),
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
            color=alt.Color("subreddit:N"),
            xOffset="subreddit:N",
            tooltip=["seed_bracket:N", "subreddit:N", "mean_rest_toxicity:Q", "n_threads:Q"],
        )
        .properties(width=400, height=300, title=f"Subsequent toxicity by seed bracket (N={obs_seed_n.value})")
    )
    mo.ui.altair_chart(_bar)
    return


@app.cell
def _(mo, np, obs_thread_tox, pl):
    mo.md("## Statistical tests")

    from scipy import stats as _sp_stats

    _results = []
    for _sub in obs_thread_tox["subreddit"].unique().to_list():
        _d = obs_thread_tox.filter(pl.col("subreddit") == _sub)
        _seed = _d["seed_toxicity"].to_numpy()
        _rest = _d["rest_toxicity"].to_numpy()

        _rho, _p_spearman = _sp_stats.spearmanr(_seed, _rest)

        _low = _d.filter(pl.col("seed_bracket") == "low")["rest_toxicity"].to_numpy()
        _high = _d.filter(pl.col("seed_bracket") == "high")["rest_toxicity"].to_numpy()
        _low_rate = _d.filter(pl.col("seed_bracket") == "low")["rest_toxic_rate"].to_numpy()
        _high_rate = _d.filter(pl.col("seed_bracket") == "high")["rest_toxic_rate"].to_numpy()

        _results.append({
            "subreddit": _sub,
            "spearman_rho": round(float(_rho), 4),
            "spearman_p": f"{_p_spearman:.2e}",
            "n_threads": len(_d),
            "mean_tox_low_bracket": round(float(np.mean(_low)), 5),
            "mean_tox_high_bracket": round(float(np.mean(_high)), 5),
            "high/low_ratio": round(float(np.mean(_high) / np.mean(_low)), 2),
            "high/low_toxic_rate_ratio": round(float(np.mean(_high_rate) / np.mean(_low_rate)), 2),
        })

    mo.vstack([
        mo.md("### Spearman: seed toxicity vs. subsequent toxicity (+ high/low bracket ratio)"),
        mo.ui.table(pl.DataFrame(_results), selection=None),
    ])
    return


@app.cell
def _(alt, mo, obs_threads, pl):
    mo.md("## Toxicity trajectory over comment position")

    _trajectory = (
        obs_threads
        .filter(pl.col("comment_position") <= 30)
        .group_by(["comment_position", "subreddit"])
        .agg(pl.col("toxicity").mean().alias("mean_toxicity"), pl.len().alias("n_comments"))
        .sort(["subreddit", "comment_position"])
    )

    _line = (
        alt.Chart(_trajectory.to_pandas())
        .mark_line(point=True)
        .encode(
            x=alt.X("comment_position:Q", title="Comment position in thread"),
            y=alt.Y("mean_toxicity:Q", title="Mean toxicity"),
            color="subreddit:N",
            tooltip=["comment_position:Q", "mean_toxicity:Q", "n_comments:Q", "subreddit:N"],
        )
        .properties(width=600, height=350, title="Mean toxicity by comment position (all threads)")
    )
    mo.ui.altair_chart(_line)
    return


@app.cell
def _(SCORES_DIR, SUBREDDITS, mo, pl):
    mo.md(
        r"""
        # Controlling for submission toxicity

        The seed→rest correlation could be confounded: a toxic submission may cause
        *both* toxic seed comments and toxic later comments. Here we control for the
        submission's own toxicity (scored on **title + selftext**).
        """
    )

    _dfs = []
    for _sub in SUBREDDITS:
        _p = SCORES_DIR / _sub / "submissions.parquet"
        if _p.exists():
            _dfs.append(pl.read_parquet(_p).select("id", pl.col("toxicity").alias("submission_toxicity")))
    obs_submission_tox = pl.concat(_dfs) if _dfs else None
    if obs_submission_tox is None:
        mo.md("**No submission toxicity scores yet — run `scripts/score_toxicity.py` first.**")
    return (obs_submission_tox,)


@app.cell
def _(mo, np, obs_submission_tox, obs_thread_tox, pl):
    mo.md("## Partial correlation: seed → rest, controlling for submission")

    from scipy import stats as _sp

    def _partial_spearman(x, y, z):
        """Spearman partial correlation of x,y controlling for z (rank-based)."""
        rx, ry, rz = (np.argsort(np.argsort(v)).astype(float) for v in (x, y, z))
        r_xy = np.corrcoef(rx, ry)[0, 1]
        r_xz = np.corrcoef(rx, rz)[0, 1]
        r_yz = np.corrcoef(ry, rz)[0, 1]
        return (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz**2) * (1 - r_yz**2))

    obs_ctrl = obs_thread_tox.join(
        obs_submission_tox.rename({"id": "submission_id"}), on="submission_id", how="inner"
    )

    _rows = []
    for _sub in obs_ctrl["subreddit"].unique().to_list():
        _d = obs_ctrl.filter(pl.col("subreddit") == _sub)
        _seed = _d["seed_toxicity"].to_numpy()
        _rest = _d["rest_toxicity"].to_numpy()
        _subm = _d["submission_toxicity"].to_numpy()

        _rho_raw, _ = _sp.spearmanr(_seed, _rest)
        _rho_subm_seed, _ = _sp.spearmanr(_subm, _seed)
        _rho_subm_rest, _ = _sp.spearmanr(_subm, _rest)
        _rho_partial = _partial_spearman(_seed, _rest, _subm)

        _rows.append({
            "subreddit": _sub,
            "n_threads": len(_d),
            "rho(seed, rest) raw": round(_rho_raw, 4),
            "rho(subm, seed)": round(_rho_subm_seed, 4),
            "rho(subm, rest)": round(_rho_subm_rest, 4),
            "rho(seed, rest | subm) PARTIAL": round(_rho_partial, 4),
        })

    mo.vstack([
        mo.md(
            "If the partial ρ stays close to the raw ρ, the seed effect is **not** "
            "explained away by submission toxicity."
        ),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return (obs_ctrl,)


@app.cell
def _(mo, np, obs_ctrl, pl):
    mo.md("## Stratified analysis: seed effect within submission-toxicity strata")

    from scipy import stats as _sp2

    # Bin submissions into toxicity terciles, then test the seed effect *within* each.
    _rows = []
    for _sub in obs_ctrl["subreddit"].unique().to_list():
        _d = obs_ctrl.filter(pl.col("subreddit") == _sub)
        _terc = np.percentile(_d["submission_toxicity"].to_numpy(), [33.3, 66.6])
        _d = _d.with_columns(
            pl.when(pl.col("submission_toxicity") <= _terc[0]).then(pl.lit("low"))
            .when(pl.col("submission_toxicity") <= _terc[1]).then(pl.lit("mid"))
            .otherwise(pl.lit("high"))
            .alias("subm_bracket")
        )
        for _bracket in ("low", "mid", "high"):
            _s = _d.filter(pl.col("subm_bracket") == _bracket)
            if len(_s) < 30:
                continue
            _rho, _p = _sp2.spearmanr(_s["seed_toxicity"].to_numpy(), _s["rest_toxicity"].to_numpy())
            _seed_terc = np.percentile(_s["seed_toxicity"].to_numpy(), [33.3, 66.6])
            _low = _s.filter(pl.col("seed_toxicity") <= _seed_terc[0])["rest_toxicity"].to_numpy()
            _high = _s.filter(pl.col("seed_toxicity") > _seed_terc[1])["rest_toxicity"].to_numpy()
            _rows.append({
                "subreddit": _sub,
                "subm_bracket": _bracket,
                "n_threads": len(_s),
                "spearman_rho": round(_rho, 4),
                "spearman_p": f"{_p:.2e}",
                "rest_tox_low_seed": round(float(np.mean(_low)), 5),
                "rest_tox_high_seed": round(float(np.mean(_high)), 5),
                "ratio": round(float(np.mean(_high) / np.mean(_low)), 2),
            })

    mo.vstack([
        mo.md(
            "Within each submission-toxicity tercile, submission toxicity is roughly "
            "constant — a surviving seed effect here is *not* a submission artifact."
        ),
        mo.ui.table(pl.DataFrame(_rows), selection=None),
    ])
    return


@app.cell
def _(alt, mo, obs_thread_tox, obs_threads, pl):
    mo.md("## Toxicity trajectory split by seed bracket")

    _traj = (
        obs_threads
        .join(obs_thread_tox.select("submission_id", "seed_bracket"), on="submission_id", how="inner")
        .filter(pl.col("comment_position") <= 30)
        .group_by(["comment_position", "seed_bracket", "subreddit"])
        .agg(pl.col("toxicity").mean().alias("mean_toxicity"), pl.len().alias("n_comments"))
        .sort(["subreddit", "seed_bracket", "comment_position"])
    )

    _facet = (
        alt.Chart(_traj.to_pandas())
        .mark_line(point=True)
        .encode(
            x=alt.X("comment_position:Q", title="Comment position"),
            y=alt.Y("mean_toxicity:Q", title="Mean toxicity"),
            color=alt.Color("seed_bracket:N", sort=["low", "mid", "high"]),
            tooltip=["comment_position:Q", "mean_toxicity:Q", "seed_bracket:N", "n_comments:Q"],
        )
        .properties(width=400, height=300)
        .facet(column=alt.Column("subreddit:N"))
    )
    mo.ui.altair_chart(_facet)
    return


if __name__ == "__main__":
    app.run()
