"""General analysis / data overview for the 2022 Reddit slice (whowouldwin + debatereligion).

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
    import polars as pl


    PROJECT_ROOT = mo.notebook_dir() or Path.cwd()
    DATA_DIR = PROJECT_ROOT / "data" / "parquet"
    SCORES_DIR = DATA_DIR / "scores"
    SUBREDDITS = ("whowouldwin", "debatereligion")
    return DATA_DIR, SUBREDDITS, alt, mo, pl


@app.cell
def _(mo):
    mo.md("""
    # Reddit 2022 — overview

    Slice of `r/whowouldwin` and `r/debatereligion` pulled from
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
    mo.vstack([mo.md("## Per-subreddit summary"), mo.ui.table(_overview, selection=None)])
    return


@app.cell
def _(alt, comments, mo, pl, submissions):
    def _monthly(df, kind):
        return (
            df.with_columns(pl.col("created_utc").dt.truncate("1mo").alias("month"))
            .group_by(["month", "subreddit"])
            .agg(pl.len().alias("count"))
            .with_columns(pl.lit(kind).alias("kind"))
        )

    _monthly_df = pl.concat([_monthly(submissions, "submissions"), _monthly(comments, "comments")])

    _chart = (
        alt.Chart(_monthly_df.to_pandas())
        .mark_line(point=True)
        .encode(
            x=alt.X("month:T", title="month"),
            y=alt.Y("count:Q", title="rows", scale=alt.Scale(type="log")),
            color=alt.Color("subreddit:N"),
            strokeDash=alt.StrokeDash("kind:N", title="table"),
            tooltip=["month:T", "subreddit:N", "kind:N", "count:Q"],
        )
        .properties(width=640, height=320)
    )
    mo.vstack([mo.md("## Activity over time (monthly, log y)"), mo.ui.altair_chart(_chart)])
    return


if __name__ == "__main__":
    app.run()
