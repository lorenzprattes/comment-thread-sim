# cmss-project

CMSS project: we replay real reddit threads from r/whowouldwin with LLM agents and check whether the simulated threads match the real ones in structure (reply-tree depth/branching) and toxicity dynamics (seed-toxicity brackets). Data is supplied as parquet files under `data/parquet/` and is tracked with Git LFS. The simulation engine lives in `simulation/`, the experiment pipeline in `experiment/`, the evaluation in `evaluation.py`.

## Requirements

- uv
- git lfs

macOS:
```bash
brew install uv git-lfs
```
On Linux:

```bash
sudo apt install git-lfs
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then enable it for your user:

```bash
git lfs install
```

## Cloning

```bash
git clone git@gitlab.tugraz.at:5C16C0B6269446F7/cmss-project.git
cd cmss-project
git lfs pull
```
If you cloned before installing LFS, run `git lfs install && git lfs pull` from inside the repo

## Python environment

```bash
uv sync
```
Gets dependencies

## Running the notebooks

The analysis is done in marimo notebooks, because marimo is not such a pain in the ass to use when collaborating as is jupyter, see [website](https://marimo.io/).

```bash
uv run marimo edit analysis.py     # explore the raw/scored reddit data
uv run marimo edit evaluation.py   # all results in the report, writes figures to report/figures/
```

## Reproducing the experiment

All intermediate outputs are committed (toxicity scores, thread sample, the two evaluated runs under `runs/experiment/*_v2`), so you only need these steps if you want to redo a stage from scratch.

### 1. Score the real data with detoxify

The real data is already scored, `data/parquet/scores/` is committed, so you can skip this. To redo it:

```bash
uv run python scripts/score_toxicity.py              # gpu 0 by default
uv run python scripts/score_toxicity.py --device cpu # slow but works anywhere
```

Writes `data/parquet/scores/<sub>/`. The script resumes, already-scored ids are skipped.

### 2. Build the thread sample

```bash
uv run python -m experiment.sample_threads --per-bracket 1000
```

Buckets eligible threads (>= 8 clean comments) into low/mid/high seed-toxicity terciles and samples 1000 per bracket with a fixed rng seed. The sample used for the paper is committed as `experiment/sample_whowouldwin.parquet`.

### 3. Run the simulation

Test run without burning gpu hours (echo backend, 3 threads):

```bash
uv run python -m experiment.run_experiment --backend echo --limit 3
```

A real run talks to a vLLM server (default `http://localhost:8000/v1`). Start one with the model you want (vLLM is not part of this env, install it wherever your gpus live):

```bash
vllm serve Qwen/Qwen3.6-27B
```

then run the experiment against it:

```bash
uv run python -m experiment.run_experiment --backend vllm \
  --model Qwen/Qwen3.6-27B --no-think \
  --reps 1 --max-sim-length 40
```

(`--no-think` only matters for Qwen; drop it for other models.) Output lands in `runs/experiment/<run_id>/` as `comments.parquet`, `thread_stats.parquet` and `run_metadata.json` — the metadata of the two committed runs has the exact config used for the paper. Flags worth knowing: `--sample` for a different thread sample, `--thread-head/--thread-tail` for the context window shown to agents (default 15/15), `--max-concurrent` for parallel threads.

### 4. Score the simulated comments

```bash
uv run python -m experiment.score_sim runs/experiment/<run_id>/comments.parquet --device cuda:0
```

Writes `scores.parquet` next to the input, same detoxify model as step 1. `--device cpu` works too, just slow.

### 5. Evaluate

Open `evaluation.py` in marimo (see above). It loads the sample, both runs and the real scored data, and produces every table and figure in the report.
