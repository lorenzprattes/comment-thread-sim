# cmss-project

Preliminary version for the CMSS Project. Data is supplied as parquet files under `data/parquet/` and is tracked with Git LFS. Has a barebone agent-based simulation thing in `simulation/` that lets LLM agents post and comment on a feed seeded from real reddit data.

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

TRhe enable it for your user:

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
uv run marimo edit analysis.py
```

## Running the simulation (old)

The sim picks the top n most active users in a time window and lets each one decide every tick wether to post or comment, by aksing an LLM. Decisions get logged to `runs/<sub>/<run_id>/decision_log.jsonl`.

I took the formatting/strucutre of activations/prompts from previous projects, and simplified as much as i could. Activation works based on a bernoulli trial for each agent at evey tick informed by their hourly activations divided by ticks per hour.

You need an openrouter key (or any openai compatible endpoint) before running. copy `.env.example` to `.env` and fill it in, or just export the var in your shell.

```bash
uv run python -m simulation.run \
  --subreddit whowouldwin \
  --seed-start 2022-06-01 --seed-end 2022-06-08 \
  --days 7 --max-agents 50
```

if you wanna test the ting without burning api credits, swap the llm for the stub:

```bash
uv run python -m simulation.run ... --llm echo
```

other flags worth knowing: `--profile-start/--profile-end` to build agent profiles from a different window than the seed, `--ticks-per-day` (default 288 = 5min ticks), `--max-retries` for llm parse failures.
also if you want to multithread use `--max-concurrent`, only pays off with lots of agents (think more than 5), otherwise it is just sequential as we only activate

# Running the new sim: (new)


- create thread roster
uv run python -m experiment.sample_threads --subreddit whowouldwin

- Test run (echo backend, 3 threads):
uv run python -m experiment.run_experiment --backend echo --limit 3

- fr run (vLLM, a server up locally, openai api tbd):
uv run python -m experiment.run_experiment --backend vllm --reps 2
Output lands in runs/experiment/<timestamp>/ 





