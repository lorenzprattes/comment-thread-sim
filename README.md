# cmss-project

Preliminary version for the CMSS Project. Data is supplied as parquet files under `data/parquet/` and is tracked with Git LFS.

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