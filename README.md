# Bike Demand Pipeline

**Would you ship a model that cuts total error by 24% but makes one station worse?** This project tests a daily rental forecast against two failure cases.

1. Can the ingestion job recover from a restart, even if the row count looks right and one rental count has changed?
2. Can a release check detect a local regression that the network average hides?

This local Python and SQLite example uses generated data. A replay checks the values in each day before skipping it. A forecast review compares a ridge regression model with last week's observed rentals and can stop a release for a single station.

## What the demo found

With seed 34, the worker restarted after 53 daily snapshots. It verified those 53, loaded the remaining 115 and detected one altered value on a subsequent replay. The next replay changed zero days. A later correction preserved the previous revision.

| Synthetic scenario | Baseline WAPE | Ridge WAPE | Port MAE, baseline | Port MAE, ridge | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Variable demand at all stations | 14.54% | 9.45% | 9.29 | 6.21 | Eligible for review |
| Fixed weekly schedule at Port | 13.46% | 10.18% | 0.00 | 2.54 | Hold |

In the second run, Port follows a weekly schedule exactly. Last week's count is a perfect forecast there. The more complex model worsens error by 2.54 rentals per day, exceeding the one-rental tolerance. This controlled case shows how an aggregate can hide a local regression. Neither scenario measures an actual operator's performance.

[See the saved run](docs/example.json) and [read the design decisions](docs/design.md).

## Run locally

Use Python 3.12. Install the pinned packages once. The demo then runs offline without a cloud account or credentials.

On Windows PowerShell, run the following from the extracted project directory.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m bike_pipeline
```

On Linux or macOS, use these commands.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m bike_pipeline
```

The demo creates a temporary database and writes two files. The next run replaces them. Pass `--seed 71 --out build/seed71` to run another experiment in its own directory.

- `build/report.json` contains recovery counts, decisions, reasons, station scores and time windows.
- `build/predictions.csv` contains all 336 forecasts, including the actual and baseline values for each scenario, station and day.

## How the pipeline makes decisions

```mermaid
flowchart TD
  A["Complete daily snapshot"] --> B{"Revision and contents"}
  B -->|New| C["Commit rows and manifest together"]
  B -->|Same| D{"Stored rows match?"}
  B -->|Stale or conflicting| E["Reject and preserve previous data"]
  D -->|No| F["Repair only that revision"]
  D -->|Yes| G["Skip writes"]
  C --> H["Check complete date and station coverage"]
  F --> H
  G --> H
  H --> I["Backtest with a two-day reporting delay"]
  I --> J{"Overall and station checks pass?"}
  J -->|Yes| K["Eligible for review"]
  J -->|No| L["Hold and report the reason"]
```

## Where to start reading

- [Storage](bike_pipeline/storage.py) keeps the manifest and readings in a single transaction. The latest view resolves late corrections without summing revisions.
- [Evaluation](bike_pipeline/forecast.py) uses the same feature function during training and inference. Each weekly training set stops two days before the first forecast.
- [Demo](bike_pipeline/__main__.py) simulates a worker restart, same-count corruption, a corrected day and the two forecast scenarios.
- [Tests](tests/test_pipeline.py) cover partial writes, duplicate delivery, concurrent retries, conflicting revisions, missing records, future information and per-station regressions.

## Limits

This is a small, single-host demonstration. Snapshot verification reads all rows in each replayed day. The experiment uses an original snapshot captured before the correction. A production backtest with late corrections would also need a receipt timestamp on each revision. The review decision never publishes a model.

Independent project with AI assistance. The data is synthetic and contains no rider records.
