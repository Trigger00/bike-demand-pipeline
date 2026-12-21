"""Run a deterministic interruption, repair and evaluation exercise."""

import argparse
from contextlib import closing
import csv
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import simulate
from .forecast import backtest
from .storage import apply, connect, history, ingest


def exercise(path: Path, seed: int) -> tuple[dict, list[dict]]:
    if path.exists():
        raise FileExistsError("The exercise requires a fresh database")
    feed = simulate(seed=seed)
    recovery = {}
    with closing(connect(path)) as db:
        recovery["before_restart"] = ingest(db, feed[:53])
    # Reopen the database between transactions to simulate a restarted worker.
    with closing(connect(path)) as db:
        recovery["resume"] = ingest(db, feed)
        clean = history(db)
        with db:
            db.execute("UPDATE reading SET rentals = rentals + 1 WHERE day = ? AND station = ?",
                       (feed[17].day.isoformat(), "garden"))
        recovery["same_count_corruption"] = ingest(db, feed)
        if history(db) != clean:
            raise RuntimeError("Recovery did not restore the exact values")
        recovery["replay"] = ingest(db, feed)
        # Test late revisions separately. Evaluation uses only the original observations.
        old = feed[3]
        updated = replace(old, revision=2, readings=tuple(
            (s, v + int(s == "canal")) for s, v in old.readings
        ))
        recovery["correction"] = apply(db, updated)
        recovery["visible_rows"] = len(history(db))
        recovery["stored_rows"] = db.execute("SELECT count(*) FROM reading").fetchone()[0]
    metrics, points = backtest(clean)
    # Deliberately make a single site unusually predictable under the baseline.
    # The other five sites retain their original observations.
    scheduled = clean.copy()
    weekday_counts = (30, 70, 10, 85, 40, 30, 5)
    for day, station in scheduled:
        if station == "port":
            scheduled[day, station] = weekday_counts[date.fromisoformat(day).weekday()]
    stress, stressed_points = backtest(scheduled)
    records = [
        {"scenario": name, **row}
        for name, samples in (("regular", points), ("fixed_port", stressed_points))
        for row in samples
    ]
    return {
        "seed": seed, "recovery": recovery, "evaluation": metrics, "fixed_port": stress
    }, records


def rounded(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=34)
    parser.add_argument("--out", type=Path, default=Path("build"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as root:
        report, rows = exercise(Path(root) / "demo.db", args.seed)
    with (args.out / "report.json").open("w", encoding="utf-8") as dst:
        json.dump(rounded(report), dst, indent=2, allow_nan=False)
        dst.write("\n")
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rounded(rows))
    ev = report["evaluation"]
    print("Recovery", report["recovery"])
    print("Forecast evaluation", rounded(ev["overall"]))
    print("Decision", ev["outcome"], *ev["reasons"])
    stress = report["fixed_port"]
    print("Fixed port scenario", stress["outcome"], *stress["reasons"])
    print("Saved report.json and predictions.csv in", args.out)


if __name__ == "__main__":
    main()
