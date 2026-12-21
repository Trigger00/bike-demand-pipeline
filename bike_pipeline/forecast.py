"""Forecast one day at a time. Observations arrive with a two-day delay."""

from collections import defaultdict
from datetime import date, timedelta
from statistics import fmean

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import STATIONS

History = dict[tuple[str, str], int]
DELAY = 2
WARMUP = 28


def dates(first: date, end: date):
    """Calendar days in [first, end)."""
    for i in range((end - first).days):
        yield first + timedelta(days=i)


def features(values: History, target: date, station: str) -> list[float]:
    """Calendar and past snapshots only. A single path serves training and scoring."""
    def lag(k: int) -> int:
        if k < DELAY:
            raise ValueError("Observation is unavailable at this forecast time")
        return values[((target - timedelta(days=k)).isoformat(), station)]

    last_weeks = [lag(k) for k in (7, 14, 21, 28)]
    recent = [lag(k) for k in range(DELAY, DELAY + 7)]
    weekend = int(target.weekday() >= 5)
    identity = [int(station == s) for s in STATIONS]
    return [
        fmean(last_weeks), fmean(recent), lag(7), weekend,
        *identity, *(weekend * x for x in identity),
    ]


def score(rows: list[dict], key: str) -> dict:
    if not rows:
        raise ValueError("No predictions to score")
    total = sum(r["actual"] for r in rows)
    error = sum(abs(r[key] - r["actual"]) for r in rows)
    return {"mae": error / len(rows), "wape_pct": 100 * error / total if total else None}


def decision(rows: list[dict]) -> dict:
    """Require at least 5% relative WAPE improvement and guard each station."""
    def compare(group):
        return {k: score(group, k) for k in ("baseline", "candidate")}

    by_station = defaultdict(list)
    for r in rows:
        by_station[r["station"]].append(r)
    if set(by_station) != set(STATIONS):
        raise ValueError("All stations must be scored")
    overall = compare(rows)
    stations = {s: compare(group) for s, group in sorted(by_station.items())}
    base = overall["baseline"]["wape_pct"]
    model = overall["candidate"]["wape_pct"]
    gain = 100 * (base - model) / base if base and model is not None else None
    reasons = []
    if gain is None or gain < 5:
        reasons.append("Aggregate WAPE improvement is below 5% or undefined")
    for s, scores in stations.items():
        if scores["candidate"]["mae"] > scores["baseline"]["mae"] + 1:
            reasons.append(f"{s}: MAE regression exceeds one rental")
    return {
        "outcome": "hold" if reasons else "eligible_for_review",
        "reasons": reasons,
        "relative_wape_gain_pct": gain,
        "overall": overall,
        "by_station": stations,
    }


def backtest(values: History, weeks: int = 4) -> tuple[dict, list[dict]]:
    """Refit at weekly boundaries. Recompute features at each daily forecast origin."""
    if not values or type(weeks) is not int or weeks < 1:
        raise ValueError("Need non-empty history and a positive integer week count")
    first, last = date.fromisoformat(min(values)[0]), date.fromisoformat(max(values)[0])
    end = last + timedelta(days=1)
    start = first + timedelta(days=WARMUP)
    test_start = end - timedelta(weeks=weeks)
    if (test_start - start).days < 28 + DELAY:
        raise ValueError("Insufficient history")
    expected = {(d.isoformat(), s) for d in dates(first, end) for s in STATIONS}
    if set(values) != expected:
        raise ValueError("The daily panel has missing or unexpected keys")
    examples = []
    folds = []
    for week in range(weeks):
        origin = test_start + timedelta(weeks=week)
        cutoff = origin - timedelta(days=DELAY)
        train = [(d, s) for d in dates(start, cutoff + timedelta(days=1)) for s in STATIONS]
        model = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
        model.fit(
            [features(values, d, s) for d, s in train],
            [values[d.isoformat(), s] for d, s in train],
        )
        test = [(d, s) for d in dates(origin, origin + timedelta(days=7)) for s in STATIONS]
        pred = model.predict([features(values, d, s) for d, s in test])
        sample = [
            {
                "day": d.isoformat(), "station": s, "actual": values[d.isoformat(), s],
                "baseline": values[(d - timedelta(days=7)).isoformat(), s],
                "candidate": max(0.0, float(y)),
            }
            for (d, s), y in zip(test, pred, strict=True)
        ]
        examples.extend(sample)
        folds.append({
            "first_test_day": origin.isoformat(), "last_train_label": cutoff.isoformat(),
            "n_train": len(train), "n_test": len(sample),
            **{k: score(sample, k) for k in ("baseline", "candidate")},
        })
    return {**decision(examples), "folds": folds, "n_predictions": len(examples)}, examples
