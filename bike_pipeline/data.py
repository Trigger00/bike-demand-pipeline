"""A deterministic source of versioned daily snapshots, with no external I/O."""

from dataclasses import dataclass
from datetime import date, timedelta
from random import Random

STATIONS = ("canal", "garden", "market", "museum", "port", "university")
START = date(2025, 1, 6)


@dataclass(frozen=True)
class Snapshot:
    day: date
    revision: int
    readings: tuple[tuple[str, int], ...]

    def check(self) -> None:
        if type(self.day) is not date or type(self.revision) is not int or self.revision < 1:
            raise ValueError("Invalid date or revision")
        if sorted(k for k, _ in self.readings) != list(STATIONS):
            raise ValueError("Expected each station once in a complete snapshot")
        if any(type(v) is not int or not 0 <= v <= 10_000 for _, v in self.readings):
            raise ValueError("Counts must be integers from 0 through 10000")


def simulate(days: int = 168, seed: int = 34) -> list[Snapshot]:
    """Generate six fictional stations with different weekday and weekend demand."""
    rng = Random(seed)
    feed = []
    for i in range(days):
        day = START + timedelta(days=i)
        weather = rng.gauss(0, 4)
        counts = []
        for j, station in enumerate(STATIONS):
            weekend = day.weekday() >= 5
            change = (23 if j in (1, 3) else -16) if weekend else 0
            demand = 35 + 10 * j + change + i * 0.05 + weather + rng.gauss(0, 6)
            counts.append((station, max(0, round(demand))))
        feed.append(Snapshot(day, 1, tuple(counts)))
    return feed
