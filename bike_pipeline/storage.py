"""Every accepted revision is immutable. Row repair uses its original digest."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sqlite3
from typing import Iterable

from .data import Snapshot

SCHEMA = """
CREATE TABLE IF NOT EXISTS manifest (
    day TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK(revision > 0),
    digest TEXT NOT NULL,
    PRIMARY KEY (day, revision)
);
CREATE TABLE IF NOT EXISTS reading (
    day TEXT NOT NULL,
    revision INTEGER NOT NULL,
    station TEXT NOT NULL,
    rentals INTEGER NOT NULL CHECK(rentals BETWEEN 0 AND 10000),
    PRIMARY KEY (day, revision, station),
    FOREIGN KEY (day, revision) REFERENCES manifest(day, revision)
);
CREATE VIEW IF NOT EXISTS latest AS
WITH current_day AS (
    SELECT day, MAX(revision) AS revision FROM manifest GROUP BY day
)
SELECT r.day, r.station, r.rentals, r.revision
FROM reading AS r JOIN current_day USING (day, revision);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    return db


def fingerprint(rows: Iterable[tuple[str, int]]) -> str:
    body = json.dumps(sorted(rows), separators=(",", ":")).encode("utf-8")
    return sha256(body).hexdigest()


def apply(db: sqlite3.Connection, batch: Snapshot) -> str:
    """Atomically accept, verify, reject or repair one complete day."""
    batch.check()
    key = (batch.day.isoformat(), batch.revision)
    expected = fingerprint(batch.readings)
    with db:
        # Serialize the comparison and the write across concurrent SQLite writers.
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute(
            "SELECT revision, digest FROM manifest WHERE day = ? ORDER BY revision DESC LIMIT 1",
            key[:1],
        ).fetchone()
        if latest and batch.revision < latest[0]:
            raise ValueError("Stale revision")
        if latest and batch.revision == latest[0]:
            if latest[1] != expected:
                raise ValueError("Conflicting contents for the same revision")
            actual = db.execute(
                "SELECT station, rentals FROM reading WHERE day = ? AND revision = ?", key
            )
            if fingerprint(actual) == expected:
                return "verified"
            db.execute("DELETE FROM reading WHERE day = ? AND revision = ?", key)
            status = "repaired"
        else:
            db.execute("INSERT INTO manifest VALUES (?, ?, ?)", (*key, expected))
            status = "revised" if latest else "loaded"
        db.executemany(
            "INSERT INTO reading VALUES (?, ?, ?, ?)",
            [(*key, station, rentals) for station, rentals in batch.readings],
        )
        return status


def ingest(db: sqlite3.Connection, feed: Iterable[Snapshot]) -> dict[str, int]:
    return dict(Counter(apply(db, day) for day in feed))


def history(db: sqlite3.Connection) -> dict[tuple[str, str], int]:
    return {(day, station): count for day, station, count in
            db.execute("SELECT day, station, rentals FROM latest ORDER BY day, station")}
