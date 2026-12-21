from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest

from bike_pipeline.__main__ import exercise
from bike_pipeline.data import simulate, START, STATIONS
from bike_pipeline.forecast import backtest, decision, features, score
from bike_pipeline.storage import apply, connect, history, ingest


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.db = connect(":memory:")
        self.addCleanup(self.db.close)
        self.day = simulate(1)[0]

    def test_replay_does_not_depend_on_row_order(self):
        self.assertEqual(apply(self.db, self.day), "loaded")
        rev = replace(self.day, readings=self.day.readings[::-1])
        self.assertEqual(apply(self.db, rev), "verified")
        self.assertEqual(self.db.total_changes, 7)

    def test_invalid_day_is_rejected_before_writes(self):
        obs = self.day.readings
        for invalid in (obs[:-1], obs[:-1] + obs[:1], (("canal", -1),) + obs[1:],
                        (("canal", True),) + obs[1:]):
            with self.assertRaises(ValueError):
                apply(self.db, replace(self.day, readings=invalid))
        self.assertEqual(self.db.total_changes, 0)

    def test_conflicting_replay_and_stale_versions(self):
        apply(self.db, self.day)
        changed = replace(self.day, readings=(("canal", 900),) + self.day.readings[1:])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            apply(self.db, changed)
        self.assertEqual(apply(self.db, replace(changed, revision=2)), "revised")
        with self.assertRaisesRegex(ValueError, "Stale"):
            apply(self.db, self.day)
        self.assertEqual(history(self.db)[(START.isoformat(), "canal")], 900)
        self.assertEqual(len(history(self.db)), len(STATIONS))
        self.assertEqual(self.db.execute("SELECT count(*) FROM reading").fetchone()[0], 12)

    def test_failure_after_partial_insert_rolls_back_manifest_and_rows(self):
        self.db.execute("""
            CREATE TRIGGER simulated_crash BEFORE INSERT ON reading
            WHEN NEW.station='museum' BEGIN SELECT RAISE(ABORT, 'crash'); END
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            apply(self.db, self.day)
        for table in ("reading", "manifest"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 0)
        self.db.execute("DROP TRIGGER simulated_crash")
        self.assertEqual(apply(self.db, self.day), "loaded")

    def test_missing_row_repaired(self):
        apply(self.db, self.day)
        clean = history(self.db)
        with self.db:
            self.db.execute("DELETE FROM reading WHERE station='port'")
        self.assertEqual(apply(self.db, self.day), "repaired")
        self.assertEqual(history(self.db), clean)

    def test_concurrent_replay_has_one_insert(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "race.db"
            connect(path).close()

            def run(_):
                with closing(connect(path)) as db:
                    return apply(db, self.day)

            with ThreadPoolExecutor(max_workers=4) as pool:
                self.assertCountEqual(pool.map(run, range(4)), ["loaded"] + ["verified"] * 3)

    def test_end_to_end_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            result, rows = exercise(Path(d) / "demo.db", seed=34)
        recovery = result["recovery"]
        self.assertEqual(recovery["resume"], {"verified": 53, "loaded": 115})
        self.assertEqual(recovery["same_count_corruption"], {"verified": 167, "repaired": 1})
        self.assertEqual(recovery["replay"], {"verified": 168})
        self.assertEqual(recovery["visible_rows"], 1008)
        self.assertEqual(len(rows), 336)
        self.assertEqual(result["evaluation"]["outcome"], "eligible_for_review")
        self.assertEqual(result["fixed_port"]["outcome"], "hold")
        self.assertGreater(result["fixed_port"]["relative_wape_gain_pct"], 5)
        self.assertIn("port:", result["fixed_port"]["reasons"][0])


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with closing(connect(":memory:")) as db:
            ingest(db, simulate(140))
            cls.values = history(db)

    def test_missing_panel_and_short_history_fail(self):
        gap = self.values.copy()
        gap.pop((START.isoformat(), "canal"))
        for bad in (gap, {}, dict(list(self.values.items())[:180])):
            with self.assertRaises(ValueError):
                backtest(bad)

    def test_features_ignore_unavailable_labels(self):
        target = START + timedelta(days=100)
        cutoff = (target - timedelta(days=2)).isoformat()
        visible = {k: v for k, v in self.values.items() if k[0] <= cutoff}
        for s in STATIONS:
            self.assertEqual(features(self.values, target, s), features(visible, target, s))

    def test_changing_future_cannot_change_first_prediction(self):
        report, points = backtest(self.values)
        start = report["folds"][0]["first_test_day"]
        self.assertEqual(report["folds"][0]["last_train_label"],
                         (START + timedelta(days=110)).isoformat())
        revised = {k: v + (500 if k[0] >= start else 0) for k, v in self.values.items()}
        _, other = backtest(revised)
        self.assertEqual([p["candidate"] for p in points[:6]], [p["candidate"] for p in other[:6]])
        self.assertNotEqual(points[0]["actual"], other[0]["actual"])
        self.assertEqual(len({(p["day"], p["station"]) for p in points}), 168)

    def test_zero_demand_and_perfect_baseline_cannot_pass(self):
        for demand in (0, 5):
            rows = [dict(station=s, actual=demand, baseline=demand, candidate=demand)
                    for s in STATIONS]
            self.assertEqual(decision(rows)["outcome"], "hold")
            if not demand:
                self.assertIsNone(score(rows, "baseline")["wape_pct"])

    def test_request_with_no_station_predictions_fails(self):
        with self.assertRaisesRegex(ValueError, "All stations"):
            decision([dict(station="canal", actual=26, baseline=20, candidate=24)])

    def test_weekly_folds_do_not_overlap(self):
        report, rows = backtest(self.values)
        dates = [r["day"] for r in rows if r["station"] == "garden"]
        self.assertEqual(len(set(dates)), 28)
        self.assertEqual(dates, sorted(dates))
        self.assertEqual([d["n_test"] for d in report["folds"]], [42] * 4)
        self.assertEqual([d["n_train"] for d in report["folds"]], [498, 540, 582, 624])

    def test_slice_can_veto_overall_gain(self):
        rows = [dict(station=s, actual=30, baseline=40, candidate=30) for s in STATIONS]
        self.assertEqual(decision(rows)["outcome"], "eligible_for_review")
        rows[0]["candidate"] = 43
        info = decision(rows)
        self.assertGreater(info["relative_wape_gain_pct"], 70)
        self.assertEqual(info["outcome"], "hold")
        self.assertIn("canal", info["reasons"][0])


if __name__ == "__main__":
    unittest.main()
