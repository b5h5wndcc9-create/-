from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import audit_snapshot_coverage as audit


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def snapshot(home: str = "A", away: str = "B", stage: str = "t_minus_1", schema: int = 1, **extra):
    data = {
        "schema_version": schema,
        "stage": stage,
        "generated_at": extra.pop("generated_at", "2026-06-24T00:00:00+00:00"),
        "fixture": {"home": home, "away": away, "date": "2026-06-25", "api_football_fixture": 1},
        "prediction": {"probabilities_float": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2}},
    }
    data.update(extra)
    return data


class SnapshotCoverageAuditTests(unittest.TestCase):
    def test_same_fixture_multiple_stages_count_once(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            daily = root / "daily"
            snaps = root / "snaps"
            write_json(daily / "day_predictions.json", {"rows": [{"fixture": {"home": "A", "away": "B", "date": "2026-06-25", "api_football_fixture": 1}}]})
            write_json(snaps / "a" / "one.json", snapshot(stage="t_minus_1"))
            write_json(snaps / "a" / "fifteen.json", snapshot(stage="t_minus_15"))

            report = audit.build_snapshot_coverage(snaps, daily)

            self.assertEqual(report["summary"]["fixture_count"], 1)
            self.assertEqual(report["fixtures"][0]["snapshot_stages"]["t_minus_1"], "valid")
            self.assertEqual(report["fixtures"][0]["snapshot_stages"]["t_minus_15"], "valid")
            self.assertEqual(report["fixtures"][0]["validation_scope"], "external_legacy_unverified")

    def test_valid_v2_snapshot_verified_and_excluded_ignored(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            snaps = root / "snaps"
            write_json(snaps / "valid.json", snapshot(schema=2, stage_validation={"status": "valid"}, excluded_from_backtest=False))
            write_json(snaps / "excluded.json", snapshot(stage="t_minus_75", schema=2, stage_validation={"status": "valid"}, excluded_from_backtest=True))

            report = audit.build_snapshot_coverage(snaps, root / "daily")
            row = report["fixtures"][0]

            self.assertEqual(row["validation_scope"], "external_verified")
            self.assertEqual(row["snapshot_stages"]["t_minus_1"], "valid")
            self.assertEqual(row["snapshot_stages"]["t_minus_75"], "excluded")

    def test_missing_snapshot_is_reported_not_written(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            daily = root / "daily"
            snaps = root / "snaps"
            write_json(daily / "day_predictions.json", {"rows": [{"fixture": {"home": "A", "away": "B", "date": "2026-06-25", "api_football_fixture": 1}}]})

            report = audit.build_snapshot_coverage(snaps, daily)

            self.assertEqual(report["fixtures"][0]["coverage_status"], "missing")
            self.assertFalse(snaps.exists())

    def test_same_run_id_refuses_overwrite(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            report = {"schema_version": "snapshot_coverage_v1", "generated_at": "now", "summary": {}, "fixtures": []}

            audit.write_report(dict(report), root, "same", False)

            with self.assertRaises(FileExistsError):
                audit.write_report(dict(report), root, "same", False)


if __name__ == "__main__":
    unittest.main()
