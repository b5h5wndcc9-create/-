from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import prediction_snapshots


def make_prediction(path: Path, api_context: dict | None = None) -> dict:
    prediction = {
        "match": "Belgium vs Iran",
        "inputs": {"home_code": "BE", "away_code": "IR", "neutral": True},
        "probabilities_float": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
        "calibrated_probabilities_float": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
        "blended_probabilities_float": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
        "context_adjustments": {"api_context": api_context or {}},
    }
    path.write_text(json.dumps(prediction, ensure_ascii=False), encoding="utf-8")
    return prediction


class LineupShadowSnapshotTests(unittest.TestCase):
    @staticmethod
    def plus_minutes(minutes: int) -> str:
        return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()

    def test_stage_windows_do_not_overlap(self) -> None:
        captured = "2026-06-24T10:00:00+00:00"
        for offset in (45, 50, 51):
            kickoff = (datetime.fromisoformat(captured) + timedelta(minutes=offset)).isoformat()
            results = [
                prediction_snapshots.validate_snapshot_stage(stage, captured, kickoff)
                for stage in ("t_minus_15", "t_minus_75", "t_minus_1")
            ]
            self.assertLessEqual(sum(result["status"] == "valid" for result in results), 1)
        kickoff_50 = (datetime.fromisoformat(captured) + timedelta(minutes=50)).isoformat()
        self.assertEqual(prediction_snapshots.validate_snapshot_stage("t_minus_15", captured, kickoff_50)["status"], "valid")
        self.assertEqual(prediction_snapshots.validate_snapshot_stage("t_minus_75", captured, kickoff_50)["status"], "outside_window")
        kickoff_51 = (datetime.fromisoformat(captured) + timedelta(minutes=51)).isoformat()
        self.assertEqual(prediction_snapshots.validate_snapshot_stage("t_minus_75", captured, kickoff_51)["status"], "valid")
        self.assertEqual(prediction_snapshots.validate_snapshot_stage("t_minus_15", captured, kickoff_51)["status"], "outside_window")

    def test_same_fixture_stage_snapshot_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = root / "prediction.json"
            make_prediction(prediction)
            fixture = {"home": "Belgium", "away": "Iran", "date": "2026-06-24"}
            row = {"output": {"prediction": str(prediction)}}
            stage_info = {"stage": "t_minus_75", "minutes_to_kickoff": 75, "kickoff": "2026-06-24T20:00:00+08:00"}

            first = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture=fixture,
                row=row,
                stage_info=stage_info,
                source_status={},
            )
            second = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture=fixture,
                row=row,
                stage_info=stage_info,
                source_status={},
            )

        self.assertEqual(first["status"], "written")
        self.assertEqual(second["status"], "skipped_existing_snapshot")
        self.assertEqual(first["path"], second["path"])

    def test_stage_outside_window_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = root / "prediction.json"
            make_prediction(prediction)
            result = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture={"home": "Belgium", "away": "Iran", "date": "2026-06-24"},
                row={"output": {"prediction": str(prediction)}},
                stage_info={"stage": "t_minus_75", "minutes_to_kickoff": 10, "kickoff": self.plus_minutes(10)},
                source_status={},
            )
            payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["stage_validation"]["status"], "outside_window")
        self.assertTrue(payload["excluded_from_backtest"])
        self.assertEqual(payload["exclusion_reason"], "stage_outside_allowed_window")

    def test_unverifiable_stage_excluded_from_backtest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = root / "prediction.json"
            make_prediction(prediction)
            result = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture={"home": "Belgium", "away": "Iran", "date": "2026-06-24"},
                row={"output": {"prediction": str(prediction)}},
                stage_info={"stage": "t_minus_75", "minutes_to_kickoff": None, "kickoff": None},
                source_status={},
            )
            payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))
        self.assertEqual(payload["stage_validation"]["status"], "unverifiable")
        self.assertTrue(payload["excluded_from_backtest"])
        self.assertEqual(payload["exclusion_reason"], "kickoff_or_capture_time_unverifiable")

    def test_atomic_write_retry_after_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            leftover = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
            leftover.write_text("partial", encoding="utf-8")
            removed = prediction_snapshots.cleanup_stale_tmp(path)
            prediction_snapshots._atomic_write_snapshot(path, {"schema_version": 2, "ok": True})
            remaining_tmp = list(path.parent.glob(f"{path.name}.*.tmp"))
            path_exists = path.exists()
        self.assertEqual(removed, [leftover])
        self.assertTrue(path_exists)
        self.assertEqual(remaining_tmp, [])

    def test_two_writers_cannot_overwrite_immutable_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            prediction_snapshots._atomic_write_snapshot(path, {"writer": 1})
            with self.assertRaises(FileExistsError):
                prediction_snapshots._atomic_write_snapshot(path, {"writer": 2})
            payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["writer"], 1)

    def test_missing_lineup_info_still_writes_shadow_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction_path = root / "prediction.json"
            original = make_prediction(prediction_path, api_context={})
            result = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture={"home": "Belgium", "away": "Iran", "date": "2026-06-24"},
                row={"output": {"prediction": str(prediction_path)}},
                stage_info={"stage": "t_minus_1", "minutes_to_kickoff": 1440, "kickoff": "2026-06-25T02:00:00+08:00"},
                source_status={},
            )
            payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))

        self.assertEqual(result["status"], "written")
        self.assertEqual(payload["inputs"]["lineup_projection_coverage"]["home"]["status"], "missing")
        self.assertIn("lineup_shadow_v1", payload["shadow_predictions"])
        self.assertEqual(payload["prediction"], original)

    def test_future_source_timestamp_is_marked_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction_path = root / "prediction.json"
            make_prediction(
                prediction_path,
                api_context={
                    "source": "test-provider",
                    "lineups": [
                        {
                            "team": "Belgium",
                            "captured_at": "2099-01-01T00:00:00+00:00",
                            "starters": [{"player_id": 1, "player_name": "Future Player", "role": "FW"}],
                        }
                    ],
                },
            )
            result = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture={"home": "Belgium", "away": "Iran", "date": "2026-06-24"},
                row={"output": {"prediction": str(prediction_path)}},
                stage_info={"stage": "t_minus_15", "minutes_to_kickoff": 15, "kickoff": "2026-06-24T20:00:00+08:00"},
                source_status={},
            )
            payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))

        player = payload["inputs"]["lineup_projection"]["home"][0]
        self.assertFalse(player["evidence"][0]["valid"])
        self.assertEqual(player["evidence"][0]["invalid_reason"], "source_after_snapshot")
        self.assertEqual(payload["inputs"]["lineup_projection_coverage"]["home"]["invalid_evidence_count"], 1)

    def test_shadow_snapshot_does_not_mutate_production_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction_path = root / "prediction.json"
            original = make_prediction(
                prediction_path,
                api_context={
                    "lineups": [
                        {"team": "Belgium", "starters": [{"player_name": "Starter", "role": "MF"}]},
                    ]
                },
            )
            before = copy.deepcopy(original)
            result = prediction_snapshots.write_snapshot(
                root / "snapshots",
                target_date="2026-06-24",
                fixture={"home": "Belgium", "away": "Iran", "date": "2026-06-24"},
                row={"output": {"prediction": str(prediction_path)}},
                stage_info={"stage": "t_minus_75", "minutes_to_kickoff": 75, "kickoff": "2026-06-24T20:00:00+08:00"},
                source_status={},
            )
            payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))

        self.assertEqual(payload["prediction"], before)
        self.assertEqual(payload["prediction"]["probabilities_float"], before["probabilities_float"])
        self.assertEqual(payload["shadow_predictions"]["lineup_shadow_v1"]["readiness"], "collecting_only")


if __name__ == "__main__":
    unittest.main()
