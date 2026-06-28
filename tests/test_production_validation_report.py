from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import generate_production_validation_report as report


ROOT = Path(__file__).resolve().parent.parent


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def snapshot(fixture_id: int = 1, stage: str = "t_minus_1", schema: int = 1, **extra):
    data = {
        "schema_version": schema,
        "stage": stage,
        "generated_at": extra.pop("generated_at", "2026-06-24T00:00:00+00:00"),
        "fixture": {"home": "A", "away": "B", "date": "2026-06-25", "api_football_fixture": fixture_id},
        "prediction": {
            "probabilities_float": {"home_win": 0.7, "draw": 0.2, "away_win": 0.1},
            "expected_goals": {"home": 2.0, "away": 0.5},
            "top_scores": [{"score": "2-0"}],
        },
    }
    data.update(extra)
    return data


def postmatch(*matches):
    return {"matches": list(matches)}


def match(fixture_id: int = 1, home_goals: int = 2, away_goals: int = 0):
    return {
        "fixture_id": fixture_id,
        "kickoff": "2026-06-25T00:00:00+08:00",
        "local_date": "2026-06-25",
        "status": "FT",
        "home": "A",
        "away": "B",
        "home_goals": home_goals,
        "away_goals": away_goals,
    }


class ProductionValidationReportTests(unittest.TestCase):
    def test_schema_v1_legacy_not_stage_comparison(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            write_json(root / "snaps" / "one.json", snapshot(schema=1))
            write_json(root / "post.json", postmatch(match()))
            write_json(root / "backtest.json", {})

            result = report.build_validation_report(root / "snaps", root / "post.json", root / "backtest.json")

            self.assertEqual(result["groups"]["external_legacy_unverified"]["fixture_count"], 1)
            self.assertEqual(result["stage_comparison"]["fixture_count"], 0)

    def test_valid_v2_same_fixture_multiple_stages_can_compare(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            write_json(root / "snaps" / "one.json", snapshot(schema=2, stage="t_minus_1", stage_validation={"status": "valid"}, excluded_from_backtest=False))
            write_json(root / "snaps" / "two.json", snapshot(schema=2, stage="t_minus_15", stage_validation={"status": "valid"}, excluded_from_backtest=False))
            write_json(root / "post.json", postmatch(match()))
            write_json(root / "backtest.json", {})

            result = report.build_validation_report(root / "snaps", root / "post.json", root / "backtest.json")

            self.assertEqual(result["groups"]["external_verified"]["fixture_count"], 1)
            self.assertEqual(result["stage_comparison"]["fixture_count"], 1)
            self.assertIn("t_minus_1", result["stage_comparison"]["stages"])
            self.assertIn("t_minus_15", result["stage_comparison"]["stages"])

    def test_excluded_and_missing_groups(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            write_json(root / "snaps" / "excluded.json", snapshot(fixture_id=1, schema=2, stage_validation={"status": "valid"}, excluded_from_backtest=True))
            write_json(root / "post.json", postmatch(match(1), match(2)))
            write_json(root / "backtest.json", {})

            result = report.build_validation_report(root / "snaps", root / "post.json", root / "backtest.json")

            self.assertEqual(result["groups"]["excluded_or_invalid"]["fixture_count"], 1)
            self.assertEqual(result["groups"]["missing_snapshot"]["fixture_count"], 1)

    def test_only_same_fixture_stages_compare(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            write_json(root / "snaps" / "one.json", snapshot(fixture_id=1, schema=2, stage="t_minus_1", stage_validation={"status": "valid"}, excluded_from_backtest=False))
            write_json(root / "snaps" / "two.json", snapshot(fixture_id=2, schema=2, stage="t_minus_15", stage_validation={"status": "valid"}, excluded_from_backtest=False))
            write_json(root / "post.json", postmatch(match(1), match(2)))
            write_json(root / "backtest.json", {})

            result = report.build_validation_report(root / "snaps", root / "post.json", root / "backtest.json")

            self.assertEqual(result["stage_comparison"]["fixture_count"], 0)

    def test_report_refuses_overwrite_and_does_not_touch_snapshots_or_params(self) -> None:
        with TemporaryDirectory() as td:
            root = Path(td)
            snaps = root / "snaps"
            params = root / "best_params.json"
            write_json(snaps / "one.json", snapshot(schema=1))
            write_json(params, {"keep": True})
            before_snapshot = (snaps / "one.json").read_text(encoding="utf-8")
            before_params = params.read_text(encoding="utf-8")
            data = {"schema_version": "production_validation_v1", "generated_at": "now", "groups": {}, "stage_comparison": {}, "fixtures": [], "source_counts": {}}

            report.write_report(dict(data), root / "reports", "same", False)

            with self.assertRaises(FileExistsError):
                report.write_report(dict(data), root / "reports", "same", False)
            self.assertEqual((snaps / "one.json").read_text(encoding="utf-8"), before_snapshot)
            self.assertEqual(params.read_text(encoding="utf-8"), before_params)

    def test_report_script_does_not_import_predictor_or_call_predict(self) -> None:
        tree = ast.parse((ROOT / "scripts" / "generate_production_validation_report.py").read_text(encoding="utf-8"))
        imports = []
        calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                calls.append(node.func.id)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
        self.assertNotIn("worldcup_predictor", imports)
        self.assertNotIn("predict", calls)


if __name__ == "__main__":
    unittest.main()
