from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import import_historical_fixtures_pilot as pilot


CSV_TEXT = """date,home_team,away_team,home_score,away_score,tournament,neutral
2024-01-01,A,B,1,0,UEFA Nations League,FALSE
2024-01-02,A,C,0,0,UEFA Nations League,FALSE
2024-01-03,D,E,2,1,Copa America,TRUE
2026-06-20,F,G,1,1,FIFA World Cup,FALSE
2024-01-04,H,I,1,0,Friendly,FALSE
"""


class HistoricalFixturesPilotImporterTests(unittest.TestCase):
    def test_current_2026_world_cup_fixture_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = pilot.import_pilot(self._args(Path(tmp), limit=10))

            self.assertEqual(manifest["imported_fixture_count"], 3)
            self.assertTrue(all("2026" not in row["fixture_id"] for row in manifest["records"]))

    def test_importer_does_not_import_worldcup_predictor_or_snapshot_writer(self) -> None:
        tree = ast.parse((SCRIPTS / "import_historical_fixtures_pilot.py").read_text(encoding="utf-8-sig"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        source = (SCRIPTS / "import_historical_fixtures_pilot.py").read_text(encoding="utf-8-sig")

        self.assertNotIn("worldcup_predictor", imported)
        self.assertNotIn("prediction_snapshots", imported)
        self.assertNotIn("write_snapshot", source)

    def test_missing_api_key_outputs_unavailable_without_fake_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"API_FOOTBALL_KEY": ""}, clear=False):
            root = Path(tmp)
            args = self._base_args(root, source="api_football")
            manifest = pilot.import_pilot(args)

            self.assertEqual(manifest["source_capability"]["permission_status"], "missing_key")
            self.assertEqual(manifest["imported_fixture_count"], 0)
            self.assertTrue(Path(manifest["raw_payload_path"]).exists())

    def test_pilot_import_respects_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = pilot.import_pilot(self._args(Path(tmp), limit=2))

            self.assertEqual(manifest["imported_fixture_count"], 2)

    def test_raw_normalized_and_manifest_sha256_correspond(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = pilot.import_pilot(self._args(Path(tmp), limit=3))

            self.assertEqual(manifest["raw_payload_sha256"], pilot.sha256_file(Path(manifest["raw_payload_path"])))
            self.assertEqual(len(manifest["records"]), 3)
            for row in manifest["records"]:
                self.assertEqual(row["sha256"], pilot.sha256_file(Path(row["path"])))
                payload = json.loads(Path(row["path"]).read_text(encoding="utf-8"))
                self.assertEqual(payload["feature_profile"], "replay_elo_only")
                self.assertEqual(payload["feature_completeness"]["elo"], "available")
            self.assertTrue(Path(manifest["manifest_path"]).exists())
            self.assertTrue(Path(manifest["audit_outputs"]["audit_report_path"]).exists())

    def _args(self, root: Path, *, limit: int) -> argparse.Namespace:
        source_file = root / "fixtures.csv"
        source_file.write_text(CSV_TEXT, encoding="utf-8")
        return self._base_args(root, source="football_data_local", source_file=source_file, limit=limit)

    def _base_args(
        self,
        root: Path,
        *,
        source: str,
        source_file: Path | None = None,
        limit: int = 50,
    ) -> argparse.Namespace:
        for name in ("normalized", "raw", "manifests", "reports", "quarantined"):
            (root / name).mkdir(exist_ok=True)
        return argparse.Namespace(
            source=source,
            source_file=source_file,
            record_namespace=None,
            competition_code="EC",
            date_from="2024-01-01",
            date_to="2025-12-31",
            limit=limit,
            output=root / "normalized",
            raw_output=root / "raw",
            manifest_output=root / "manifests",
            reports_output=root / "reports",
            pretty=True,
        )


if __name__ == "__main__":
    unittest.main()
