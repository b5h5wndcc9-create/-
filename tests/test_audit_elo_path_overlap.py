from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_elo_path_overlap as audit


class EloPathOverlapAuditTests(unittest.TestCase):
    def test_scan_detects_elo_path_without_importing_production(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.py"
            path.write_text(
                "def score(home_elo, away_elo):\n"
                "    elo_diff = home_elo - away_elo\n"
                "    mismatch_boost = elo_diff / 400\n"
                "    return mismatch_boost\n",
                encoding="utf-8",
            )

            findings = audit.scan_file(path)

        self.assertGreaterEqual(len(findings), 2)
        self.assertTrue(any(row["severity"] == "confirmed" for row in findings))

    def test_audit_script_does_not_import_production_modules(self) -> None:
        tree = ast.parse((SCRIPTS / "audit_elo_path_overlap.py").read_text(encoding="utf-8-sig"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)

        self.assertNotIn("worldcup_predictor", imported)
        self.assertNotIn("football_model_core", imported)
        self.assertNotIn("prediction_snapshots", imported)

    def test_summary_counts_confirmed_probable_and_missing(self) -> None:
        rows = [
            {"severity": "confirmed", "file": "a.py", "affects_production_prediction": True},
            {"severity": "probable", "file": "b.py", "affects_production_prediction": False},
            {"severity": "unclear", "file": "c.py"},
        ]

        summary = audit.summarize_findings(rows)

        self.assertEqual(summary["confirmed_overlap_paths"], 1)
        self.assertEqual(summary["probable_overlap_paths"], 1)
        self.assertEqual(summary["unclear_paths"], 1)
        self.assertEqual(summary["production_affecting_findings"], 1)


if __name__ == "__main__":
    unittest.main()
