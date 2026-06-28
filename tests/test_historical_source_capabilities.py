from __future__ import annotations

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

from historical_source_capabilities import check_source


class HistoricalSourceCapabilitiesTests(unittest.TestCase):
    def test_missing_api_key_is_unavailable(self) -> None:
        with mock.patch.dict(os.environ, {"FOOTBALL_DATA_API_KEY": ""}, clear=False):
            result = check_source("football_data")

        self.assertFalse(result["available"])
        self.assertEqual(result["permission_status"], "missing_key")

    def test_local_source_requires_existing_file(self) -> None:
        result = check_source("football_data_local", source_file=Path("does-not-exist.csv"))

        self.assertFalse(result["available"])
        self.assertEqual(result["permission_status"], "local_file_missing")

    def test_local_source_available_when_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.csv"
            path.write_text("date\n", encoding="utf-8")

            result = check_source("football_data_local", source_file=path)

        self.assertTrue(result["available"])
        self.assertEqual(result["permission_status"], "available")


if __name__ == "__main__":
    unittest.main()
