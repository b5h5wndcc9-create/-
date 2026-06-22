from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import one_click_predict
import scrape_recent_xg


class ScraplingXgTests(unittest.TestCase):
    def test_collects_valid_rows_and_preserves_source_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {
                "authorized": True,
                "source": "test-public-source",
                "url": "https://example.test/xg",
                "fetcher": "get",
                "team_codes": ["EN", "BR"],
                "selectors": {
                    "rows": "table tbody tr",
                    "team": ".team::text",
                    "recent_xg_for": ".xgf::text",
                    "recent_xg_against": ".xga::text",
                    "recent_xg_matches": ".matches::text",
                },
            }
            metadata = {
                "teams": [
                    {"code": "EN", "english_name": "England", "aliases": ["England National Team"]},
                    {"code": "BR", "english_name": "Brazil", "aliases": ["Selecao"]},
                ]
            }
            html = """
                <table><tbody>
                  <tr><td class='team'>England National Team</td><td class='xgf'>1.86</td><td class='xga'>0.78</td><td class='matches'>10</td></tr>
                  <tr><td class='team'>Selecao</td><td class='xgf'>2.10</td><td class='xga'>0.91</td><td class='matches'>8</td></tr>
                </tbody></table>
            """
            config_path = root / "config.json"
            metadata_path = root / "metadata.json"
            html_path = root / "page.html"
            output_path = root / "recent_xg.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            html_path.write_text(html, encoding="utf-8")

            payload = scrape_recent_xg.collect(
                config_path,
                output_path,
                html_file=html_path,
                metadata_path=metadata_path,
            )

            self.assertEqual(payload["status"], "loaded")
            self.assertEqual(payload["audit"]["rows_loaded"], 2)
            self.assertEqual(payload["teams"]["England"]["recent_xg_for"], 1.86)
            self.assertEqual(payload["teams"]["Brazil"]["recent_xg_matches"], 8)
            self.assertIn("scrapling:test-public-source", payload["teams"]["Brazil"]["recent_xg_source"])
            self.assertTrue(output_path.exists())

    def test_refuses_unreviewed_source_config(self) -> None:
        with self.assertRaisesRegex(scrape_recent_xg.CollectionError, "authorized=true"):
            scrape_recent_xg.validate_config({"authorized": False})

    def test_one_click_keeps_existing_file_when_collection_fails(self) -> None:
        args = SimpleNamespace(
            recent_xg_file="existing.json",
            scrapling_xg_config="source.json",
            scrapling_xg_html_file=None,
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            one_click_predict.scrapling_xg,
            "collect",
            side_effect=scrape_recent_xg.CollectionError("source unavailable"),
        ):
            selected, status = one_click_predict.prepare_scrapling_recent_xg(args, Path(tmp))
        self.assertEqual(selected, "existing.json")
        self.assertEqual(status["status"], "error_fallback")
        self.assertIn("source unavailable", status["error"])


if __name__ == "__main__":
    unittest.main()
