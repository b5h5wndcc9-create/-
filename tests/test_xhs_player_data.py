from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import xhs_player_data


class XhsPlayerDataTests(unittest.TestCase):
    def test_failed_refresh_retains_but_does_not_apply_stale_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps({"shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}], "assists": []}),
                encoding="utf-8",
            )
            health = {"status": "healthy", "gateway_reachable": True, "browser_running": True, "browser_ready": True}
            with patch.object(xhs_player_data, "check_openclaw_health", return_value=health), patch.object(
                xhs_player_data, "_extract_rankings", side_effect=RuntimeError("offline")
            ):
                result = xhs_player_data.refresh_player_data(rank_file, profiles_file, cache_hours=0, force=True)
            self.assertEqual(result["status"], "degraded_stale_cache")
            self.assertFalse(result["applied"])
            self.assertTrue(result["cache_available"])
            self.assertIn("offline", result["error"])

            context = xhs_player_data.build_match_player_context("United States", "Australia", {}, rank_file, profiles_file, result)
            self.assertEqual(context["home"], {})
            self.assertEqual(context["away"], {})

    def test_health_check_retries_once_then_reports_gateway_unavailable(self) -> None:
        with patch.object(xhs_player_data, "_run_openclaw", side_effect=RuntimeError("gateway closed")) as run, patch.object(
            xhs_player_data.time, "sleep"
        ) as sleep:
            health = xhs_player_data.check_openclaw_health(timeout_seconds=1, retry_delay_seconds=0)
        self.assertEqual(health["status"], "unavailable")
        self.assertFalse(health["gateway_reachable"])
        self.assertEqual(health["attempts"], 2)
        self.assertEqual(run.call_count, 2)
        sleep.assert_called_once()

    def test_extract_rankings_does_not_restart_ready_browser(self) -> None:
        health = {"status": "healthy", "browser_running": True, "browser_ready": True}
        scorers = [{"rank": 1, "player": "A", "player_id": 1, "team": "美国", "team_id": 2, "value": 2}]
        assists = [{"rank": 1, "player": "B", "player_id": 3, "team": "美国", "team_id": 2, "value": 1}]
        responses = [
            {},
            {},
            {"result": scorers},
            {},
            {},
            {"result": assists},
        ]
        with patch.object(xhs_player_data, "_run_openclaw", side_effect=responses) as run:
            scorer_rows, assist_rows = xhs_player_data._extract_rankings(5, health)
        self.assertEqual(scorer_rows[0]["goals"], 2)
        self.assertEqual(assist_rows[0]["assists"], 1)
        self.assertNotIn(["start"], [call.args[0] for call in run.call_args_list])

    def test_team_aliases_attach_rankings_to_match_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps(
                    {
                        "shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}],
                        "assists": [{"player": "B", "team": "美国", "rank": 2, "assists": 1}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            profiles_file.write_text(json.dumps({"players": [{"player_id": 1, "short_name": "A", "team": "美国"}]}, ensure_ascii=False), encoding="utf-8")
            metadata = {"teams": [{"code": "US", "english_name": "United States", "chinese_name": "美国", "aliases": ["USA"]}]}
            context = xhs_player_data.build_match_player_context(
                "United States", "Australia", metadata, rank_file, profiles_file, {"status": "fresh_cache", "applied": True}
            )
            self.assertEqual(context["home"]["shooters"][0]["player"], "A")
            self.assertEqual(context["home"]["assists"][0]["player"], "B")
            self.assertEqual(context["match"]["xhs_player_data_status"]["status"], "fresh_cache")
            self.assertNotIn("shooters", context["away"])


if __name__ == "__main__":
    unittest.main()
