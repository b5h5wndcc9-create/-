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
    @staticmethod
    def write_postmatch_cache(rank_file: Path, target_date: str) -> None:
        rank_file.write_text(
            json.dumps(
                {
                    "source": "xiaohongshu_worldcup26_openclaw",
                    "updated_at": "2099-01-01T00:00:00+00:00",
                    "shooters": [{"player": "A", "team": "Brazil", "rank": 1, "goals": 2}],
                    "assists": [{"player": "B", "team": "Brazil", "rank": 2, "assists": 1}],
                    "postmatch_metadata": {
                        "target_date": target_date,
                        "trigger": xhs_player_data.POSTMATCH_REFRESH_TRIGGER,
                        "updated_at": "2099-01-01T00:00:00+00:00",
                        "applied": True,
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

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

    def test_cached_player_data_status_uses_postmatch_cache_without_openclaw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps(
                    {
                        "source": "xiaohongshu_worldcup26_openclaw",
                        "updated_at": "2099-01-01T00:00:00+00:00",
                        "shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}],
                        "assists": [{"player": "B", "team": "美国", "rank": 2, "assists": 1}],
                        "postmatch_metadata": {
                            "target_date": "2099-01-01",
                            "trigger": xhs_player_data.POSTMATCH_REFRESH_TRIGGER,
                            "updated_at": "2099-01-01T00:00:00+00:00",
                            "applied": True,
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            profiles_file.write_text("{}", encoding="utf-8")
            with patch.object(xhs_player_data, "check_openclaw_health", side_effect=AssertionError("no browser refresh")):
                status = xhs_player_data.cached_player_data_status(rank_file, profiles_file)
        self.assertEqual(status["status"], "postmatch_cache")
        self.assertTrue(status["applied"])
        self.assertEqual(status["mode"], "cache_only")
        self.assertEqual(status["postmatch_target_date"], "2099-01-01")
        self.assertEqual(status["postmatch_trigger"], xhs_player_data.POSTMATCH_REFRESH_TRIGGER)

    def test_previous_day_postmatch_cache_is_accepted_for_prediction_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            self.write_postmatch_cache(rank_file, "2026-06-22")
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(
                rank_file,
                profiles_file,
                prediction_date="2026-06-23",
            )
        self.assertEqual(status["status"], "postmatch_cache")
        self.assertTrue(status["applied"])

    def test_same_day_postmatch_cache_is_rejected_for_prediction_date_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            self.write_postmatch_cache(rank_file, "2026-06-23")
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(
                rank_file,
                profiles_file,
                prediction_date="2026-06-23",
            )
        self.assertEqual(status["status"], "postmatch_cache_date_conflict")
        self.assertFalse(status["applied"])
        self.assertEqual(status["prediction_date"], "2026-06-23")
        self.assertIn("not earlier than prediction_date", status["rejection_reason"])

    def test_future_postmatch_cache_is_rejected_for_prediction_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            self.write_postmatch_cache(rank_file, "2026-06-24")
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(
                rank_file,
                profiles_file,
                prediction_date="2026-06-23",
            )
        self.assertEqual(status["status"], "postmatch_cache_date_conflict")
        self.assertFalse(status["applied"])

    def test_same_day_postmatch_cache_can_be_explicitly_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            self.write_postmatch_cache(rank_file, "2026-06-23")
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(
                rank_file,
                profiles_file,
                prediction_date="2026-06-23",
                allow_same_day_postmatch_cache=True,
            )
        self.assertEqual(status["status"], "postmatch_cache")
        self.assertTrue(status["applied"])

    def test_cache_only_status_rejects_fresh_rank_file_without_postmatch_metadata(self) -> None:
        """A rank file with shooters/assists but no postmatch_metadata must not
        be trusted as postmatch_cache."""
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps(
                    {
                        "source": "xiaohongshu_worldcup26_openclaw",
                        "updated_at": "2099-01-01T00:00:00+00:00",
                        "shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}],
                        "assists": [{"player": "B", "team": "美国", "rank": 2, "assists": 1}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            profiles_file.write_text("{}", encoding="utf-8")
            with patch.object(xhs_player_data, "check_openclaw_health", side_effect=AssertionError("no browser refresh")):
                status = xhs_player_data.cached_player_data_status(rank_file, profiles_file)
        self.assertEqual(status["status"], "untrusted_cache_no_postmatch_provenance")
        self.assertFalse(status["applied"])
        self.assertTrue(status["cache_available"])
        self.assertIn("rejection_reason", status)

    def test_postmatch_metadata_missing_target_date_is_rejected(self) -> None:
        """postmatch_metadata with applied=True but no target_date must be rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps(
                    {
                        "source": "xiaohongshu_worldcup26_openclaw",
                        "updated_at": "2099-01-01T00:00:00+00:00",
                        "shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}],
                        "assists": [{"player": "B", "team": "美国", "rank": 2, "assists": 1}],
                        "postmatch_metadata": {
                            "trigger": xhs_player_data.POSTMATCH_REFRESH_TRIGGER,
                            "applied": True,
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(rank_file, profiles_file)
        self.assertEqual(status["status"], "untrusted_cache_no_postmatch_provenance")
        self.assertFalse(status["applied"])
        self.assertIn("missing target_date", status["rejection_reason"])
        self.assertIn("postmatch_metadata incomplete", status["rejection_reason"])

    def test_postmatch_metadata_wrong_trigger_is_rejected(self) -> None:
        """postmatch_metadata with applied=True but wrong trigger must be rejected."""
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps(
                    {
                        "source": "xiaohongshu_worldcup26_openclaw",
                        "updated_at": "2099-01-01T00:00:00+00:00",
                        "shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}],
                        "assists": [{"player": "B", "team": "美国", "rank": 2, "assists": 1}],
                        "postmatch_metadata": {
                            "target_date": "2099-01-01",
                            "trigger": "manual_refresh",
                            "applied": True,
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(rank_file, profiles_file)
        self.assertEqual(status["status"], "untrusted_cache_no_postmatch_provenance")
        self.assertFalse(status["applied"])
        self.assertIn("unexpected trigger", status["rejection_reason"])
        self.assertIn("manual_refresh", status["rejection_reason"])
        self.assertIn("postmatch_metadata incomplete", status["rejection_reason"])

    def test_postmatch_metadata_missing_both_target_date_and_trigger_is_rejected(self) -> None:
        """postmatch_metadata with applied=True but missing both target_date and
        correct trigger must be rejected with a combined reason."""
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            rank_file.write_text(
                json.dumps(
                    {
                        "source": "xiaohongshu_worldcup26_openclaw",
                        "updated_at": "2099-01-01T00:00:00+00:00",
                        "shooters": [{"player": "A", "team": "美国", "rank": 1, "goals": 2}],
                        "assists": [{"player": "B", "team": "美国", "rank": 2, "assists": 1}],
                        "postmatch_metadata": {
                            "applied": True,
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            profiles_file.write_text("{}", encoding="utf-8")
            status = xhs_player_data.cached_player_data_status(rank_file, profiles_file)
        self.assertEqual(status["status"], "untrusted_cache_no_postmatch_provenance")
        self.assertFalse(status["applied"])
        self.assertIn("missing target_date", status["rejection_reason"])
        self.assertIn("unexpected trigger", status["rejection_reason"])
        self.assertIn("postmatch_metadata incomplete", status["rejection_reason"])

    def test_postmatch_refresh_writes_metadata_cache_only_accepts(self) -> None:
        """refresh_player_data called with postmatch_meta must persist metadata
        that the next cached_player_data_status call accepts."""
        with tempfile.TemporaryDirectory() as tmp:
            rank_file = Path(tmp) / "rank.json"
            profiles_file = Path(tmp) / "profiles.json"
            health = {"status": "healthy", "gateway_reachable": True, "browser_running": True, "browser_ready": True}
            scorers = [{"rank": 1, "player": "P1", "player_id": 1, "team": "Brazil", "team_id": 10, "value": 3}]
            assists = [{"rank": 1, "player": "P2", "player_id": 2, "team": "Brazil", "team_id": 10, "value": 2}]
            postmatch_meta = {
                "target_date": "2026-06-23",
                "trigger": xhs_player_data.POSTMATCH_REFRESH_TRIGGER,
                "updated_at": "2026-06-23T10:00:00+00:00",
                "applied": True,
            }
            with patch.object(xhs_player_data, "check_openclaw_health", return_value=health), patch.object(
                xhs_player_data, "_extract_rankings", return_value=(scorers, assists)
            ):
                result = xhs_player_data.refresh_player_data(
                    rank_file, profiles_file, cache_hours=0, force=True, postmatch_meta=postmatch_meta
                )
            self.assertEqual(result["status"], "refreshed")
            self.assertTrue(result["applied"])

            # Now verify cache-only status accepts it
            status = xhs_player_data.cached_player_data_status(rank_file, profiles_file)
            self.assertEqual(status["status"], "postmatch_cache")
            self.assertTrue(status["applied"])
            self.assertEqual(status["postmatch_target_date"], "2026-06-23")
            self.assertEqual(status["postmatch_trigger"], xhs_player_data.POSTMATCH_REFRESH_TRIGGER)

            # Verify the rank file on disk has the metadata
            cached = xhs_player_data.load_json(rank_file)
            self.assertEqual(cached["postmatch_metadata"]["target_date"], "2026-06-23")
            self.assertTrue(cached["postmatch_metadata"]["applied"])


if __name__ == "__main__":
    unittest.main()
