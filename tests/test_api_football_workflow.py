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

import api_football_postmatch
import api_football_workflow_service


class ApiFootballWorkflowTests(unittest.TestCase):
    @staticmethod
    def snapshot(stage: str = "t_minus_15") -> dict:
        return {
            "stage": stage,
            "generated_at": "2026-06-21T18:45:00+00:00",
            "fixture": {"home": "Belgium", "away": "Iran", "api_football_fixture": 1489395},
            "prediction": {
                "workflow": {"api_football_fixture": 1489395},
                "calibrated_probabilities_float": {"home_win": 0.55, "draw": 0.25, "away_win": 0.20},
                "blended_probabilities_float": {"home_win": 0.58, "draw": 0.24, "away_win": 0.18},
                "market_implied_probabilities": {"home_win": "70%", "draw": "20%", "away_win": "10%"},
                "dynamic_market_weight_shadow": {
                    "status": "candidate_available",
                    "baseline_market_weight": 0.2,
                    "proposed_market_weight": 0.3,
                    "preblend_input_quality": {"tier": "medium"},
                    "candidate_probabilities_float": {"home_win": 0.60, "draw": 0.23, "away_win": 0.17},
                },
                "expected_goals": {"home": 1.6, "away": 0.9},
                "top_scores": [{"score": "1-0"}, {"score": "1-1"}, {"score": "0-0"}],
            },
        }

    def test_completed_match_collects_xg_red_cards_and_both_probability_families(self) -> None:
        item = {
            "fixture": {"id": 1489395, "date": "2026-06-21T19:00:00+00:00", "status": {"short": "FT"}},
            "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
            "goals": {"home": 0, "away": 0},
        }
        statistics = {
            "response": [
                {"team": {"name": "Belgium"}, "statistics": [{"type": "expected_goals", "value": "1.80"}]},
                {"team": {"name": "Iran"}, "statistics": [{"type": "expected_goals", "value": "0.63"}]},
            ]
        }
        events = {
            "response": [
                {"team": {"name": "Belgium"}, "type": "Card", "detail": "Red Card"},
                {"team": {"name": "Iran"}, "type": "Card", "detail": "Yellow Card"},
            ]
        }
        record = api_football_postmatch.completed_match_record(
            item,
            statistics,
            events,
            self.snapshot(),
            "snapshot.json",
            "Asia/Shanghai",
        )
        self.assertEqual(record["home_xg"], 1.8)
        self.assertEqual(record["away_xg"], 0.63)
        self.assertEqual(record["home_red_cards"], 1)
        self.assertEqual(record["evaluation"]["actual_outcome"], "draw")
        self.assertIsNotNone(record["evaluation"]["calibrated"])
        self.assertIsNotNone(record["evaluation"]["blended"])
        self.assertIsNotNone(record["evaluation"]["dynamic_market_weight_shadow"])
        self.assertEqual(record["evaluation"]["dynamic_market_weight_shadow_context"]["proposed_market_weight"], 0.3)

    def test_summary_tracks_home_favorite_50_60_draw_rate_and_sample_gate(self) -> None:
        evaluation = api_football_postmatch.evaluate_snapshot(self.snapshot(), 0, 0)
        matches = [{"evaluation": evaluation}]
        summary = api_football_postmatch.evaluation_summary(matches, 30, 100)
        self.assertEqual(summary["sample_status"], "insufficient_monitor_only")
        self.assertFalse(summary["auto_tuning_enabled"])
        self.assertEqual(summary["calibrated"]["home_favorite_50_60"]["draw_rate"], 1.0)
        self.assertEqual(summary["blended"]["home_favorite_50_60"]["draw_rate"], 1.0)
        self.assertEqual(summary["dynamic_market_weight_shadow"]["matches"], 1)
        self.assertEqual(summary["calibrated"]["favorite_calibration"][0]["bucket"], "50-60%")

    def test_summary_reports_each_available_snapshot_stage(self) -> None:
        stage_evaluations = {
            stage: api_football_postmatch.evaluate_snapshot(self.snapshot(stage), 0, 0)
            for stage in ("t_minus_1", "t_minus_75", "t_minus_15")
        }
        latest = stage_evaluations["t_minus_15"]
        summary = api_football_postmatch.evaluation_summary(
            [{"evaluation": latest, "stage_evaluations": stage_evaluations}],
            30,
            100,
        )
        self.assertEqual(set(summary["by_stage"]), {"t_minus_1", "t_minus_75", "t_minus_15"})
        self.assertEqual(summary["by_stage"]["t_minus_75"]["calibrated"]["matches"], 1)

    def test_recent_xg_uses_latest_completed_matches_from_each_team_perspective(self) -> None:
        matches = [
            {"fixture_id": 1, "kickoff": "2026-06-20T10:00:00+00:00", "home": "Spain", "away": "Iran", "home_xg": 2.0, "away_xg": 0.5},
            {"fixture_id": 2, "kickoff": "2026-06-21T10:00:00+00:00", "home": "Spain", "away": "Belgium", "home_xg": 1.0, "away_xg": 1.5},
        ]
        payload = api_football_postmatch.build_recent_xg(matches, 2)
        self.assertEqual(payload["teams"]["Spain"]["recent_xg_for"], 1.5)
        self.assertEqual(payload["teams"]["Spain"]["recent_xg_against"], 1.0)
        self.assertEqual(payload["teams"]["Iran"]["recent_xg_for"], 0.5)

    def test_t15_command_is_api_only_and_uses_one_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recent = root / "recent.json"
            recent.write_text("{}", encoding="utf-8")
            command = api_football_workflow_service.prediction_command(
                target_date="2026-06-22",
                timezone_name="Asia/Shanghai",
                fixture_id=1489395,
                recent_xg_file=recent,
                snapshot_root=root / "snapshots",
                window_out=root / "out",
            )
        self.assertIn("api-football", command)
        self.assertIn("--no-xhs-context", command)
        self.assertIn("--no-xhs-player-data", command)
        self.assertEqual(command[command.index("--fixture-id") + 1], "1489395")
        self.assertEqual(command[command.index("--snapshot-stage") + 1], "t_minus_15")

    def test_confirmed_lineups_require_two_complete_starting_elevens(self) -> None:
        complete = {
            "response": [
                {"team": {"name": "Belgium"}, "formation": "4-3-3", "startXI": [{}] * 11},
                {"team": {"name": "Iran"}, "formation": "4-4-2", "startXI": [{}] * 11},
            ]
        }
        incomplete = {"response": [{"team": {"name": "Belgium"}, "startXI": [{}] * 10}]}
        self.assertTrue(api_football_workflow_service.confirmed_lineups(complete)["confirmed"])
        self.assertFalse(api_football_workflow_service.confirmed_lineups(incomplete)["confirmed"])

    def test_lineup_completeness_reports_partial_and_missing_team(self) -> None:
        payload = {
            "response": [
                {"team": {"name": "Belgium"}, "formation": "4-3-3", "startXI": [{}] * 11},
            ]
        }
        result = api_football_workflow_service.confirmed_lineups(payload, ["Belgium", "Iran"])
        self.assertEqual(result["status"], "partial")
        self.assertFalse(result["lineup_confirmed"])
        self.assertEqual(result["missing_lineup_teams"], ["Iran"])

    def test_t5_fallback_forces_dry_run_with_partial_lineups(self) -> None:
        args = SimpleNamespace(
            snapshot_root="snapshots",
            recent_xg_file="missing-recent.json",
            window_out="window-out",
            league_id=1,
            season=2026,
            date="2026-06-22",
            timezone="Asia/Shanghai",
            api_football_key="key",
            dry_run=True,
        )
        fixture_payload = {
            "response": [
                {
                    "fixture": {"id": 42, "date": "2026-06-22T01:00:00Z", "status": {"short": "NS"}},
                    "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
                    "league": {"id": 1, "season": 2026},
                }
            ]
        }
        lineups = {"response": [{"team": {"name": "Belgium"}, "startXI": [{}] * 11}]}
        stage = {"stage": "t_minus_15", "minutes_to_kickoff": 4.5, "kickoff": "2026-06-22T09:00:00+08:00"}
        with (
            patch.object(api_football_workflow_service.prediction_snapshots, "classify_snapshot_stage", return_value=stage),
            patch.object(api_football_workflow_service, "t15_snapshot_exists", return_value=False),
            patch.object(api_football_workflow_service.predictor, "api_football_get", return_value=lineups),
        ):
            rows = api_football_workflow_service.service_t15(args, fixture_payload)
        self.assertEqual(rows[0]["snapshot_trigger"], "t_minus_5_fallback")
        self.assertEqual(rows[0]["lineup_status"], "partial")
        self.assertFalse(rows[0]["lineup_confirmed"])
        self.assertIn("--snapshot-trigger", rows[0]["command"])

    def test_t15_waits_before_fallback_deadline(self) -> None:
        args = SimpleNamespace(
            snapshot_root="snapshots",
            recent_xg_file="missing-recent.json",
            window_out="window-out",
            league_id=1,
            season=2026,
            date="2026-06-22",
            timezone="Asia/Shanghai",
            api_football_key="key",
            dry_run=True,
        )
        fixture_payload = {
            "response": [
                {
                    "fixture": {"id": 42, "date": "2026-06-22T01:00:00Z", "status": {"short": "NS"}},
                    "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
                    "league": {"id": 1, "season": 2026},
                }
            ]
        }
        stage = {"stage": "t_minus_15", "minutes_to_kickoff": 10.0, "kickoff": "2026-06-22T09:00:00+08:00"}
        with (
            patch.object(api_football_workflow_service.prediction_snapshots, "classify_snapshot_stage", return_value=stage),
            patch.object(api_football_workflow_service, "t15_snapshot_exists", return_value=False),
            patch.object(api_football_workflow_service.predictor, "api_football_get", return_value={"response": []}),
        ):
            rows = api_football_workflow_service.service_t15(args, fixture_payload)
        self.assertEqual(rows[0]["status"], "waiting_for_confirmed_lineups")

    def test_competition_filter_excludes_unrelated_daily_fixtures(self) -> None:
        world_cup = {"league": {"id": 1, "season": 2026}}
        unrelated = {"league": {"id": 39, "season": 2026}}
        self.assertTrue(api_football_postmatch.is_target_competition(world_cup, 1, 2026))
        self.assertFalse(api_football_postmatch.is_target_competition(unrelated, 1, 2026))

    def test_select_snapshot_prefers_t15_over_earlier_stages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for stage, generated in (("t_minus_1", "2026-06-21T10:00:00+00:00"), ("t_minus_15", "2026-06-21T18:45:00+00:00")):
                path = root / "2026-06-22" / "Belgium_vs_Iran" / stage / f"{stage}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = self.snapshot(stage)
                payload["generated_at"] = generated
                path.write_text(json.dumps(payload), encoding="utf-8")
            selected, path = api_football_postmatch.select_snapshot(
                root,
                "2026-06-22",
                1489395,
                "Belgium",
                "Iran",
                "2026-06-21T19:00:00+00:00",
            )
        self.assertEqual(selected["stage"], "t_minus_15")
        self.assertIn("t_minus_15", path)

    def test_select_snapshots_keeps_latest_pre_kickoff_snapshot_per_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshots = (
                ("t_minus_1", "2026-06-21T10:00:00+00:00", "early.json"),
                ("t_minus_1", "2026-06-21T11:00:00+00:00", "latest.json"),
                ("t_minus_75", "2026-06-21T17:45:00+00:00", "t75.json"),
            )
            for stage, generated, filename in snapshots:
                path = root / "2026-06-22" / "Belgium_vs_Iran" / stage / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = self.snapshot(stage)
                payload["generated_at"] = generated
                path.write_text(json.dumps(payload), encoding="utf-8")
            selected = api_football_postmatch.select_snapshots_by_stage(
                root,
                "2026-06-22",
                1489395,
                "Belgium",
                "Iran",
                "2026-06-21T19:00:00+00:00",
            )
        self.assertEqual(set(selected), {"t_minus_1", "t_minus_75"})
        self.assertTrue(selected["t_minus_1"]["path"].endswith("latest.json"))


if __name__ == "__main__":
    unittest.main()
