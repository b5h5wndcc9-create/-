from __future__ import annotations

import json
import copy
import hashlib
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

    def test_postmatch_evaluation_does_not_modify_shadow_snapshot_fields(self) -> None:
        snapshot = self.snapshot()
        snapshot["inputs"] = {"lineup_projection": {"home": [], "away": []}, "lineup_projection_coverage": {}}
        snapshot["shadow_predictions"] = {"lineup_shadow_v1": {"enabled": True, "readiness": "collecting_only"}}
        before = copy.deepcopy(snapshot)
        api_football_postmatch.evaluate_snapshot(snapshot, 0, 0)
        self.assertEqual(snapshot, before)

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

    def test_xhs_refresh_waits_until_all_target_matches_complete(self) -> None:
        with patch.object(api_football_postmatch.xhs_player_data, "refresh_player_data") as refresh:
            result = api_football_postmatch.refresh_xhs_player_data_after_completed_day(
                target_date="2026-06-23",
                enabled=True,
                all_completed=False,
                target_fixtures=2,
                completed_fixtures=1,
                incomplete_fixtures=[{"fixture_id": 2, "status": "NS"}],
                previous_refreshes={},
                rank_file=Path("rank.json"),
                profiles_file=Path("profiles.json"),
                cache_hours=24.0,
            )
        self.assertEqual(result["status"], "skipped_waiting_for_completed_day")
        self.assertFalse(result["applied"])
        refresh.assert_not_called()

    def test_xhs_refresh_runs_once_per_completed_date(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(
                api_football_postmatch.xhs_player_data,
                "refresh_player_data",
                return_value={"status": "refreshed", "applied": True},
            ) as refresh:
                result = api_football_postmatch.refresh_xhs_player_data_after_completed_day(
                    target_date="2026-06-23",
                    enabled=True,
                    all_completed=True,
                    target_fixtures=2,
                    completed_fixtures=2,
                    incomplete_fixtures=[],
                    previous_refreshes={},
                    rank_file=root / "rank.json",
                    profiles_file=root / "profiles.json",
                    cache_hours=24.0,
                )
        self.assertEqual(result["status"], "refreshed")
        self.assertEqual(result["trigger"], api_football_postmatch.xhs_player_data.POSTMATCH_REFRESH_TRIGGER)
        refresh.assert_called_once()
        self.assertTrue(refresh.call_args.kwargs["force"])

        skipped = api_football_postmatch.refresh_xhs_player_data_after_completed_day(
            target_date="2026-06-23",
            enabled=True,
            all_completed=True,
            target_fixtures=2,
            completed_fixtures=2,
            incomplete_fixtures=[],
            previous_refreshes={"2026-06-23": {"status": "refreshed", "applied": True}},
            rank_file=Path("rank.json"),
            profiles_file=Path("profiles.json"),
            cache_hours=24.0,
        )
        self.assertEqual(skipped["status"], "skipped_already_refreshed_for_date")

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

    def test_prediction_command_accepts_explicit_snapshot_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = api_football_workflow_service.prediction_command(
                target_date="2026-06-22",
                timezone_name="Asia/Shanghai",
                fixture_id=1489395,
                recent_xg_file=root / "missing.json",
                snapshot_root=root / "snapshots",
                window_out=root / "out",
                snapshot_stage="t_minus_75",
            )
        self.assertEqual(command[command.index("--snapshot-stage") + 1], "t_minus_75")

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
            patch.object(api_football_workflow_service, "snapshot_exists", return_value=False),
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
            patch.object(api_football_workflow_service, "snapshot_exists", return_value=False),
            patch.object(api_football_workflow_service.predictor, "api_football_get", return_value={"response": []}),
        ):
            rows = api_football_workflow_service.service_t15(args, fixture_payload)
        self.assertEqual(rows[0]["status"], "waiting_for_confirmed_lineups")

    def test_explicit_t75_dry_run_does_not_wait_for_confirmed_lineups(self) -> None:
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
            snapshot_stage="t_minus_75",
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
        stage = {"stage": "t_minus_75", "minutes_to_kickoff": 75.0, "kickoff": "2026-06-22T09:00:00+08:00"}
        with (
            patch.object(api_football_workflow_service.prediction_snapshots, "classify_snapshot_stage", return_value=stage),
            patch.object(api_football_workflow_service, "snapshot_exists", return_value=False),
            patch.object(api_football_workflow_service.predictor, "api_football_get", side_effect=AssertionError("early stages must not wait on lineups")),
        ):
            rows = api_football_workflow_service.service_t15(args, fixture_payload)
        self.assertEqual(rows[0]["status"], "dry_run_ready")
        self.assertEqual(rows[0]["lineup_status"], "not_required_for_stage")
        self.assertEqual(rows[0]["command"][rows[0]["command"].index("--snapshot-stage") + 1], "t_minus_75")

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

    def test_expected_fixture_ids_from_snapshots_collects_all_fixture_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Write two snapshots with different fixture ids
            for fid, home, away in ((42, "Spain", "Saudi Arabia"), (99, "Belgium", "Iran")):
                snapshot = self.snapshot("t_minus_15")
                snapshot["fixture"]["api_football_fixture"] = fid
                snapshot["fixture"]["home"] = home
                snapshot["fixture"]["away"] = away
                path = root / "2026-06-22" / f"{home}_vs_{away}" / "t_minus_15" / "snapshot.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(snapshot), encoding="utf-8")
            expected = api_football_postmatch.expected_fixture_ids_from_snapshots(root, "2026-06-22")
        self.assertEqual(expected, {42, 99})

    def test_expected_fixture_ids_handles_workflow_fixture_id_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = {
                "fixture": {"home": "Belgium", "away": "Iran"},
                "prediction": {"workflow": {"api_football_fixture": 1489395}},
            }
            path = root / "2026-06-22" / "Belgium_vs_Iran" / "t_minus_15" / "s.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(snapshot), encoding="utf-8")
            expected = api_football_postmatch.expected_fixture_ids_from_snapshots(root, "2026-06-22")
        self.assertEqual(expected, {1489395})

    def test_postmatch_gate_blocks_when_expected_fixture_ids_missing_from_provider(self) -> None:
        """When prediction snapshots reference fixture ids that the provider
        response does not include, the postmatch gate must not trigger a refresh."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Write a snapshot expecting fixture 1489395
            snapshot = self.snapshot("t_minus_15")
            snapshot["fixture"]["api_football_fixture"] = 1489395
            path = root / "2026-06-23" / "Belgium_vs_Iran" / "t_minus_15" / "s.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(snapshot), encoding="utf-8")

            with patch.object(
                api_football_postmatch.xhs_player_data,
                "refresh_player_data",
                side_effect=AssertionError("must not refresh when expected fixtures are missing"),
            ) as refresh:
                result = api_football_postmatch.refresh_xhs_player_data_after_completed_day(
                    target_date="2026-06-23",
                    enabled=True,
                    all_completed=False,  # gate blocked because expected ids missing
                    target_fixtures=1,
                    completed_fixtures=0,
                    incomplete_fixtures=[],
                    previous_refreshes={},
                    rank_file=root / "rank.json",
                    profiles_file=root / "profiles.json",
                    cache_hours=24.0,
                    gate_audit={
                        "status": "incomplete",
                        "reason": "expected_fixtures_missing_from_provider_response",
                        "missing_expected_fixture_ids": [1489395],
                    },
                )
            self.assertEqual(result["status"], "skipped_waiting_for_completed_day")
            self.assertFalse(result["applied"])
            self.assertEqual(result["gate_audit"]["missing_expected_fixture_ids"], [1489395])
            refresh.assert_not_called()

    def test_xhs_refresh_passes_postmatch_meta_to_refresh_player_data(self) -> None:
        """refresh_xhs_player_data_after_completed_day must embed
        postmatch metadata when calling refresh_player_data so the rank
        file carries provenance."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(
                api_football_postmatch.xhs_player_data,
                "refresh_player_data",
                return_value={"status": "refreshed", "applied": True},
            ) as refresh:
                result = api_football_postmatch.refresh_xhs_player_data_after_completed_day(
                    target_date="2026-06-23",
                    enabled=True,
                    all_completed=True,
                    target_fixtures=2,
                    completed_fixtures=2,
                    incomplete_fixtures=[],
                    previous_refreshes={},
                    rank_file=root / "rank.json",
                    profiles_file=root / "profiles.json",
                    cache_hours=24.0,
                )
        self.assertEqual(result["status"], "refreshed")
        self.assertTrue(result["applied"])
        refresh.assert_called_once()
        # Verify postmatch_meta was passed
        call_kwargs = refresh.call_args.kwargs
        self.assertTrue(call_kwargs["force"])
        self.assertIn("postmatch_meta", call_kwargs)
        pm = call_kwargs["postmatch_meta"]
        self.assertEqual(pm["target_date"], "2026-06-23")
        self.assertEqual(pm["trigger"], api_football_postmatch.xhs_player_data.POSTMATCH_REFRESH_TRIGGER)
        self.assertTrue(pm["applied"])


    def test_collect_date_blocks_xhs_refresh_when_expected_fixture_ids_missing(self) -> None:
        """collect_date must compute missing expected fixture ids from snapshots
        and block XHS refresh when the provider returns a fixture whose id does
        not match any snapshot-expected id."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Write a snapshot expecting fixture 1489395
            snapshot = self.snapshot("t_minus_15")
            snapshot["fixture"]["api_football_fixture"] = 1489395
            snapshot_path = root / "snapshots" / "2026-06-23" / "Belgium_vs_Iran" / "t_minus_15" / "s.json"
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")

            # Provider returns a completed fixture with id 99999 (mismatch)
            fixtures_response = {
                "response": [
                    {
                        "fixture": {"id": 99999, "date": "2026-06-23T19:00:00+00:00", "status": {"short": "FT"}},
                        "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
                        "goals": {"home": 0, "away": 0},
                        "league": {"id": 1, "season": 2026},
                    }
                ]
            }
            statistics_response = {
                "response": [
                    {"team": {"name": "Belgium"}, "statistics": [{"type": "expected_goals", "value": "1.80"}]},
                    {"team": {"name": "Iran"}, "statistics": [{"type": "expected_goals", "value": "0.63"}]},
                ]
            }
            events_response = {"response": []}

            def mock_api_football_get(endpoint, api_key, params, cache_hours):
                if endpoint == "fixtures":
                    return fixtures_response
                if endpoint == "fixtures/statistics":
                    return statistics_response
                if endpoint == "fixtures/events":
                    return events_response
                raise AssertionError(f"unexpected endpoint: {endpoint}")

            ledger = root / "ledger.json"
            recent_xg = root / "recent_xg.json"
            rank_file = root / "rank.json"
            profiles_file = root / "profiles.json"
            rank_file.write_text("{}", encoding="utf-8")
            profiles_file.write_text("{}", encoding="utf-8")

            with patch.object(
                api_football_postmatch.predictor, "api_football_get", side_effect=mock_api_football_get
            ), patch.object(
                api_football_postmatch.xhs_player_data,
                "refresh_player_data",
                side_effect=AssertionError("must not refresh when expected fixtures are missing"),
            ) as refresh:
                result = api_football_postmatch.collect_date(
                    target_date="2026-06-23",
                    timezone_name="Asia/Shanghai",
                    api_key="test-key",
                    cache_hours=0,
                    snapshot_root=root / "snapshots",
                    ledger_path=ledger,
                    recent_xg_path=recent_xg,
                    rolling_window=6,
                    monitor_min_sample=30,
                    tuning_min_sample=100,
                    league_id=1,
                    season=2026,
                    refresh_xhs_players=True,
                    xhs_rank_file=rank_file,
                    xhs_player_profiles_file=profiles_file,
                    xhs_player_cache_hours=24.0,
                )

            xhs_refresh = result["xhs_player_refresh"]
            self.assertEqual(xhs_refresh["status"], "skipped_waiting_for_completed_day")
            self.assertFalse(xhs_refresh["applied"])
            self.assertEqual(xhs_refresh["gate_audit"]["reason"], "expected_fixtures_missing_from_provider_response")
            self.assertEqual(xhs_refresh["gate_audit"]["missing_expected_fixture_ids"], [1489395])
            refresh.assert_not_called()

    def test_collect_date_blocks_xhs_refresh_without_expected_fixture_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_response = {
                "response": [
                    {
                        "fixture": {"id": 1489395, "date": "2026-06-23T19:00:00+00:00", "status": {"short": "FT"}},
                        "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
                        "goals": {"home": 0, "away": 0},
                        "league": {"id": 1, "season": 2026},
                    }
                ]
            }
            statistics_response = {
                "response": [
                    {"team": {"name": "Belgium"}, "statistics": [{"type": "expected_goals", "value": "1.80"}]},
                    {"team": {"name": "Iran"}, "statistics": [{"type": "expected_goals", "value": "0.63"}]},
                ]
            }

            def mock_api_football_get(endpoint, api_key, params, cache_hours):
                if endpoint == "fixtures":
                    return fixtures_response
                if endpoint == "fixtures/statistics":
                    return statistics_response
                if endpoint == "fixtures/events":
                    return {"response": []}
                raise AssertionError(f"unexpected endpoint: {endpoint}")

            with patch.object(
                api_football_postmatch.predictor, "api_football_get", side_effect=mock_api_football_get
            ), patch.object(
                api_football_postmatch.xhs_player_data,
                "refresh_player_data",
                side_effect=AssertionError("must not refresh without expected fixture ids"),
            ) as refresh:
                result = api_football_postmatch.collect_date(
                    target_date="2026-06-23",
                    timezone_name="Asia/Shanghai",
                    api_key="test-key",
                    cache_hours=0,
                    snapshot_root=root / "empty_snapshots",
                    ledger_path=root / "ledger.json",
                    recent_xg_path=root / "recent_xg.json",
                    rolling_window=6,
                    monitor_min_sample=30,
                    tuning_min_sample=100,
                    league_id=1,
                    season=2026,
                    refresh_xhs_players=True,
                    xhs_rank_file=root / "rank.json",
                    xhs_player_profiles_file=root / "profiles.json",
                    xhs_player_cache_hours=24.0,
                )

            xhs_refresh = result["xhs_player_refresh"]
            self.assertEqual(xhs_refresh["status"], "skipped_waiting_for_completed_day")
            self.assertFalse(xhs_refresh["applied"])
            self.assertEqual(xhs_refresh["gate_audit"]["reason"], "no_expected_fixture_list_from_prediction_snapshots")
            self.assertTrue(xhs_refresh["gate_audit"]["all_completed_from_provider"])
            refresh.assert_not_called()

    def test_collect_date_keeps_match_when_events_detail_times_out(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures_response = {
                "response": [
                    {
                        "fixture": {"id": 1489404, "date": "2026-06-24T01:00:00+08:00", "status": {"short": "FT"}},
                        "teams": {"home": {"name": "Portugal"}, "away": {"name": "Uzbekistan"}},
                        "goals": {"home": 5, "away": 0},
                        "league": {"id": 1, "season": 2026},
                    }
                ]
            }
            statistics_response = {
                "response": [
                    {"team": {"name": "Portugal"}, "statistics": [{"type": "expected_goals", "value": "2.40"}]},
                    {"team": {"name": "Uzbekistan"}, "statistics": [{"type": "expected_goals", "value": "0.30"}]},
                ]
            }

            def mock_api_football_get(endpoint, api_key, params, cache_hours):
                if endpoint == "fixtures":
                    return fixtures_response
                if endpoint == "fixtures/statistics":
                    return statistics_response
                if endpoint == "fixtures/events":
                    raise TimeoutError("events timed out")
                raise AssertionError(f"unexpected endpoint: {endpoint}")

            with patch.object(api_football_postmatch.predictor, "api_football_get", side_effect=mock_api_football_get):
                result = api_football_postmatch.collect_date(
                    target_date="2026-06-24",
                    timezone_name="Asia/Shanghai",
                    api_key="test-key",
                    cache_hours=0,
                    snapshot_root=root / "empty_snapshots",
                    ledger_path=root / "ledger.json",
                    recent_xg_path=root / "recent_xg.json",
                    rolling_window=6,
                    monitor_min_sample=30,
                    tuning_min_sample=100,
                    league_id=1,
                    season=2026,
                    refresh_xhs_players=False,
                )

            self.assertEqual(result["completed_matches_collected"], 1)
            ledger = json.loads((root / "ledger.json").read_text(encoding="utf-8"))
            match = ledger["matches"][0]
            self.assertEqual(match["fixture_id"], 1489404)
            self.assertEqual(match["home_xg"], 2.4)
            self.assertEqual(match["detail_fetch_status"]["statistics"], "loaded")
            self.assertEqual(match["detail_fetch_status"]["events"], "failed")
            self.assertEqual(match["detail_fetch_status"]["errors"][0]["endpoint"], "fixtures/events")

    def test_snapshot_sha256_unchanged_after_postmatch_and_predict_not_called(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = self.snapshot("t_minus_15")
            snapshot["schema_version"] = 2
            snapshot["generated_at"] = "2026-06-23T10:00:00+00:00"
            snapshot["captured_at"] = "2026-06-23T10:00:00+00:00"
            snapshot["fixture"] = {
                "home": "Belgium",
                "away": "Iran",
                "date": "2026-06-24",
                "api_football_fixture": 42,
            }
            snapshot["scheduled_offset_minutes"] = 15
            snapshot["data_as_of"] = "2026-06-23T10:00:00+00:00"
            snapshot["stage_validation"] = {
                "status": "valid",
                "observed_offset_minutes": 15,
                "target_stage": "t_minus_15",
                "validated_at": "2026-06-23T10:00:00+00:00",
            }
            snapshot["excluded_from_backtest"] = False
            snapshot["exclusion_reason"] = None
            snapshot["inputs"] = {"lineup_projection": {"home": [], "away": []}, "lineup_projection_coverage": {}}
            snapshot["shadow_predictions"] = {"lineup_shadow_v1": {"enabled": True}}
            snapshot_path = root / "snapshots" / "2026-06-24" / "Belgium_vs_Iran" / "t_minus_15" / "snapshot.json"
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
            before_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()

            fixtures_response = {
                "response": [
                    {
                        "fixture": {"id": 42, "date": "2026-06-24T01:00:00+08:00", "status": {"short": "FT"}},
                        "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
                        "goals": {"home": 1, "away": 0},
                        "league": {"id": 1, "season": 2026},
                    }
                ]
            }
            statistics_response = {
                "response": [
                    {"team": {"name": "Belgium"}, "statistics": [{"type": "expected_goals", "value": "1.20"}]},
                    {"team": {"name": "Iran"}, "statistics": [{"type": "expected_goals", "value": "0.40"}]},
                ]
            }

            def mock_api_football_get(endpoint, api_key, params, cache_hours):
                if endpoint == "fixtures":
                    return fixtures_response
                if endpoint == "fixtures/statistics":
                    return statistics_response
                if endpoint == "fixtures/events":
                    return {"response": []}
                raise AssertionError(f"unexpected endpoint: {endpoint}")

            with patch.object(api_football_postmatch.predictor, "api_football_get", side_effect=mock_api_football_get), patch.object(
                api_football_postmatch.predictor,
                "predict",
                side_effect=AssertionError("postmatch must not regenerate predictions"),
            ):
                api_football_postmatch.collect_date(
                    target_date="2026-06-24",
                    timezone_name="Asia/Shanghai",
                    api_key="test-key",
                    cache_hours=0,
                    snapshot_root=root / "snapshots",
                    ledger_path=root / "ledger.json",
                    recent_xg_path=root / "recent_xg.json",
                    rolling_window=6,
                    monitor_min_sample=30,
                    tuning_min_sample=100,
                    league_id=1,
                    season=2026,
                    refresh_xhs_players=False,
                )

            after_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        self.assertEqual(before_sha, after_sha)


if __name__ == "__main__":
    unittest.main()
