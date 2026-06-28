from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from unittest.mock import patch


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import backtest_fotmob_xg_shadow
import backtest_predictor
import fotmob_worldcup_xg
import one_click_predict
import prediction_snapshots
import worldcup_predictor


class FotMobXgPipelineTests(unittest.TestCase):
    def test_provider_mapping_is_complete_and_unique(self) -> None:
        mapping = fotmob_worldcup_xg.load_provider_mapping()
        validation = fotmob_worldcup_xg.validate_provider_mapping(mapping)
        self.assertEqual(validation["status"], "valid")
        self.assertEqual(validation["rows"], 48)

    def test_current_snapshot_normalizes_totals_per_match(self) -> None:
        mapping = {
            "teams": [
                {"code": "DE", "fotmob_id": 8570, "fotmob_name": "Germany"},
            ]
        }
        metadata = {"teams": [{"code": "DE"}]}
        with patch.object(worldcup_predictor, "load_team_metadata", return_value=metadata):
            payload = fotmob_worldcup_xg.build_current_snapshot(
                mapping,
                {"statsData": [{"teamId": 8570, "name": "Germany", "statValue": {"name": "expected_goals_team", "value": 4.2}, "substatValue": {"value": 7}, "rank": 3}]},
                {"statsData": [{"teamId": 8570, "name": "Germany", "statValue": {"name": "expected_goals_conceded_team", "value": 0.4}, "rank": 2}]},
                {"table": [{"data": {"tables": [{"table": {"all": [{"id": 8570, "played": 2}]}}]}}]},
                league_id=77,
                season_id=24254,
            )
        row = payload["teams"]["DE"]
        self.assertEqual(row["tournament_xg_for_per_match"], 2.1)
        self.assertEqual(row["tournament_xg_against_per_match"], 0.2)
        self.assertFalse(payload["applied_to_model"])
        self.assertEqual(payload["model_weight"], 0.0)

    def test_shadow_context_does_not_change_probabilities(self) -> None:
        home = worldcup_predictor.TeamInput("Germany", 1900, code="DE")
        away = worldcup_predictor.TeamInput("Japan", 1800, code="JP")
        params = worldcup_predictor.ModelParams()
        base_context = worldcup_predictor.build_match_context(home, away, {"match": {}, "home": {}, "away": {}}, {}, model_params=params)
        shadow_context = worldcup_predictor.build_match_context(
            home,
            away,
            {"match": {"fotmob_xg_shadow": {"mode": "shadow", "applied_to_model": False, "model_weight": 0.0}}, "home": {}, "away": {}},
            {},
            model_params=params,
        )
        baseline = worldcup_predictor.predict(home, away, True, context=base_context, model_params=params)
        shadow = worldcup_predictor.predict(home, away, True, context=shadow_context, model_params=params)
        self.assertEqual(baseline["probabilities_float"], shadow["probabilities_float"])
        self.assertEqual(baseline["expected_goals"], shadow["expected_goals"])

    def test_model_boundary_rejects_nonzero_or_applied_shadow(self) -> None:
        home = worldcup_predictor.TeamInput("Germany", 1900, code="DE")
        away = worldcup_predictor.TeamInput("Japan", 1800, code="JP")
        for shadow in (
            {"mode": "shadow", "applied_to_model": True, "model_weight": 0.0},
            {"mode": "shadow", "applied_to_model": False, "model_weight": 0.1},
        ):
            with self.subTest(shadow=shadow), self.assertRaises(ValueError):
                worldcup_predictor.build_match_context(
                    home,
                    away,
                    {"match": {"fotmob_xg_shadow": shadow}, "home": {}, "away": {}},
                    {},
                )

    def test_one_click_loads_shadow_by_canonical_code(self) -> None:
        teams = one_click_predict.ResolvedTeams(
            home=worldcup_predictor.TeamInput("Germany", 1900, code="DE"),
            away=worldcup_predictor.TeamInput("Japan", 1800, code="JP"),
            source=None,
            warning=None,
            elo_status="resolved",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xg.json"
            path.write_text(
                json.dumps({"source": "FotMob", "teams": {"DE": {"code": "DE"}, "JP": {"code": "JP"}}}),
                encoding="utf-8",
            )
            shadow = one_click_predict.load_fotmob_xg_shadow(str(path), teams)
        self.assertEqual(shadow["status"], "available")
        self.assertFalse(shadow["applied_to_model"])
        self.assertEqual(shadow["model_weight"], 0.0)

    def test_shadow_loader_strips_model_input_fields_and_source_flags(self) -> None:
        teams = one_click_predict.ResolvedTeams(
            home=worldcup_predictor.TeamInput("Germany", 1900, code="DE"),
            away=worldcup_predictor.TeamInput("Japan", 1800, code="JP"),
            source=None,
            warning=None,
            elo_status="resolved",
        )
        poisoned_row = {
            "code": "DE",
            "tournament_xg_for_per_match": 2.0,
            "recent_xg_for": 99.0,
            "recent_xg_against": 0.0,
            "recent_xg_matches": 99,
            "xg_delta": 10.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "xg.json"
            path.write_text(
                json.dumps(
                    {
                        "source": "FotMob",
                        "applied_to_model": True,
                        "model_weight": 0.75,
                        "teams": {"DE": poisoned_row, "JP": {**poisoned_row, "code": "JP"}},
                    }
                ),
                encoding="utf-8",
            )
            shadow = one_click_predict.load_fotmob_xg_shadow(str(path), teams)
        self.assertFalse(shadow["applied_to_model"])
        self.assertEqual(shadow["model_weight"], 0.0)
        self.assertNotIn("recent_xg_for", shadow["home"])
        self.assertNotIn("xg_delta", shadow["home"])

    def test_snapshot_windows_and_immutable_write(self) -> None:
        fixture = {"home": "Germany", "away": "Japan", "kickoff_label": "12:00"}
        now = datetime(2026, 6, 21, 10, 45, tzinfo=ZoneInfo("Asia/Shanghai"))
        stage = prediction_snapshots.classify_snapshot_stage(fixture, "2026-06-21", "Asia/Shanghai", now=now)
        self.assertEqual(stage["stage"], "t_minus_75")
        with tempfile.TemporaryDirectory() as tmp:
            prediction = Path(tmp) / "prediction.json"
            prediction.write_text(json.dumps({"probabilities_float": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2}}), encoding="utf-8")
            result = prediction_snapshots.write_snapshot(
                Path(tmp) / "snapshots",
                target_date="2026-06-21",
                fixture=fixture,
                row={"output": {"prediction": str(prediction)}},
                stage_info=stage,
                source_status={},
            )
            self.assertEqual(result["status"], "written")
            self.assertTrue(Path(result["path"]).exists())

    def test_snapshot_stage_requires_known_future_kickoff(self) -> None:
        zone = ZoneInfo("Asia/Shanghai")
        now = datetime(2026, 6, 21, 12, 0, tzinfo=zone)
        missing = prediction_snapshots.classify_snapshot_stage(
            {"home": "Germany", "away": "Japan"},
            "2026-06-21",
            "Asia/Shanghai",
            now=now,
        )
        started = prediction_snapshots.classify_snapshot_stage(
            {"home": "Germany", "away": "Japan", "kickoff_label": "12:00"},
            "2026-06-21",
            "Asia/Shanghai",
            now=now,
            override="t_minus_15",
        )
        self.assertEqual(missing["stage"], "outside_window")
        self.assertEqual(missing["reason"], "kickoff_time_missing")
        self.assertEqual(started["stage"], "outside_window")
        self.assertEqual(started["reason"], "kickoff_started")

    def test_snapshot_stage_boundaries_do_not_mislabel_gap_as_t_minus_1(self) -> None:
        zone = ZoneInfo("Asia/Shanghai")
        kickoff = datetime(2026, 6, 21, 12, 0, tzinfo=zone)

        def classify(minutes: int) -> str:
            return prediction_snapshots.classify_snapshot_stage(
                {"kickoff_label": "12:00"},
                "2026-06-21",
                "Asia/Shanghai",
                now=kickoff - timedelta(minutes=minutes),
            )["stage"]

        self.assertEqual(classify(15), "t_minus_15")
        self.assertEqual(classify(40), "t_minus_15")
        self.assertEqual(classify(51), "t_minus_75")
        self.assertEqual(classify(75), "t_minus_75")
        self.assertEqual(classify(300), "outside_window")
        self.assertEqual(classify(24 * 60), "t_minus_1")

    def test_historical_rows_do_not_share_xg_with_same_kickoff_bucket(self) -> None:
        history = [
            {"match_id": 1, "kickoff_utc": "2026-06-01T10:00:00Z", "date": "2026-06-01", "home_code": "DE", "away_code": "JP", "home_goals": 1, "away_goals": 0, "home_xg": 1.0, "away_xg": 0.5},
            {"match_id": 2, "kickoff_utc": "2026-06-02T10:00:00Z", "date": "2026-06-02", "home_code": "DE", "away_code": "BR", "home_goals": 1, "away_goals": 1, "home_xg": 8.0, "away_xg": 0.1},
            {"match_id": 3, "kickoff_utc": "2026-06-02T10:00:00+00:00", "date": "2026-06-02", "home_code": "JP", "away_code": "BR", "home_goals": 0, "away_goals": 1, "home_xg": 0.2, "away_xg": 1.2},
            {"match_id": 4, "kickoff_utc": "2026-06-03T10:00:00Z", "date": "2026-06-03", "home_code": "DE", "away_code": "JP", "home_goals": 2, "away_goals": 0, "home_xg": 1.5, "away_xg": 0.4},
        ]
        results = [
            backtest_predictor.ResultRow(row["date"], row["home_code"], row["away_code"], row["home_goals"], row["away_goals"], "WC", "US", 5, 1900, 1800)
            for row in history
        ]
        records, _ = backtest_fotmob_xg_shadow.historical_shadow_rows(history, results)
        final = next(row for row in records if row["match_id"] == 4)
        self.assertEqual(final["home_prior_matches"], 2)
        self.assertEqual(final["away_prior_matches"], 2)

    def test_result_join_preserves_direct_and_reverses_elo_orientation(self) -> None:
        direct = backtest_predictor.ResultRow("2026-06-02", "DE", "JP", 2, 1, "WC", "US", 5, 1910, 1790)
        reversed_row = backtest_predictor.ResultRow("2026-06-03", "JP", "DE", 1, 2, "WC", "US", 5, 1795, 1915)
        direct_match = {"date": "2026-06-02", "home_code": "DE", "away_code": "JP", "home_goals": 2, "away_goals": 1}
        reverse_match = {"date": "2026-06-02", "home_code": "DE", "away_code": "JP", "home_goals": 2, "away_goals": 1}
        direct_result = backtest_fotmob_xg_shadow.orient_result(direct_match, [direct])
        reverse_result = backtest_fotmob_xg_shadow.orient_result(reverse_match, [reversed_row])
        self.assertEqual(direct_result["join_orientation"], "direct")
        self.assertEqual(direct_result["date_adjustment_days"], 0)
        self.assertEqual(reverse_result["join_orientation"], "reverse")
        self.assertEqual(reverse_result["date_adjustment_days"], 1)
        self.assertEqual(reverse_result["home_elo_before"], 1920)
        self.assertEqual(reverse_result["away_elo_before"], 1790)

    def test_history_without_kickoff_is_excluded_from_chronology(self) -> None:
        history = [{"match_id": 1, "date": "2026-06-01", "home_code": "DE", "away_code": "JP", "home_goals": 1, "away_goals": 0, "home_xg": 1.0, "away_xg": 0.5}]
        records, unmatched = backtest_fotmob_xg_shadow.historical_shadow_rows(history, [])
        self.assertEqual(records, [])
        self.assertEqual(unmatched, [{"match_id": 1, "reason": "kickoff_missing_or_invalid"}])

    def test_promotion_requires_explicit_zero_weight_baseline(self) -> None:
        output = backtest_fotmob_xg_shadow.run_backtest(
            {"source": "FotMob", "matches": []},
            [],
            worldcup_predictor.ModelParams(),
            [0.1, 0.2],
            0,
        )
        self.assertFalse(output["promotion_eligible"])
        self.assertIn("zero-weight production baseline is missing", output["promotion_reasons"])

    def test_backtest_keeps_weight_zero_below_minimum_sample(self) -> None:
        history = {
            "source": "FotMob",
            "matches": [
                {"match_id": 1, "kickoff_utc": "2026-06-01T10:00:00Z", "date": "2026-06-01", "home_code": "DE", "away_code": "JP", "home_goals": 1, "away_goals": 0, "home_xg": 1.2, "away_xg": 0.5},
                {"match_id": 2, "kickoff_utc": "2026-06-10T10:00:00Z", "date": "2026-06-10", "home_code": "DE", "away_code": "JP", "home_goals": 2, "away_goals": 1, "home_xg": 1.8, "away_xg": 0.7},
            ],
        }
        results = [
            backtest_predictor.ResultRow("2026-06-01", "DE", "JP", 1, 0, "WC", "US", 5, 1905, 1795),
            backtest_predictor.ResultRow("2026-06-10", "DE", "JP", 2, 1, "WC", "US", 5, 1910, 1790),
        ]
        output = backtest_fotmob_xg_shadow.run_backtest(history, results, worldcup_predictor.ModelParams(), [0.0, 0.1], 60)
        self.assertFalse(output["promotion_eligible"])
        self.assertEqual(output["recommended_production_weight"], 0.0)


if __name__ == "__main__":
    unittest.main()
