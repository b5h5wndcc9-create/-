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
import predict_tomorrow_matches
import predict_today_matches
import tune_model_params
import worldcup_predictor


class PredictionGuardrailTests(unittest.TestCase):
    @staticmethod
    def context_with_recent_xg() -> worldcup_predictor.MatchContext:
        return worldcup_predictor.MatchContext(
            summary={
                "recent_xg_context": {
                    "home_weight": 0.25,
                    "away_weight": 0.25,
                }
            }
        )

    def test_market_direction_conflict_caps_confidence_at_c(self) -> None:
        report = worldcup_predictor.data_quality_report(
            self.context_with_recent_xg(),
            live_odds={"home_win": 2.0, "draw": 3.0, "away_win": 4.0},
            model_probabilities={"home_win": 0.65, "draw": 0.20, "away_win": 0.15},
            market_probabilities={"home_win": 0.25, "draw": 0.25, "away_win": 0.50},
            favorite_gap=0.45,
            probability_status="calibrated",
        )
        self.assertFalse(report["model_market_direction_aligned"])
        self.assertEqual(report["confidence_grade"], "C")

    def test_fatigue_is_shadow_only_by_default_and_explicit_in_backtests(self) -> None:
        home = worldcup_predictor.TeamInput("Germany", 1900.0, code="DE")
        away = worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR")
        context_data = {
            "home": {"rest_days": 2},
            "away": {"rest_days": 5},
        }
        shadow = worldcup_predictor.build_match_context(home, away, context_data, {})
        applied = worldcup_predictor.build_match_context(
            home,
            away,
            context_data,
            {},
            apply_fatigue=True,
        )
        audit = shadow.summary["fatigue_context"]
        self.assertEqual(audit["mode"], "shadow")
        self.assertFalse(audit["applied_to_model"])
        self.assertEqual(audit["model_weight"], 0.0)
        self.assertEqual(audit["home_elo_delta"], 0.0)
        self.assertEqual(audit["candidate_home_elo_delta"], -15.0)
        self.assertNotEqual(applied.home_elo_delta, shadow.home_elo_delta)
        self.assertTrue(applied.summary["fatigue_context"]["applied_to_model"])

    def test_aligned_market_keeps_existing_confidence_grade(self) -> None:
        report = worldcup_predictor.data_quality_report(
            self.context_with_recent_xg(),
            live_odds={"home_win": 2.0, "draw": 3.0, "away_win": 4.0},
            model_probabilities={"home_win": 0.65, "draw": 0.20, "away_win": 0.15},
            market_probabilities={"home_win": 0.55, "draw": 0.25, "away_win": 0.20},
            favorite_gap=0.45,
            probability_status="calibrated",
        )
        self.assertTrue(report["model_market_direction_aligned"])
        self.assertEqual(report["confidence_grade"], "B")

    def test_audit_command_redacts_keys_without_mutating_execution_command(self) -> None:
        command = [
            "python",
            "one_click_predict.py",
            "--api-football-key",
            "api-secret",
            "--football-data-key",
            "football-secret",
            "--the-odds-api-key=odds-secret",
            "--pretty",
        ]
        redacted = predict_today_matches.redact_command(command)
        self.assertEqual(command[3], "api-secret")
        self.assertEqual(command[5], "football-secret")
        self.assertEqual(redacted[3], "***REDACTED***")
        self.assertEqual(redacted[5], "***REDACTED***")
        self.assertEqual(redacted[6], "--the-odds-api-key=***REDACTED***")
        self.assertNotIn("api-secret", redacted)
        self.assertNotIn("football-secret", redacted)
        self.assertNotIn("--the-odds-api-key=odds-secret", redacted)

    def test_no_xhs_context_does_not_reuse_local_xhs_file(self) -> None:
        args = SimpleNamespace(
            manual_context_file=None,
            no_xhs_context=True,
            xhs_context_file="scripts/today_context.latest.json",
        )
        self.assertIsNone(predict_today_matches.prediction_context_source(args))

    def test_manual_context_remains_available_when_xhs_is_disabled(self) -> None:
        args = SimpleNamespace(
            manual_context_file="manual.json",
            no_xhs_context=True,
            xhs_context_file="scripts/today_context.latest.json",
        )
        self.assertEqual(predict_today_matches.prediction_context_source(args), "manual.json")

    def test_fixture_id_filter_keeps_only_requested_api_fixture(self) -> None:
        fixtures = [
            {"home": "Spain", "away": "Saudi Arabia", "api_football_fixture": 1489397},
            {"home": "Belgium", "away": "Iran", "api_football_fixture": 1489395},
        ]
        filtered = predict_today_matches.filter_fixture_id(fixtures, 1489395)
        self.assertEqual([(row["home"], row["away"]) for row in filtered], [("Belgium", "Iran")])

    def test_provider_name_matching_handles_aliases_and_accents(self) -> None:
        self.assertTrue(worldcup_predictor.names_match("Ivory Coast", "Côte d'Ivoire"))
        self.assertTrue(worldcup_predictor.names_match("Curaçao", "Curacao"))

    def test_api_fixture_lookup_uses_adjacent_dates_only_after_exact_date_miss(self) -> None:
        requested_dates = []

        def fake_get(endpoint, api_key, params, cache_hours):
            requested_dates.append(params["date"])
            if params["date"] == "2026-06-22":
                return {
                    "response": [
                        {
                            "fixture": {"id": 42},
                            "teams": {"home": {"name": "Belgium"}, "away": {"name": "Iran"}},
                        }
                    ]
                }
            return {"response": []}

        with patch.object(worldcup_predictor, "api_football_get", side_effect=fake_get):
            fixture_id = worldcup_predictor.api_football_find_fixture(
                "key", "Belgium", "Iran", "2026-06-21", "Asia/Shanghai"
            )

        self.assertEqual(fixture_id, 42)
        self.assertEqual(requested_dates, ["2026-06-21", "2026-06-20", "2026-06-22"])

    def test_batch_defaults_to_canonical_recent_xg_snapshot(self) -> None:
        with patch.object(sys, "argv", ["predict_today_matches.py"]):
            args = predict_today_matches.parse_args()
        self.assertEqual(Path(args.recent_xg_file).resolve(), predict_today_matches.DEFAULT_RECENT_XG_FILE.resolve())
        self.assertFalse(args.refresh_xhs_player_data)

    def test_batch_uses_xhs_postmatch_cache_by_default_without_refresh(self) -> None:
        with patch.object(sys, "argv", ["predict_today_matches.py"]):
            args = predict_today_matches.parse_args()
        with patch.object(
            predict_today_matches.xhs_player_data,
            "cached_player_data_status",
            return_value={"status": "postmatch_cache", "applied": True},
        ) as cache_status, patch.object(
            predict_today_matches.xhs_player_data,
            "refresh_player_data",
            side_effect=AssertionError("pre-match should not refresh XHS player data"),
        ):
            result = predict_today_matches.refresh_xhs_player_data(args)
        self.assertEqual(result["status"], "postmatch_cache")
        self.assertTrue(result["applied"])
        cache_status.assert_called_once()
        self.assertEqual(cache_status.call_args.kwargs["prediction_date"], args.date)

    def test_xhs_context_refresh_omits_rank_data_when_player_refresh_deferred(self) -> None:
        args = SimpleNamespace(
            no_xhs_context=False,
            manual_context_file=None,
            xhs_context_file="context.json",
            xhs_schedule_url="https://example.invalid/xhs",
            xhs_rank_file="rank.json",
        )
        player_status = {"status": "missing_postmatch_cache", "applied": False}
        with patch.object(predict_today_matches.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "{}"
            result = predict_today_matches.refresh_xhs_context(args, player_status)
        cmd = run.call_args[0][0]
        self.assertIn("--no-rank-data", cmd)
        self.assertNotIn("--rank-file", cmd)
        self.assertEqual(result["status"], "loaded")

    def test_xhs_context_refresh_passes_rank_file_when_player_data_applied(self) -> None:
        args = SimpleNamespace(
            no_xhs_context=False,
            manual_context_file=None,
            xhs_context_file="context.json",
            xhs_schedule_url="https://example.invalid/xhs",
            xhs_rank_file="rank.json",
        )
        player_status = {"status": "postmatch_cache", "applied": True}
        with patch.object(predict_today_matches.subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "{}"
            result = predict_today_matches.refresh_xhs_context(args, player_status)
        cmd = run.call_args[0][0]
        self.assertIn("--rank-file", cmd)
        self.assertNotIn("--no-rank-data", cmd)
        self.assertEqual(result["status"], "loaded")

    def test_one_click_defers_xhs_player_refresh_by_default(self) -> None:
        with patch.object(sys, "argv", ["one_click_predict.py", "France", "Iraq"]):
            args = one_click_predict.parse_args()
        self.assertFalse(args.refresh_xhs_player_data)

    def test_one_click_passes_fixture_date_to_cached_xhs_player_status(self) -> None:
        result = {
            "workflow": {},
            "data_quality": {"confidence_grade": "C"},
            "top_scores": [{"score": "1-0", "probability": "20.0%"}],
            "score_recommendation": {},
            "expected_goals": {"home": 1.0, "away": 0.8},
            "raw_probabilities": {},
        }
        teams = one_click_predict.ResolvedTeams(
            home=worldcup_predictor.TeamInput("France", 1900, code="FR"),
            away=worldcup_predictor.TeamInput("Iraq", 1500, code="IQ"),
            source={"date": "2026-06-24"},
            warning=None,
            elo_status="resolved",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            argv = [
                "one_click_predict.py",
                "France",
                "Iraq",
                "--out-dir",
                tmp_dir,
                "--skip-team-profiles",
                "--api-football-date",
                "2026-06-24",
            ]
            with patch.object(sys, "argv", argv), patch.object(one_click_predict, "resolve_teams", return_value=teams), patch.object(
                one_click_predict, "collect_news_context", return_value=({"match": {}}, [], SimpleNamespace(write_report=lambda *args, **kwargs: None))
            ), patch.object(one_click_predict, "load_worldcup_team_drilldown", return_value={}), patch(
                "builtins.print"
            ), patch.object(one_click_predict, "prepare_scrapling_recent_xg", return_value=(None, {"status": "disabled"})), patch.object(
                one_click_predict, "load_recent_xg_context", return_value={}
            ), patch.object(one_click_predict, "load_manual_context", return_value={}), patch.object(
                one_click_predict, "load_fotmob_xg_shadow", return_value={"status": "missing"}
            ), patch.object(one_click_predict, "resolve_prediction", return_value=result), patch.object(
                one_click_predict, "apply_trusted_news_publication_gate", side_effect=lambda prediction, context: prediction
            ), patch.object(one_click_predict, "build_xhs_note", return_value="note"), patch.object(
                one_click_predict, "write_run_summary"
            ), patch.object(one_click_predict.profiles, "build_profiles", side_effect=AssertionError("profiles should be skipped")), patch.object(
                one_click_predict.xhs_player_data,
                "cached_player_data_status",
                return_value={"status": "missing_postmatch_cache", "applied": False},
            ) as cache_status:
                one_click_predict.main()

        self.assertEqual(cache_status.call_args.kwargs["prediction_date"], "2026-06-24")

    def test_football_data_context_maps_confirmed_lineup(self) -> None:
        payload = {
            "id": 42,
            "utcDate": "2026-06-21T02:00:00Z",
            "status": "IN_PLAY",
            "venue": "Example Stadium",
            "competition": {"code": "WC"},
            "homeTeam": {"name": "Germany", "formation": "4-2-3-1", "lineup": [{"name": "A"}] * 11, "bench": [{"name": "B"}]},
            "awayTeam": {"name": "Côte d'Ivoire", "lineup": [{"name": "C"}] * 11, "bench": []},
        }
        with patch.object(worldcup_predictor, "football_data_get", return_value=payload):
            context = worldcup_predictor.football_data_context("key", 42)
        self.assertEqual(context["source"], "football-data.org")
        self.assertEqual(context["football_data_match_id"], 42)
        self.assertEqual(context["lineups"][0]["start_xi_count"], 11)
        self.assertEqual(context["lineups"][0]["lineup_type"], "confirmed")
        self.assertEqual(context["injury_coverage"], "not_provided")

    def test_formation_is_audit_only_and_does_not_change_model_context(self) -> None:
        home = worldcup_predictor.TeamInput("Spain", 2000.0, code="ES")
        away = worldcup_predictor.TeamInput("Saudi Arabia", 1600.0, code="SA")
        baseline_context = worldcup_predictor.build_match_context(home, away, {}, {})
        context = worldcup_predictor.build_match_context(
            home,
            away,
            {},
            {
                "source": "API-Football",
                "fixture_id": 42,
                "lineups": [
                    {"team": "Spain", "formation": "4-2-3-1", "start_xi_count": 11},
                    {"team": "Saudi Arabia", "formation": "5-3-2", "start_xi_count": 11},
                ],
            },
        )
        audit = context.summary["formation_context"]
        self.assertEqual(audit["status"], "complete")
        self.assertEqual(audit["home"]["formation"], "4-2-3-1")
        self.assertEqual(audit["away"]["formation"], "5-3-2")
        self.assertFalse(audit["applied_to_model"])
        self.assertEqual(audit["model_weight"], 0.0)
        baseline = worldcup_predictor.predict(home, away, neutral=True, context=baseline_context)
        with_formations = worldcup_predictor.predict(home, away, neutral=True, context=context)
        self.assertEqual(with_formations["probabilities_float"], baseline["probabilities_float"])
        self.assertEqual(with_formations["expected_goals"], baseline["expected_goals"])

    def test_lineup_shadow_builder_does_not_change_production_prediction(self) -> None:
        base_prediction = {
            "probabilities_float": {"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
            "expected_goals": {"home": 1.4, "away": 0.8},
        }
        before = json.loads(json.dumps(base_prediction))
        shadow = worldcup_predictor.build_lineup_shadow_prediction(
            base_prediction,
            {
                "home": [{"player_name": "Starter", "start_probability": 1.0, "availability_probability": 1.0}],
                "away": [],
            },
        )
        self.assertEqual(base_prediction, before)
        self.assertTrue(shadow["enabled"])
        self.assertFalse(shadow["applied_to_model"])
        self.assertEqual(shadow["model_weight"], 0.0)
        self.assertEqual(shadow["readiness"], "collecting_only")

    def test_data_quality_requires_two_complete_lineups_for_confirmed_status(self) -> None:
        context = worldcup_predictor.MatchContext(
            summary={
                "recent_xg_context": {"home_weight": 0.125, "away_weight": 0.125},
                "api_context": {
                    "lineups": [
                        {"team": "Belgium", "start_xi_count": 11, "lineup_type": "confirmed"},
                        {"team": "Iran", "start_xi_count": 8, "lineup_type": "confirmed"},
                    ]
                },
            }
        )
        report = worldcup_predictor.data_quality_report(
            context,
            live_odds=None,
            model_probabilities={"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
            market_probabilities=None,
            favorite_gap=0.2,
            params_status="loaded",
            probability_status="calibrated",
        )
        self.assertEqual(report["lineup_status"], "partial")
        self.assertFalse(report["lineup_confirmed"])
        self.assertEqual(report["lineup_complete_team_count"], 1)

    def test_one_click_loads_the_canonical_default_parameter_file(self) -> None:
        params, status, source, sha256, warning = one_click_predict.load_prediction_params(None)
        canonical = worldcup_predictor.load_model_params()
        self.assertEqual(status, "loaded")
        self.assertEqual(source, str(worldcup_predictor.DEFAULT_MODEL_PARAMS_PATH.resolve()))
        self.assertEqual(len(sha256 or ""), 64)
        self.assertIsNone(warning)
        self.assertEqual(params, canonical)

    def test_publication_gate_blocks_missing_live_layers(self) -> None:
        decision = worldcup_predictor.publication_decision(
            {
                "confidence_grade": "C",
                "recent_xg_status": "missing",
                "lineup_status": "not_confirmed",
                "odds_status": "missing",
                "model_market_direction_aligned": True,
            },
            "missing_key_fotmob_not_found",
        )
        self.assertEqual(decision["status"], "draft_only")
        self.assertIn("confirmed_lineup_unavailable", decision["reasons"])

    def test_publication_gate_allows_complete_aligned_evidence(self) -> None:
        decision = worldcup_predictor.publication_decision(
            {
                "confidence_grade": "A",
                "recent_xg_status": "available",
                "lineup_status": "confirmed",
                "odds_status": "available",
                "model_market_direction_aligned": True,
            },
            "available",
        )
        self.assertEqual(decision, {"status": "publishable", "reasons": []})

    def test_recent_xg_coverage_reports_missing_fixture_teams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recent_xg.json"
            path.write_text(
                json.dumps(
                    {
                        "teams": {
                            "Germany": {
                                "recent_xg_for": 1.8,
                                "recent_xg_against": 0.9,
                                "recent_xg_matches": 5,
                                "recent_xg_source": "test",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            coverage = predict_today_matches.recent_xg_coverage(
                str(path),
                [{"home": "Germany", "away": "Brazil"}],
            )
        self.assertEqual(coverage["matched"], 1)
        self.assertEqual(coverage["missing_teams"], ["Brazil"])
        self.assertEqual(coverage["status"], "partial")

    def test_recent_xg_missing_team_is_not_reported_as_alias_failure(self) -> None:
        team = worldcup_predictor.TeamInput("United States", 1780.0, code="US")
        data, debug = one_click_predict.pick_recent_xg_team_match(
            {"teams": {"Germany": {"code": "DE"}}},
            team,
            "United States",
        )
        self.assertEqual(data, {})
        self.assertEqual(debug["reason"], "team_not_present_in_snapshot")
        self.assertEqual(debug["rows_available"], 1)

    def test_recent_xg_refresh_excludes_matches_on_target_local_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            history_path = tmp_path / "fotmob_history.json"
            output_path = tmp_path / "recent_xg.latest.json"
            history_path.write_text(
                json.dumps(
                    {
                        "matches": [
                            {
                                "status": "completed",
                                "kickoff_utc": "2026-06-14T17:00:00Z",
                                "home_code": "DE",
                                "away_code": "CW",
                                "home_xg": 4.22,
                                "away_xg": 0.41,
                            },
                            {
                                "status": "completed",
                                "kickoff_utc": "2026-06-20T20:00:00Z",
                                "home_code": "DE",
                                "away_code": "CI",
                                "home_xg": 1.89,
                                "away_xg": 1.22,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                recent_xg_file=str(output_path),
                fotmob_xg_history_file=str(history_path),
                no_fotmob_xg_history=False,
                date="2026-06-21",
                timezone="Asia/Shanghai",
            )
            with patch.object(predict_today_matches, "DEFAULT_RECENT_XG_FILE", output_path):
                result = predict_today_matches.refresh_default_recent_xg_from_fotmob_history(args)

            payload = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result["status"], "refreshed")
        self.assertEqual(payload["teams"]["Germany"]["recent_xg_matches"], 1)
        self.assertEqual(payload["teams"]["Germany"]["recent_xg_for"], 4.22)
        self.assertNotIn("Ivory Coast", payload["teams"])

    def test_recent_xg_uses_pair_min_weight_and_preserves_raw_audit(self) -> None:
        home = worldcup_predictor.TeamInput("Germany", 1900.0, code="DE")
        away = worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR")
        context = worldcup_predictor.build_match_context(
            home,
            away,
            {
                "home": {
                    "recent_xg_for": 1.8,
                    "recent_xg_against": 0.8,
                    "recent_xg_matches": 8,
                    "recent_xg_source": "test",
                },
                "away": {
                    "recent_xg_for": 1.6,
                    "recent_xg_against": 0.9,
                    "recent_xg_matches": 1,
                    "recent_xg_source": "test",
                },
            },
            {},
            model_params=worldcup_predictor.ModelParams(recent_xg_max_weight=0.3, recent_xg_full_sample=8),
        )
        audit = context.summary["recent_xg_context"]
        self.assertEqual(audit["home_raw_weight"], 0.3)
        self.assertEqual(audit["away_raw_weight"], 0.125)
        self.assertEqual(audit["effective_pair_weight"], 0.125)
        self.assertEqual(audit["home_weight"], 0.125)
        self.assertEqual(audit["away_weight"], 0.125)
        self.assertEqual(audit["weight_policy"], "pair_min")

    def test_climate_adaptation_adjustment_requires_explicit_stressor_and_affects_context(self) -> None:
        home = worldcup_predictor.TeamInput("Mexico", 1840.0, code="MX")
        away = worldcup_predictor.TeamInput("Norway", 1800.0, code="NO")
        baseline = worldcup_predictor.build_match_context(home, away, {"home": {}, "away": {}, "match": {}}, {})
        climate = worldcup_predictor.build_match_context(
            home,
            away,
            {
                "match": {
                    "climate": {
                        "zone": "hot_humid",
                        "temperature_c": 32,
                        "humidity_percent": 78,
                    }
                },
                "home": {
                    "climate_zone": "hot_humid",
                    "climate_adaptation": "high",
                    "acclimatization_days": 7,
                },
                "away": {
                    "climate_zone": "cold",
                    "climate_adaptation": "low",
                    "acclimatization_days": 1,
                },
            },
            {},
        )
        audit = climate.summary["climate_context"]
        self.assertTrue(audit["applied"])
        self.assertLess(audit["away"]["elo_delta"], audit["home"]["elo_delta"])
        self.assertLess(climate.away_xg_multiplier, baseline.away_xg_multiplier)
        self.assertLess(climate.total_goals_multiplier, baseline.total_goals_multiplier)
        self.assertGreater(climate.draw_probability_multiplier, baseline.draw_probability_multiplier)

    def test_underdog_possession_control_lowers_tempo_when_evidence_is_present(self) -> None:
        home = worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR")
        away = worldcup_predictor.TeamInput("Haiti", 1600.0, code="HT")
        baseline = worldcup_predictor.build_match_context(home, away, {"home": {}, "away": {}, "match": {}}, {})
        control = worldcup_predictor.build_match_context(
            home,
            away,
            {
                "home": {},
                "away": {
                    "playstyle": "possession",
                    "playstyle_confidence": "high",
                    "playstyle_evidence": ["coach says team will keep the ball to slow the game"],
                    "strategy": "control_tempo",
                },
            },
            {},
        )
        audit = control.summary["underdog_control_context"]
        self.assertTrue(audit["applied"])
        self.assertEqual(audit["underdog_side"], "away")
        self.assertLess(control.home_xg_multiplier, baseline.home_xg_multiplier)
        self.assertLess(control.away_xg_multiplier, baseline.away_xg_multiplier)
        self.assertLess(control.total_goals_multiplier, baseline.total_goals_multiplier)
        self.assertGreater(control.draw_probability_multiplier, baseline.draw_probability_multiplier)

    def test_venue_auto_applies_home_advantage_for_host_at_home(self) -> None:
        teams = one_click_predict.ResolvedTeams(
            worldcup_predictor.TeamInput("United States", 1780.0, code="US"),
            worldcup_predictor.TeamInput("Australia", 1839.0, code="AU"),
            {"venue": "US"},
            None,
            "resolved",
        )
        decision = one_click_predict.resolve_venue_assumption(
            SimpleNamespace(venue_mode="auto", venue_country=None),
            teams,
        )
        self.assertFalse(decision["neutral"])
        self.assertTrue(decision["home_advantage_applied"])
        self.assertEqual(decision["source"], "venue_country_matches_home")

    def test_manual_elo_team_name_keeps_metadata_code_for_venue_resolution(self) -> None:
        self.assertEqual(one_click_predict.metadata_team_code("United States"), "US")
        self.assertEqual(one_click_predict.metadata_team_code("美国"), "US")
        self.assertEqual(one_click_predict.metadata_team_code("Australia"), "AU")

    def test_venue_auto_keeps_other_world_cup_teams_neutral(self) -> None:
        teams = one_click_predict.ResolvedTeams(
            worldcup_predictor.TeamInput("Scotland", 1794.0, code="SQ"),
            worldcup_predictor.TeamInput("Morocco", 1840.0, code="MA"),
            {"venue": "US"},
            None,
            "resolved",
        )
        decision = one_click_predict.resolve_venue_assumption(
            SimpleNamespace(venue_mode="auto", venue_country=None),
            teams,
        )
        self.assertTrue(decision["neutral"])
        self.assertFalse(decision["home_advantage_applied"])

    def test_worldcup_drilldown_uses_fresh_cache_and_reaches_model_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worldcup.json"
            path.write_text(
                json.dumps(
                    {
                        "source": "test-world-cup-table",
                        "generated_at": "2026-06-19T00:00:00Z",
                        "teams": [
                            {
                                "code": "DE",
                                "team": "Germany",
                                "group": "A",
                                "position": 1,
                                "played": 3,
                                "won": 3,
                                "drawn": 0,
                                "lost": 0,
                                "points": 9,
                                "goal_difference": 5,
                                "goals_for": 7,
                                "goals_against": 2,
                            },
                            {
                                "code": "BR",
                                "team": "Brazil",
                                "group": "C",
                                "position": 3,
                                "played": 3,
                                "won": 1,
                                "drawn": 1,
                                "lost": 1,
                                "points": 4,
                                "goal_difference": 0,
                                "goals_for": 3,
                                "goals_against": 3,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                no_worldcup_team_data=False,
                worldcup_team_data_file=str(path),
                worldcup_team_data_cache_hours=24.0,
                home="Germany",
                away="Brazil",
            )
            teams = one_click_predict.ResolvedTeams(
                worldcup_predictor.TeamInput("Germany", 1900.0, code="DE"),
                worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR"),
                None,
                None,
                "manual",
            )
            with patch.object(one_click_predict.worldcup_team_data, "collect") as collect:
                context = one_click_predict.load_worldcup_team_drilldown(args, teams)

        collect.assert_not_called()
        self.assertEqual(context["match"]["worldcup_team_data"]["status"], "cache_hit")
        self.assertEqual(context["home"]["standings"]["position"], 1)
        match_context = worldcup_predictor.build_match_context(teams.home, teams.away, context, {})
        table = match_context.summary["competition_table_context"]
        self.assertTrue(table["home"]["applied"])
        self.assertTrue(table["away"]["applied"])

    def test_worldcup_drilldown_reports_refresh_error_without_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                no_worldcup_team_data=False,
                worldcup_team_data_file=str(Path(tmp) / "missing.json"),
                worldcup_team_data_cache_hours=0.25,
                home="Germany",
                away="Brazil",
            )
            teams = one_click_predict.ResolvedTeams(
                worldcup_predictor.TeamInput("Germany", 1900.0, code="DE"),
                worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR"),
                None,
                None,
                "manual",
            )
            with patch.object(one_click_predict.worldcup_team_data, "collect", side_effect=RuntimeError("offline")):
                context = one_click_predict.load_worldcup_team_drilldown(args, teams)

        audit = context["match"]["worldcup_team_data"]
        self.assertEqual(audit["status"], "refresh_error")
        self.assertEqual(audit["error"], "offline")

    def test_tuner_rejects_small_samples_by_default(self) -> None:
        with self.assertRaises(SystemExit):
            tune_model_params.validate_sample_policy(100, 30, 300, 60, False)
        tune_model_params.validate_sample_policy(100, 30, 300, 60, True)

    def test_score_recommendation_has_one_primary_and_three_alternatives(self) -> None:
        recommendation = worldcup_predictor.score_recommendation(
            {
                "top_scores": [
                    {"score": "1-1", "probability": "14.2%"},
                    {"score": "1-0", "probability": "11.4%"},
                    {"score": "2-0", "probability": "9.4%"},
                    {"score": "0-0", "probability": "9.2%"},
                    {"score": "2-1", "probability": "9.0%"},
                ],
                "probabilities_float": {"home_win": 0.486, "draw": 0.298, "away_win": 0.216},
                "data_quality": {
                    "lineup_status": "not_confirmed",
                    "recent_xg_status": "missing",
                    "odds_status": "available",
                },
            }
        )
        self.assertEqual(recommendation["primary_score"]["score"], "1-1")
        self.assertEqual([row["score"] for row in recommendation["alternative_scores"]], ["1-0", "2-0", "0-0"])
        self.assertEqual(recommendation["attention_level"], "重点")
        self.assertTrue(any("重点防平" in item for item in recommendation["special_attention"]))
        self.assertTrue(recommendation["draw_risk_flag"])
        self.assertEqual(recommendation["direction_confidence"], "reduced")

    def test_draw_risk_downgrades_publication_without_changing_probabilities(self) -> None:
        result = {
            "probabilities_float": {"home_win": 0.52, "draw": 0.29, "away_win": 0.19},
            "data_quality": {"publication_status": "publishable", "publication_reasons": []},
            "score_recommendation": {"draw_risk_flag": True},
        }
        original_probabilities = dict(result["probabilities_float"])
        worldcup_predictor.apply_recommendation_publication_gate(result)
        self.assertEqual(result["data_quality"]["publication_status"], "review_required")
        self.assertIn("draw_risk_flag", result["data_quality"]["publication_reasons"])
        self.assertEqual(result["probabilities_float"], original_probabilities)

    def test_tomorrow_predict_passes_api_football_date_to_child_process(self) -> None:
        """Fix 1: every one_click_predict.py command must forward fixture['date']
        via --api-football-date."""
        fixture = {
            "home": "Argentina",
            "away": "Portugal",
            "date": "2026-06-23",
        }
        args = SimpleNamespace(
            news_engine="async",
            news_impact="review-only",
            max_articles=8,
            params_file=None,
            allow_default_elo=False,
        )
        with patch.object(predict_tomorrow_matches, "subprocess") as sub:
            sub.run.return_value.returncode = 0
            sub.run.return_value.stdout = json.dumps({"lean": "draw"})
            predict_tomorrow_matches.run_one_match(args, fixture)
            cmd = sub.run.call_args[0][0]
        self.assertIn("--api-football-date", cmd)
        date_index = cmd.index("--api-football-date")
        self.assertEqual(cmd[date_index + 1], "2026-06-23")

    def test_tomorrow_fixtures_prefer_xhs_shanghai_date(self) -> None:
        payload = {
            "fixtures": [
                {
                    "home": "Argentina",
                    "away": "Austria",
                    "date": "2026-06-23",
                    "source": "xhs",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "context.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.object(predict_tomorrow_matches, "XHS_CONTEXT", path):
                with patch.object(
                    predict_tomorrow_matches.predictor,
                    "load_elo_data",
                    side_effect=AssertionError("World Elo fallback should not run"),
                ):
                    fixtures = predict_tomorrow_matches.load_fixtures("2026-06-23")
        self.assertEqual(len(fixtures), 1)
        self.assertEqual(fixtures[0]["home"], "Argentina")
        self.assertEqual(fixtures[0]["away"], "Austria")
        self.assertEqual(fixtures[0]["source"], "xhs")

    def test_tomorrow_fixtures_fall_back_to_world_elo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing = Path(tmp_dir) / "missing.json"
            with patch.object(predict_tomorrow_matches, "XHS_CONTEXT", missing):
                with patch.object(
                    predict_tomorrow_matches.predictor,
                    "load_elo_data",
                    return_value={
                        "fixtures": [
                            {
                                "home": "Colombia",
                                "away": "DR Congo",
                                "date": "2026-06-23",
                            }
                        ]
                    },
                ):
                    fixtures = predict_tomorrow_matches.load_fixtures("2026-06-23")
        self.assertEqual(fixtures[0]["home"], "Colombia")

    def test_single_sided_legacy_recent_true_xg_disabled_by_pair_coverage(self) -> None:
        """Fix 2: a single-sided legacy recent_true_xg must never leave either
        side with a positive effective weight."""
        home = worldcup_predictor.TeamInput("Germany", 1900.0, code="DE")
        away = worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR")
        context = worldcup_predictor.build_match_context(
            home,
            away,
            {
                "home": {"recent_true_xg": 1.95},
                "away": {},
            },
            {},
            model_params=worldcup_predictor.ModelParams(
                recent_xg_max_weight=0.35, recent_xg_full_sample=10
            ),
        )
        audit = context.summary["recent_xg_context"]
        # Candidate weight from legacy cap, but pair-min kills it.
        self.assertEqual(
            audit["home_weight_details"]["raw_weight"], 0.25
        )
        self.assertEqual(audit["home_raw_weight"], 0.25)
        self.assertEqual(audit["away_raw_weight"], 0.0)
        self.assertEqual(audit["effective_pair_weight"], 0.0)
        self.assertEqual(audit["home_weight"], 0.0)
        self.assertEqual(audit["away_weight"], 0.0)
        self.assertEqual(
            audit["home_weight_details"]["status"], "disabled_pair_coverage"
        )
        self.assertEqual(audit["legacy_recent_true_xg"]["home"], 1.95)
        self.assertIsNone(audit["legacy_recent_true_xg"]["away"])

    def test_two_sided_legacy_recent_true_xg_receives_equal_pair_min_weight(self) -> None:
        """Fix 2: two-sided legacy input uses the conservative cap
        min(recent_xg_max_weight, 0.25) for both teams and equal pair-min."""
        home = worldcup_predictor.TeamInput("Germany", 1900.0, code="DE")
        away = worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR")
        context = worldcup_predictor.build_match_context(
            home,
            away,
            {
                "home": {"recent_true_xg": 1.95},
                "away": {"recent_true_xg": 1.60},
            },
            {},
            model_params=worldcup_predictor.ModelParams(
                recent_xg_max_weight=0.35, recent_xg_full_sample=10
            ),
        )
        audit = context.summary["recent_xg_context"]
        self.assertEqual(
            audit["home_weight_details"]["raw_weight"], 0.25
        )
        self.assertEqual(
            audit["away_weight_details"]["raw_weight"], 0.25
        )
        self.assertEqual(audit["effective_pair_weight"], 0.25)
        self.assertEqual(audit["home_weight"], 0.25)
        self.assertEqual(audit["away_weight"], 0.25)
        self.assertEqual(audit["weight_policy"], "pair_min")
        self.assertEqual(audit["legacy_recent_true_xg"]["home"], 1.95)
        self.assertEqual(audit["legacy_recent_true_xg"]["away"], 1.60)

    def test_mixed_canonical_and_legacy_recent_xg_share_pair_min_weight(self) -> None:
        home = worldcup_predictor.TeamInput("Germany", 1900.0, code="DE")
        away = worldcup_predictor.TeamInput("Brazil", 1950.0, code="BR")
        context = worldcup_predictor.build_match_context(
            home,
            away,
            {
                "home": {
                    "recent_xg_for": 2.0,
                    "recent_xg_against": 0.8,
                    "recent_xg_matches": 10,
                    "recent_xg_source": "canonical-test",
                },
                "away": {"recent_xg_against": 1.1, "recent_true_xg": 1.6},
            },
            {},
            model_params=worldcup_predictor.ModelParams(
                recent_xg_max_weight=0.35, recent_xg_full_sample=10
            ),
        )
        audit = context.summary["recent_xg_context"]
        self.assertEqual(audit["home_raw_weight"], 0.35)
        self.assertEqual(audit["away_raw_weight"], 0.25)
        self.assertEqual(audit["effective_pair_weight"], 0.25)
        self.assertEqual(audit["home_weight"], 0.25)
        self.assertEqual(audit["away_weight"], 0.25)

    def test_reported_and_missing_lineup_types_do_not_confirm(self) -> None:
        """Fix 3: only lineup_type exactly 'confirmed' counts as confirmed.
        predicted, reported, missing, and unknown must fail closed."""
        context = worldcup_predictor.MatchContext(
            summary={
                "recent_xg_context": {"home_weight": 0.25, "away_weight": 0.25},
                "api_context": {
                    "lineups": [
                        {"team": "Belgium", "start_xi_count": 11, "lineup_type": "reported"},
                        {"team": "Iran", "start_xi_count": 11, "lineup_type": "reported"},
                    ]
                },
            }
        )
        report = worldcup_predictor.data_quality_report(
            context,
            live_odds=None,
            model_probabilities={"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
            market_probabilities=None,
            favorite_gap=0.2,
            params_status="loaded",
            probability_status="calibrated",
        )
        self.assertFalse(report["lineup_confirmed"])
        self.assertEqual(report["lineup_status"], "predicted")

        # Missing lineup_type must also fail closed.
        context2 = worldcup_predictor.MatchContext(
            summary={
                "recent_xg_context": {"home_weight": 0.25, "away_weight": 0.25},
                "api_context": {
                    "lineups": [
                        {"team": "Belgium", "start_xi_count": 11},
                        {"team": "Iran", "start_xi_count": 11},
                    ]
                },
            }
        )
        report2 = worldcup_predictor.data_quality_report(
            context2,
            live_odds=None,
            model_probabilities={"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
            market_probabilities=None,
            favorite_gap=0.2,
            params_status="loaded",
            probability_status="calibrated",
        )
        self.assertFalse(report2["lineup_confirmed"])

        # Properly confirmed lineups must pass.
        context3 = worldcup_predictor.MatchContext(
            summary={
                "recent_xg_context": {"home_weight": 0.25, "away_weight": 0.25},
                "api_context": {
                    "lineups": [
                        {"team": "Belgium", "start_xi_count": 11, "lineup_type": "confirmed"},
                        {"team": "Iran", "start_xi_count": 11, "lineup_type": "confirmed"},
                    ]
                },
            }
        )
        report3 = worldcup_predictor.data_quality_report(
            context3,
            live_odds=None,
            model_probabilities={"home_win": 0.5, "draw": 0.3, "away_win": 0.2},
            market_probabilities=None,
            favorite_gap=0.2,
            params_status="loaded",
            probability_status="calibrated",
        )
        self.assertTrue(report3["lineup_confirmed"])
        self.assertEqual(report3["lineup_status"], "confirmed")

    def test_api_football_adapter_emits_confirmed_lineup_type(self) -> None:
        """Fix 3: API-Football fixtures/lineups represents actual provider
        lineups and must set lineup_type='confirmed' explicitly."""
        payload = {
            "response": [
                {
                    "team": {"name": "Germany"},
                    "formation": "4-3-3",
                    "startXI": [{"player": {}}] * 11,
                    "substitutes": [{"player": {}}] * 5,
                }
            ]
        }
        with patch.object(
            worldcup_predictor, "api_football_get", return_value=payload
        ):
            context = worldcup_predictor.api_football_context("key", 42, 1.0)
        self.assertEqual(context["lineups"][0]["lineup_type"], "confirmed")
        self.assertEqual(context["lineups"][0]["start_xi_count"], 11)
        self.assertEqual(context["lineups"][0]["substitute_count"], 5)


if __name__ == "__main__":
    unittest.main()
