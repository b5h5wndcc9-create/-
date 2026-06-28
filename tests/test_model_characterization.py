from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import worldcup_predictor as predictor
import football_model_core as core
from prediction_contract import preferred_probabilities
import football_context_signals as signals


class ContextSignalsIdentityTests(unittest.TestCase):
    """Prove that worldcup_predictor re-exports context-signal symbols from football_context_signals."""

    def test_allowlist_identity(self) -> None:
        self.assertIs(predictor.ALLOWED_PLAYSTYLES, signals.ALLOWED_PLAYSTYLES)

    def test_pure_function_identity(self) -> None:
        for name in (
            "normalize_team_key",
            "team_matches_context",
            "impact_from_absences",
            "player_value_to_impact",
            "impact_from_player_status",
            "competition_table_adjustment",
            "market_value_elo_delta",
            "tournament_context_adjustment",
            "motivation_value",
            "team_motivation_adjustment",
            "group_stage_context_adjustment",
            "motivation_elo_adjustment",
            "fatigue_adjustment",
            "playstyle_evidence_present",
            "playstyle_signal",
            "tactical_matchup_adjustment",
            "climate_adaptation_adjustment",
            "underdog_control_adjustment",
            "recent_xg_matchup",
            "recent_xg_blend_weight",
            "blend_recent_xg",
        ):
            with self.subTest(name=name):
                self.assertIs(
                    getattr(predictor, name),
                    getattr(signals, name),
                    f"predictor.{name} is not signals.{name}",
                )


class ReexportIdentityTests(unittest.TestCase):
    """Prove that worldcup_predictor re-exports the canonical core symbols."""

    def test_dataclass_identity(self) -> None:
        self.assertIs(predictor.TeamInput, core.TeamInput)
        self.assertIs(predictor.MatchContext, core.MatchContext)
        self.assertIs(predictor.ModelParams, core.ModelParams)

    def test_pure_function_identity(self) -> None:
        for name in (
            "poisson",
            "logistic",
            "safe_float",
            "safe_optional_float",
            "safe_optional_int",
            "clamp",
            "expected_goals",
            "dixon_coles_tau",
            "score_probability",
            "favorite_confidence",
            "shrink_probs",
            "calibrate_probabilities",
            "calibrate_outcome_probs",
            "implied_probs_from_odds",
            "blend_market_probs",
        ):
            with self.subTest(name=name):
                self.assertIs(
                    getattr(predictor, name),
                    getattr(core, name),
                    f"predictor.{name} is not core.{name}",
                )

    def test_dataclass_defaults_preserved(self) -> None:
        self.assertEqual(core.ModelParams().base_total_goals, 2.55)
        self.assertEqual(core.ModelParams().home_advantage_elo, 55.0)
        self.assertEqual(core.MatchContext().home_elo_delta, 0.0)
        self.assertEqual(core.TeamInput("X", 1500.0).elo, 1500.0)

    def test_neutral_prediction_unchanged_after_extraction(self) -> None:
        """Exact same output as test_neutral_prediction_is_stable_and_normalized."""
        home = predictor.TeamInput("United States", 1780.0, code="US")
        away = predictor.TeamInput("Australia", 1839.0, code="AU")
        result = predictor.predict(home, away, neutral=True)
        self.assertEqual(result["expected_goals"], {"home": 1.091, "away": 1.533})
        self.assertEqual(
            result["probabilities_float"],
            {"home_win": 0.271615, "draw": 0.256579, "away_win": 0.471806},
        )


class ModelCharacterizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.home = predictor.TeamInput("United States", 1780.0, code="US")
        self.away = predictor.TeamInput("Australia", 1839.0, code="AU")

    def test_neutral_prediction_is_stable_and_normalized(self) -> None:
        result = predictor.predict(self.home, self.away, neutral=True)
        self.assertEqual(result["expected_goals"], {"home": 1.091, "away": 1.533})
        self.assertEqual(
            result["probabilities_float"],
            {"home_win": 0.271615, "draw": 0.256579, "away_win": 0.471806},
        )
        self.assertAlmostEqual(sum(result["probabilities_float"].values()), 1.0, places=12)
        self.assertEqual(
            [row["score"] for row in result["top_scores"][:5]],
            ["1-1", "0-1", "1-2", "0-2", "1-0"],
        )

    def test_home_advantage_changes_direction_without_breaking_probability_mass(self) -> None:
        neutral = predictor.predict(self.home, self.away, neutral=True)
        home_ground = predictor.predict(self.home, self.away, neutral=False)
        self.assertGreater(home_ground["expected_goals"]["home"], neutral["expected_goals"]["home"])
        self.assertLess(home_ground["expected_goals"]["away"], neutral["expected_goals"]["away"])
        self.assertGreater(
            home_ground["probabilities_float"]["home_win"],
            neutral["probabilities_float"]["home_win"],
        )
        self.assertAlmostEqual(sum(home_ground["probabilities_float"].values()), 1.0, places=12)

    def test_market_blend_preserves_probability_mass(self) -> None:
        model = {"home_win": 0.4, "draw": 0.3, "away_win": 0.3}
        market = {"home_win": 0.5, "draw": 0.25, "away_win": 0.25}
        blended = predictor.blend_market_probs(model, market, 0.2)
        self.assertAlmostEqual(blended["home_win"], 0.42, places=12)
        self.assertAlmostEqual(blended["draw"], 0.29, places=12)
        self.assertAlmostEqual(blended["away_win"], 0.29, places=12)
        self.assertAlmostEqual(sum(blended.values()), 1.0, places=12)

    def test_dynamic_market_weight_is_shadow_only(self) -> None:
        context = predictor.MatchContext(
            home_recent_xg_weight=0.125,
            away_recent_xg_weight=0.125,
            summary={
                "recent_xg_context": {"home_weight": 0.125, "away_weight": 0.125},
                "api_context": {"lineups": []},
            },
        )
        odds = {"home_win": 2.5, "draw": 3.2, "away_win": 2.8}
        result = predictor.predict(
            self.home,
            self.away,
            neutral=True,
            context=context,
            live_odds=odds,
            market_weight=0.2,
            params_status="loaded",
        )
        expected_production = predictor.blend_market_probs(
            result["calibrated_probabilities_float"],
            predictor.implied_probs_from_odds(odds),
            0.2,
        )
        shadow = result["dynamic_market_weight_shadow"]
        self.assertFalse(shadow["applied_to_production"])
        self.assertEqual(shadow["preblend_input_quality"]["tier"], "medium")
        self.assertEqual(shadow["proposed_market_weight"], 0.3)
        for key in ("home_win", "draw", "away_win"):
            self.assertAlmostEqual(result["probabilities_float"][key], expected_production[key], places=5)
        self.assertNotEqual(shadow["candidate_probabilities_float"], result["probabilities_float"])

    def test_published_probability_precedence_is_stable(self) -> None:
        prediction = {
            "probabilities": {"source": "final"},
            "calibrated_probabilities": {"source": "calibrated"},
            "blended_probabilities": {"source": "blended"},
        }
        self.assertEqual(preferred_probabilities(prediction), {"source": "blended"})
        prediction["blended_probabilities"] = None
        self.assertEqual(preferred_probabilities(prediction), {"source": "calibrated"})


if __name__ == "__main__":
    unittest.main()
