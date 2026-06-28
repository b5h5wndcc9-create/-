"""Unit tests for backtest_production_snapshots.

Covers: persisted-probability-only scoring, exact match, one-day shifted
unique match, ambiguous-candidate rejection, stage priority/dedup,
invalid probability mass rejection, and metrics calculation.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from backtest_predictor import ResultRow
import backtest_production_snapshots as bps
import worldcup_predictor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_result_row(
    date_str: str = "2026-06-21",
    home_code: str = "NL",
    away_code: str = "SE",
    home_goals: int = 2,
    away_goals: int = 1,
    tournament: str = "WC",
    venue: str = "US",
    elo_change: float = 5.0,
    home_elo_after: float = 1949.0,
    away_elo_after: float = 1750.0,
) -> ResultRow:
    return ResultRow(
        date=date_str,
        home_code=home_code,
        away_code=away_code,
        home_goals=home_goals,
        away_goals=away_goals,
        tournament=tournament,
        venue=venue,
        elo_change=elo_change,
        home_elo_after=home_elo_after,
        away_elo_after=away_elo_after,
    )


def make_snapshot_payload(
    fixture_date: str = "2026-06-21",
    home_team: str = "Netherlands",
    away_team: str = "Sweden",
    home_code: str = "NL",
    away_code: str = "SE",
    stage: str = "t_minus_1",
    generated_at: str = "2026-06-20T14:29:23.456195+00:00",
    probs_float: dict | None = None,
    cal_probs_float: dict | None = None,
    blend_probs_float: dict | None = None,
    params_sha256: str | None = "abc123def456",
    schema_version: int = 1,
) -> dict:
    if probs_float is None:
        probs_float = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
    prediction = {
        "match": f"{home_team} vs {away_team}",
        "inputs": {
            "home_code": home_code,
            "away_code": away_code,
            "home_elo": 1944.0,
            "away_elo": 1755.0,
            "neutral": True,
        },
        "probabilities_float": probs_float,
        "workflow": {},
    }
    if cal_probs_float is not None:
        prediction["calibrated_probabilities_float"] = cal_probs_float
    if blend_probs_float is not None:
        prediction["blended_probabilities_float"] = blend_probs_float
    if params_sha256 is not None:
        prediction["workflow"]["params_sha256"] = params_sha256

    return {
        "schema_version": schema_version,
        "generated_at": generated_at,
        "stage": stage,
        "stage_info": {
            "stage": stage,
            "minutes_to_kickoff": None,
            "kickoff": None,
            "reason": "explicit_override",
        },
        "fixture": {
            "home": home_team,
            "away": away_team,
            "date": fixture_date,
            "source": "xhs",
        },
        "source_status": {},
        "prediction_artifact": f"C:\\predictions\\{fixture_date}_{home_team}_vs_{away_team}\\prediction.json",
        "probability_family": "final_output_probability",
        "prediction": prediction,
    }


def write_temp_snapshot(tmp_dir: Path, payload: dict, filename: str | None = None) -> Path:
    """Write a snapshot JSON to a temp directory structure and return its path."""
    if filename is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        filename = f"{ts}.json"
    fixture_date = payload["fixture"]["date"]
    home = payload["fixture"]["home"]
    away = payload["fixture"]["away"]
    stage = payload["stage"]
    match_slug = f"{home}_vs_{away}"
    snap_dir = tmp_dir / fixture_date / match_slug / stage
    snap_dir.mkdir(parents=True, exist_ok=True)
    path = snap_dir / filename
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def add_v2_fields(payload: dict, observed_offset: int = 75, excluded: bool = False) -> dict:
    payload["schema_version"] = 2
    payload["scheduled_offset_minutes"] = observed_offset
    payload["data_as_of"] = payload["generated_at"]
    payload["stage_validation"] = {
        "status": "valid" if not excluded else "outside_window",
        "observed_offset_minutes": observed_offset,
        "target_stage": payload["stage"],
        "validated_at": payload["generated_at"],
    }
    payload["excluded_from_backtest"] = excluded
    payload["exclusion_reason"] = None if not excluded else "stage_outside_allowed_window"
    payload["inputs"] = {"lineup_projection": {"home": [], "away": []}, "lineup_projection_coverage": {}}
    payload["shadow_predictions"] = {"lineup_shadow_v1": {"enabled": True}}
    return payload


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------

class SnapshotValidationTests(unittest.TestCase):
    """Test snapshot loading, parsing, and validation."""

    def test_valid_snapshot_passes_all_checks(self):
        payload = make_snapshot_payload()
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertEqual(errors, [])

    def test_missing_schema_version_is_rejected(self):
        payload = make_snapshot_payload(schema_version=None)
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("schema_version" in e for e in errors))

    def test_invalid_stage_is_rejected(self):
        payload = make_snapshot_payload(stage="t_minus_5")
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("stage" in e for e in errors))

    def test_missing_generated_at_is_rejected(self):
        payload = make_snapshot_payload(generated_at="")
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("generated_at" in e for e in errors))

    def test_missing_fixture_date_is_rejected(self):
        payload = make_snapshot_payload(fixture_date="")
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("fixture.date" in e for e in errors))

    def test_unparseable_fixture_date_is_rejected(self):
        payload = make_snapshot_payload(fixture_date="not-a-date")
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("fixture.date" in e for e in errors))

    def test_missing_home_code_is_rejected(self):
        payload = make_snapshot_payload()
        payload["prediction"]["inputs"]["home_code"] = ""
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("home_code" in e for e in errors))

    def test_missing_away_code_is_rejected(self):
        payload = make_snapshot_payload()
        payload["prediction"]["inputs"]["away_code"] = ""
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("away_code" in e for e in errors))

    def test_missing_inputs_is_rejected(self):
        payload = make_snapshot_payload()
        del payload["prediction"]["inputs"]
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("inputs" in e for e in errors))

    def test_probability_mass_outside_tolerance_is_rejected(self):
        payload = make_snapshot_payload(
            probs_float={"home_win": 0.90, "draw": 0.20, "away_win": 0.10}
        )
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertTrue(any("mass" in e for e in errors))

    def test_probability_mass_within_tolerance_passes(self):
        payload = make_snapshot_payload(
            probs_float={"home_win": 0.598, "draw": 0.249, "away_win": 0.153}
        )
        errors = bps.validate_snapshot(payload, "test.json")
        self.assertFalse(any("mass" in e for e in errors))

    def test_parse_snapshot_record_extracts_all_fields(self):
        payload = make_snapshot_payload(
            params_sha256="deadbeef",
            cal_probs_float={"home_win": 0.61, "draw": 0.24, "away_win": 0.15},
            blend_probs_float={"home_win": 0.59, "draw": 0.25, "away_win": 0.16},
        )
        rec = bps.parse_snapshot_record(payload, "test.json")
        self.assertTrue(rec.is_valid)
        self.assertEqual(rec.home_code, "NL")
        self.assertEqual(rec.away_code, "SE")
        self.assertEqual(rec.stage, "t_minus_1")
        self.assertEqual(rec.fixture_date, "2026-06-21")
        self.assertEqual(rec.params_sha256, "deadbeef")
        self.assertIsNotNone(rec.calibrated_probabilities_float)
        self.assertIsNotNone(rec.blended_probabilities_float)

    def test_parse_snapshot_record_accepts_schema_v2_shadow_fields(self):
        payload = make_snapshot_payload(schema_version=2)
        payload["scheduled_offset_minutes"] = 75
        payload["data_as_of"] = "2026-06-20T14:29:23.456195+00:00"
        payload["stage_validation"] = {
            "status": "valid",
            "observed_offset_minutes": 75,
            "target_stage": "t_minus_75",
            "validated_at": "2026-06-20T14:29:23.456195+00:00",
        }
        payload["excluded_from_backtest"] = False
        payload["exclusion_reason"] = None
        payload["inputs"] = {
            "lineup_projection": {"home": [], "away": []},
            "lineup_projection_coverage": {
                "home": {
                    "status": "missing",
                    "player_count": 0,
                    "start_probability_available_count": 0,
                    "invalid_evidence_count": 0,
                    "captured_at": None,
                },
                "away": {
                    "status": "missing",
                    "player_count": 0,
                    "start_probability_available_count": 0,
                    "invalid_evidence_count": 0,
                    "captured_at": None,
                },
            },
        }
        payload["shadow_predictions"] = {
            "lineup_shadow_v1": {
                "enabled": True,
                "feature_coverage": payload["inputs"]["lineup_projection_coverage"],
                "projected_lineup_summary": {},
                "readiness": "collecting_only",
                "change_reason": [],
                "applied_to_model": False,
                "model_weight": 0.0,
            }
        }
        errors = bps.validate_snapshot(payload, "v2.json")
        rec = bps.parse_snapshot_record(payload, "v2.json")
        self.assertEqual(errors, [])
        self.assertTrue(rec.is_valid)
        self.assertEqual(rec.lineup_projection_coverage["home"]["status"], "missing")
        self.assertIn("lineup_shadow_v1", rec.shadow_predictions)

    def test_schema_v2_requires_shadow_collection_fields(self):
        payload = make_snapshot_payload(schema_version=2)
        errors = bps.validate_snapshot(payload, "v2-missing.json")
        self.assertTrue(any("scheduled_offset_minutes" in error for error in errors))
        self.assertTrue(any("data_as_of" in error for error in errors))
        self.assertTrue(any("shadow_predictions" in error for error in errors))

    def test_parse_broken_json_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text("not json", encoding="utf-8")
            result = bps.parse_snapshot(path)
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# Join tests
# ---------------------------------------------------------------------------

class JoinTests(unittest.TestCase):
    """Test joining snapshots to result rows."""

    def test_exact_match_on_date_and_codes(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="NL", away_code="SE"),
            "test.json",
        )
        rows = [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "exact")
        self.assertEqual(jr.date_offset, 0)
        self.assertIsNotNone(jr.matched_row)
        self.assertEqual(jr.matched_row.home_code, "NL")
        self.assertEqual(jr.matched_row.away_code, "SE")

    def test_date_shifted_unique_match_minus_one_day(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="DE", away_code="BR"),
            "test.json",
        )
        rows = [
            make_result_row(date_str="2026-06-20", home_code="DE", away_code="BR"),
        ]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "date_shifted")
        self.assertEqual(jr.date_offset, -1)
        self.assertIsNotNone(jr.matched_row)

    def test_date_shifted_unique_match_plus_one_day(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="DE", away_code="BR"),
            "test.json",
        )
        rows = [
            make_result_row(date_str="2026-06-22", home_code="DE", away_code="BR"),
        ]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "date_shifted")
        self.assertEqual(jr.date_offset, 1)

    def test_ambiguous_candidate_rejected(self):
        """When two results exist on adjacent dates for the same teams, reject as ambiguous."""
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="DE", away_code="BR"),
            "test.json",
        )
        rows = [
            make_result_row(date_str="2026-06-20", home_code="DE", away_code="BR"),
            make_result_row(date_str="2026-06-22", home_code="DE", away_code="BR"),
        ]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "ambiguous")
        self.assertIsNone(jr.matched_row)

    def test_unmatched_when_no_result_exists(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="XY", away_code="ZZ"),
            "test.json",
        )
        rows = [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "unmatched")
        self.assertIsNone(jr.matched_row)

    def test_exact_match_preferred_over_adjacent(self):
        """Exact date match must be preferred even when adjacent dates also have rows."""
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="DE", away_code="BR"),
            "test.json",
        )
        rows = [
            make_result_row(date_str="2026-06-21", home_code="DE", away_code="BR", home_goals=2),
            make_result_row(date_str="2026-06-20", home_code="DE", away_code="BR", home_goals=1),
        ]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "exact")
        self.assertEqual(jr.matched_row.home_goals, 2)  # exact match row

    def test_different_ordered_codes_do_not_match(self):
        """Home/away ordering must be exact. NL vs SE does not match SE vs NL."""
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="NL", away_code="SE"),
            "test.json",
        )
        rows = [
            make_result_row(date_str="2026-06-21", home_code="SE", away_code="NL"),
        ]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "unmatched")

    def test_result_with_zero_zero_score_is_accepted_from_elo_source(self):
        """A 0-0 result from the completed Elo source is acceptable.
        The rule is only against arbitrary placeholders, not real results."""
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(fixture_date="2026-06-21", home_code="NL", away_code="SE"),
            "test.json",
        )
        rows = [
            make_result_row(
                date_str="2026-06-21", home_code="NL", away_code="SE",
                home_goals=0, away_goals=0,
            ),
        ]
        index = bps.build_result_index(rows)
        jr = bps.join_snapshot_to_results(rec, index)
        self.assertEqual(jr.join_method, "exact")
        sm = bps.score_snapshot_against_result(rec, jr.matched_row, jr)
        self.assertEqual(sm.outcome, "draw")
        self.assertEqual(sm.home_goals, 0)
        self.assertEqual(sm.away_goals, 0)


# ---------------------------------------------------------------------------
# Deduplication tests
# ---------------------------------------------------------------------------

class DeduplicationTests(unittest.TestCase):
    """Test snapshot deduplication and stage-priority selection."""

    def test_dedup_keeps_most_recent_within_same_fixture_and_stage(self):
        older = bps.parse_snapshot_record(
            make_snapshot_payload(
                generated_at="2026-06-20T10:00:00+00:00",
                stage="t_minus_1",
            ),
            "older.json",
        )
        newer = bps.parse_snapshot_record(
            make_snapshot_payload(
                generated_at="2026-06-20T14:00:00+00:00",
                stage="t_minus_1",
            ),
            "newer.json",
        )
        result = bps.deduplicate_snapshots([older, newer])
        self.assertEqual(len(result), 1)
        self.assertIn("14:00", result[0].generated_at.isoformat())

    def test_dedup_keeps_different_stages_separate(self):
        t1 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_1", generated_at="2026-06-20T10:00:00+00:00"),
            "t1.json",
        )
        t15 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_15", generated_at="2026-06-20T10:00:00+00:00"),
            "t15.json",
        )
        result = bps.deduplicate_snapshots([t1, t15])
        self.assertEqual(len(result), 2)
        stages = {r.stage for r in result}
        self.assertEqual(stages, {"t_minus_1", "t_minus_15"})

    def test_production_view_chooses_t_minus_15_over_others(self):
        """t_minus_15 has highest priority (closest to kickoff)."""
        t1 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_1", generated_at="2026-06-20T10:00:00+00:00"),
            "t1.json",
        )
        t75 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_75", generated_at="2026-06-20T10:00:00+00:00"),
            "t75.json",
        )
        t15 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_15", generated_at="2026-06-20T10:00:00+00:00"),
            "t15.json",
        )
        result = bps.select_production_view([t1, t75, t15])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].stage, "t_minus_15")

    def test_production_view_chooses_t_minus_75_when_t15_absent(self):
        t1 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_1", generated_at="2026-06-20T10:00:00+00:00"),
            "t1.json",
        )
        t75 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_75", generated_at="2026-06-20T10:00:00+00:00"),
            "t75.json",
        )
        result = bps.select_production_view([t1, t75])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].stage, "t_minus_75")

    def test_production_view_falls_back_to_t_minus_1(self):
        t1 = bps.parse_snapshot_record(
            make_snapshot_payload(stage="t_minus_1", generated_at="2026-06-20T10:00:00+00:00"),
            "t1.json",
        )
        result = bps.select_production_view([t1])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].stage, "t_minus_1")

    def test_production_view_keeps_different_fixtures_separate(self):
        a = bps.parse_snapshot_record(
            make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1",
            ),
            "a.json",
        )
        b = bps.parse_snapshot_record(
            make_snapshot_payload(
                fixture_date="2026-06-22", home_code="ES", away_code="SA",
                stage="t_minus_1",
            ),
            "b.json",
        )
        result = bps.select_production_view([a, b])
        self.assertEqual(len(result), 2)


# ---------------------------------------------------------------------------
# Scoring tests
# ---------------------------------------------------------------------------

class ScoringTests(unittest.TestCase):
    """Test that scoring uses ONLY persisted probabilities and computes correctly."""

    def test_scoring_uses_persisted_probabilities_not_predictor(self):
        """Verify that scoring reads probs from the snapshot, never calls predictor.predict."""
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.70, "draw": 0.20, "away_win": 0.10},
            ),
            "test.json",
        )
        row = make_result_row(
            date_str="2026-06-21", home_code="NL", away_code="SE",
            home_goals=2, away_goals=1,
        )
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)

        # Probabilities must match exactly what was in the snapshot
        self.assertEqual(sm.prob_home_win, 0.70)
        self.assertEqual(sm.prob_draw, 0.20)
        self.assertEqual(sm.prob_away_win, 0.10)
        # Outcome is home_win (2-1)
        self.assertEqual(sm.predicted_outcome, "home_win")
        self.assertTrue(sm.correct_final)

    def test_brier_score_calculation(self):
        probs = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
        # Actual: home_win
        brier = bps._brier_score(probs, "home_win")
        expected = (0.60 - 1.0)**2 + (0.25 - 0.0)**2 + (0.15 - 0.0)**2
        self.assertAlmostEqual(brier, expected)

        # Actual: draw
        brier_draw = bps._brier_score(probs, "draw")
        expected_draw = (0.60 - 0.0)**2 + (0.25 - 1.0)**2 + (0.15 - 0.0)**2
        self.assertAlmostEqual(brier_draw, expected_draw)

    def test_perfect_prediction_gives_zero_brier(self):
        probs = {"home_win": 1.0, "draw": 0.0, "away_win": 0.0}
        self.assertEqual(bps._brier_score(probs, "home_win"), 0.0)

    def test_worst_prediction_gives_max_brier(self):
        probs = {"home_win": 0.0, "draw": 0.0, "away_win": 1.0}
        # Actual: home_win
        brier = bps._brier_score(probs, "home_win")
        self.assertAlmostEqual(brier, 2.0)

    def test_log_loss_computation(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
            ),
            "test.json",
        )
        row = make_result_row(home_goals=2, away_goals=1)
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)
        expected_ll = -math.log(max(1e-12, 0.60))
        self.assertAlmostEqual(sm.log_loss_final, expected_ll)

    def test_calibrated_family_scored_separately(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
                cal_probs_float={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
            ),
            "test.json",
        )
        row = make_result_row(home_goals=3, away_goals=0)
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)

        self.assertIsNotNone(sm.calibrated_probabilities_float)
        self.assertEqual(sm.cal_prob_home_win, 0.62)
        self.assertAlmostEqual(sm.cal_outcome_probability, 0.62)

    def test_blended_family_scored_separately(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
                blend_probs_float={"home_win": 0.59, "draw": 0.25, "away_win": 0.16},
            ),
            "test.json",
        )
        row = make_result_row(home_goals=0, away_goals=2)
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)

        self.assertIsNotNone(sm.blended_probabilities_float)
        self.assertEqual(sm.blend_prob_away_win, 0.16)
        self.assertEqual(sm.blend_predicted_outcome, "home_win")  # 0.59 > 0.25 > 0.16

    def test_missing_family_is_none_in_scored_match(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
                cal_probs_float=None,
                blend_probs_float=None,
            ),
            "test.json",
        )
        row = make_result_row()
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)

        self.assertIsNone(sm.calibrated_probabilities_float)
        self.assertIsNone(sm.blended_probabilities_float)
        self.assertIsNone(sm.cal_predicted_outcome)
        self.assertIsNone(sm.blend_predicted_outcome)

    def test_away_win_outcome_scored(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.30, "draw": 0.20, "away_win": 0.50},
            ),
            "test.json",
        )
        row = make_result_row(home_goals=1, away_goals=3)
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)
        self.assertEqual(sm.outcome, "away_win")
        self.assertEqual(sm.predicted_outcome, "away_win")
        self.assertTrue(sm.correct_final)

    def test_draw_outcome_scored(self):
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(
                probs_float={"home_win": 0.35, "draw": 0.40, "away_win": 0.25},
            ),
            "test.json",
        )
        row = make_result_row(home_goals=1, away_goals=1)
        jr = bps.JoinResult(row, "exact", 0)
        sm = bps.score_snapshot_against_result(rec, row, jr)
        self.assertEqual(sm.outcome, "draw")
        self.assertEqual(sm.predicted_outcome, "draw")
        self.assertTrue(sm.correct_final)


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------

class MetricsTests(unittest.TestCase):
    """Test aggregate metrics computation."""

    def _make_scored(self, probs, actual_outcome) -> bps.ScoredMatch:
        rec = bps.parse_snapshot_record(
            make_snapshot_payload(probs_float=probs),
            "test.json",
        )
        goals_map = {"home_win": (2, 1), "draw": (1, 1), "away_win": (1, 2)}
        hg, ag = goals_map[actual_outcome]
        row = make_result_row(home_goals=hg, away_goals=ag)
        jr = bps.JoinResult(row, "exact", 0)
        return bps.score_snapshot_against_result(rec, row, jr)

    def test_perfect_accuracy_gives_1_0(self):
        scored = [
            self._make_scored({"home_win": 0.90, "draw": 0.05, "away_win": 0.05}, "home_win"),
            self._make_scored({"home_win": 0.05, "draw": 0.90, "away_win": 0.05}, "draw"),
            self._make_scored({"home_win": 0.05, "draw": 0.05, "away_win": 0.90}, "away_win"),
        ]
        fm = bps.compute_family_metrics(scored, "final")
        self.assertEqual(fm.n, 3)
        self.assertEqual(fm.accuracy, 1.0)
        self.assertLess(fm.log_loss, 1.0)  # all high-confidence correct

    def test_zero_accuracy_when_all_wrong(self):
        scored = [
            self._make_scored({"home_win": 0.90, "draw": 0.05, "away_win": 0.05}, "away_win"),
            self._make_scored({"home_win": 0.05, "draw": 0.90, "away_win": 0.05}, "home_win"),
        ]
        fm = bps.compute_family_metrics(scored, "final")
        self.assertEqual(fm.accuracy, 0.0)

    def test_log_loss_penalizes_overconfidence(self):
        confident_wrong = [
            self._make_scored({"home_win": 0.99, "draw": 0.005, "away_win": 0.005}, "away_win"),
        ]
        modest_wrong = [
            self._make_scored({"home_win": 0.50, "draw": 0.25, "away_win": 0.25}, "away_win"),
        ]
        ll_conf = bps.compute_family_metrics(confident_wrong, "final").log_loss
        ll_mod = bps.compute_family_metrics(modest_wrong, "final").log_loss
        self.assertGreater(ll_conf, ll_mod)

    def test_calibration_buckets_have_non_empty_entries(self):
        scored = []
        for conf in [0.15, 0.25, 0.35, 0.55, 0.65, 0.75, 0.85, 0.95]:
            scored.append(
                self._make_scored(
                    {"home_win": conf, "draw": (1 - conf) / 2, "away_win": (1 - conf) / 2},
                    "home_win",
                )
            )
        fm = bps.compute_family_metrics(scored, "final")
        self.assertGreater(len(fm.calibration_buckets), 0)

    def test_family_metrics_empty_for_missing_family(self):
        scored = [
            self._make_scored({"home_win": 0.60, "draw": 0.25, "away_win": 0.15}, "home_win"),
        ]
        fm = bps.compute_family_metrics(scored, "blended")
        self.assertEqual(fm.n, 0)
        self.assertEqual(fm.accuracy, 0.0)

    def test_metrics_handles_zero_matches(self):
        fm = bps.compute_family_metrics([], "final")
        self.assertEqual(fm.n, 0)


# ---------------------------------------------------------------------------
# Pipeline integration tests
# ---------------------------------------------------------------------------

class PipelineIntegrationTests(unittest.TestCase):
    """Test the full pipeline end-to-end with temp directories."""

    def test_full_pipeline_exact_match_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            # Write a valid snapshot
            payload = make_snapshot_payload(
                fixture_date="2026-06-21",
                home_code="NL",
                away_code="SE",
                stage="t_minus_1",
                probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
            )
            write_temp_snapshot(snap_root, payload)

            # Result rows with a matching result
            rows = [
                make_result_row(
                    date_str="2026-06-21", home_code="NL", away_code="SE",
                    home_goals=2, away_goals=1,
                ),
            ]

            result = bps.run_pipeline(snap_root, rows)

            self.assertEqual(result["sample_size"], 1)
            self.assertEqual(result["join_diagnostics"]["exact"], 1)
            self.assertEqual(len(result["audit_rows"]), 1)
            self.assertEqual(result["audit_rows"][0]["outcome"], "home_win")
            self.assertTrue(result["audit_rows"][0]["correct"])

    def test_production_backtest_does_not_call_predictor_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()
            payload = make_snapshot_payload(
                fixture_date="2026-06-21",
                home_code="NL",
                away_code="SE",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload)
            rows = [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")]
            with patch.object(worldcup_predictor, "predict", side_effect=AssertionError("must use persisted snapshot probabilities only")):
                result = bps.run_pipeline(snap_root, rows)
        self.assertEqual(result["sample_size"], 1)

    def test_pipeline_reports_diagnostics_for_all_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            # Exact match
            payload1 = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload1)

            # Date-shifted match (result on -1 day)
            payload2 = make_snapshot_payload(
                fixture_date="2026-06-22", home_code="DE", away_code="BR",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload2)

            # Unmatched
            payload3 = make_snapshot_payload(
                fixture_date="2026-06-23", home_code="XY", away_code="ZZ",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload3)

            # Ambiguous: two results on adjacent dates
            payload4 = make_snapshot_payload(
                fixture_date="2026-06-24", home_code="FR", away_code="IQ",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload4)

            rows = [
                make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE"),
                make_result_row(date_str="2026-06-21", home_code="DE", away_code="BR"),  # date shift -1
                make_result_row(date_str="2026-06-23", home_code="FR", away_code="IQ"),
                make_result_row(date_str="2026-06-25", home_code="FR", away_code="IQ"),
            ]

            result = bps.run_pipeline(snap_root, rows)

            diag = result["join_diagnostics"]
            self.assertEqual(diag["exact"], 1)      # NL vs SE
            self.assertEqual(diag["date_shifted"], 1)  # DE vs BR
            self.assertEqual(diag["ambiguous"], 1)   # FR vs IQ (two adjacent)
            self.assertEqual(diag["unmatched"], 1)   # XY vs ZZ

    def test_pipeline_handles_empty_snapshot_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "empty"
            snap_root.mkdir()
            rows = [make_result_row()]
            result = bps.run_pipeline(snap_root, rows)
            self.assertEqual(result["sample_size"], 0)
            self.assertEqual(result["pipeline"]["snapshot_files_found"], 0)

    def test_pipeline_excludes_invalid_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            # Valid
            payload1 = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload1)

            # Invalid: bad probability mass
            payload2 = make_snapshot_payload(
                fixture_date="2026-06-22", home_code="DE", away_code="BR",
                stage="t_minus_1",
                probs_float={"home_win": 0.90, "draw": 0.50, "away_win": 0.30},
            )
            write_temp_snapshot(snap_root, payload2)

            rows = [
                make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE"),
                make_result_row(date_str="2026-06-22", home_code="DE", away_code="BR"),
            ]

            result = bps.run_pipeline(snap_root, rows)
            self.assertEqual(result["pipeline"]["invalid_snapshots"], 1)
            self.assertEqual(result["sample_size"], 1)  # only the valid one

    def test_excluded_snapshot_not_counted_in_backtest(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()
            payload = make_snapshot_payload(schema_version=2)
            payload["scheduled_offset_minutes"] = 10
            payload["data_as_of"] = "2026-06-20T14:29:23.456195+00:00"
            payload["stage_validation"] = {
                "status": "outside_window",
                "observed_offset_minutes": 10,
                "target_stage": "t_minus_75",
                "validated_at": "2026-06-20T14:29:23.456195+00:00",
            }
            payload["excluded_from_backtest"] = True
            payload["exclusion_reason"] = "stage_outside_allowed_window"
            payload["inputs"] = {"lineup_projection": {"home": [], "away": []}, "lineup_projection_coverage": {}}
            payload["shadow_predictions"] = {"lineup_shadow_v1": {"enabled": True}}
            write_temp_snapshot(snap_root, payload)
            result = bps.run_pipeline(
                snap_root,
                [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")],
            )
        self.assertEqual(result["sample_size"], 0)
        self.assertEqual(result["excluded_count"], 1)
        self.assertEqual(result["excluded_reason_counts"]["stage_outside_allowed_window"], 1)

    def test_legacy_v1_snapshot_remains_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()
            payload = make_snapshot_payload(schema_version=1)
            write_temp_snapshot(snap_root, payload)
            result = bps.run_pipeline(
                snap_root,
                [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")],
            )
            rec = bps.parse_snapshot_record(payload, "legacy.json")
        self.assertTrue(rec.is_valid)
        self.assertTrue(rec.legacy_unverified)
        self.assertFalse(rec.excluded_from_backtest)
        self.assertEqual(result["sample_size"], 1)
        self.assertEqual(result["per_stage_summaries"], {})

    def test_calibration_not_ready_below_minimum(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            for i, (home_code, away_code) in enumerate([
                ("NL", "SE"), ("DE", "BR"), ("ES", "SA"),
            ]):
                d = (date(2026, 6, 21) + timedelta(days=i)).isoformat()
                payload = make_snapshot_payload(
                    fixture_date=d, home_code=home_code, away_code=away_code,
                    stage="t_minus_1",
                )
                write_temp_snapshot(snap_root, payload)

            rows = [
                make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE"),
                make_result_row(date_str="2026-06-22", home_code="DE", away_code="BR"),
                make_result_row(date_str="2026-06-23", home_code="ES", away_code="SA"),
            ]

            result = bps.run_pipeline(snap_root, rows)
            self.assertEqual(result["sample_size"], 3)
            self.assertFalse(result["calibration_ready"])  # 3 < 30

    def test_per_stage_summaries_included(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            payload_t1 = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1",
            )
            add_v2_fields(payload_t1, 1440)
            write_temp_snapshot(snap_root, payload_t1)

            payload_t75 = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_75",
                generated_at="2026-06-20T10:00:00+00:00",
            )
            add_v2_fields(payload_t75, 75)
            write_temp_snapshot(snap_root, payload_t75)

            rows = [
                make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE"),
            ]

            result = bps.run_pipeline(snap_root, rows)
            self.assertIn("t_minus_1", result["per_stage_summaries"])
            self.assertIn("t_minus_75", result["per_stage_summaries"])
            # Production view should pick t_minus_75 (higher priority than t_minus_1)
            prod = result["audit_rows"]
            self.assertEqual(len(prod), 1)

    def test_report_markdown_renders_without_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            payload = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1",
            )
            add_v2_fields(payload, 1440)
            write_temp_snapshot(snap_root, payload)
            rows = [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")]
            result = bps.run_pipeline(snap_root, rows)

        report = bps.render_report_markdown(result)
        self.assertIn("# Production Snapshot Backtest", report)
        self.assertIn("## Pipeline", report)
        self.assertIn("## Join Diagnostics", report)
        self.assertIn("## Production Metrics", report)
        self.assertIn("Final Published Probabilities", report)
        self.assertIn("## Per-Stage Summaries", report)


# ---------------------------------------------------------------------------
# Audit detail tests
# ---------------------------------------------------------------------------

class AuditDetailTests(unittest.TestCase):
    """Test that audit rows contain all required fields."""

    def test_audit_row_contains_all_required_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()
            payload = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1", params_sha256="abc123",
                cal_probs_float={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
                blend_probs_float={"home_win": 0.59, "draw": 0.25, "away_win": 0.16},
            )
            write_temp_snapshot(snap_root, payload)
            rows = [make_result_row(date_str="2026-06-21", home_code="NL", away_code="SE")]
            result = bps.run_pipeline(snap_root, rows)

        self.assertEqual(len(result["audit_rows"]), 1)
        row = result["audit_rows"][0]

        # Identity fields
        self.assertIn("snapshot_path", row)
        self.assertIn("prediction_artifact", row)
        self.assertIn("stage", row)
        self.assertIn("generated_at", row)
        self.assertIn("params_sha256", row)
        self.assertEqual(row["params_sha256"], "abc123")

        # Fixture fields
        self.assertIn("fixture_date", row)
        self.assertIn("home_code", row)
        self.assertIn("away_code", row)

        # Result fields
        self.assertIn("result_date", row)
        self.assertIn("home_goals", row)
        self.assertIn("away_goals", row)
        self.assertIn("outcome", row)

        # Join diagnostic
        self.assertIn("join_method", row)
        self.assertIn("date_offset", row)

        # Probabilities
        self.assertIn("probabilities_float", row)
        self.assertIn("calibrated_probabilities_float", row)
        self.assertIn("blended_probabilities_float", row)

        # Metrics
        self.assertIn("brier", row)
        self.assertIn("correct", row)


# ---------------------------------------------------------------------------
# Snapshot file loading tests
# ---------------------------------------------------------------------------

class SnapshotLoadingTests(unittest.TestCase):
    """Test file-level operations."""

    def test_load_snapshot_files_finds_all_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            payload1 = make_snapshot_payload(
                fixture_date="2026-06-21", home_code="NL", away_code="SE",
                stage="t_minus_1",
            )
            payload2 = make_snapshot_payload(
                fixture_date="2026-06-22", home_code="ES", away_code="SA",
                stage="t_minus_1",
            )
            write_temp_snapshot(snap_root, payload1, "snap1.json")
            write_temp_snapshot(snap_root, payload2, "snap2.json")

            paths = bps.load_snapshot_files(snap_root)
            self.assertEqual(len(paths), 2)

    def test_load_snapshot_files_returns_empty_for_missing_dir(self):
        paths = bps.load_snapshot_files(Path("/nonexistent/path"))
        self.assertEqual(paths, [])

    def test_parse_snapshot_reads_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            payload = make_snapshot_payload()
            path = write_temp_snapshot(snap_root, payload, "test.json")
            parsed = bps.parse_snapshot(path)
            self.assertIsNotNone(parsed)
            self.assertEqual(parsed["schema_version"], 1)

    def test_parse_snapshot_handles_bom_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bom_test.json"
            content = json.dumps(make_snapshot_payload(), ensure_ascii=False, indent=2)
            path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
            parsed = bps.parse_snapshot(path)
            self.assertIsNotNone(parsed)


if __name__ == "__main__":
    unittest.main()
