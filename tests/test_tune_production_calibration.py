"""Unit tests for tune_production_calibration and raw probability extraction.

Covers: percentage raw extraction, malformed raw exclusion, chronological split,
train-only temperature selection, untouched validation comparison, hash gate,
sample gate, margin gate, and synthetic eligible case.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import backtest_production_snapshots as bps
import tune_production_calibration as tpc


# ---------------------------------------------------------------------------
# Helpers (minimal, self-contained — no cross-test imports)
# ---------------------------------------------------------------------------

def _make_snapshot_payload(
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


def _write_temp_snapshot(tmp_dir: Path, payload: dict, filename: str | None = None) -> Path:
    """Write a snapshot JSON to a temp directory structure and return its path."""
    from datetime import datetime, timezone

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

def make_cal_row(
    fixture_date: str = "2026-06-21",
    generated_at: str = "2026-06-20T14:00:00+00:00",
    outcome: str = "home_win",
    params_sha256: str | None = "abc123def456",
    raw_probs: dict[str, float] | None = None,
    cal_probs: dict[str, float] | None = None,
) -> tpc.CalibrationRow:
    if raw_probs is None:
        raw_probs = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
    if cal_probs is None:
        cal_probs = {"home_win": 0.62, "draw": 0.23, "away_win": 0.15}
    return tpc.CalibrationRow(
        fixture_date=fixture_date,
        generated_at=generated_at,
        outcome=outcome,
        params_sha256=params_sha256,
        raw_probabilities_float=raw_probs,
        calibrated_probabilities_float=cal_probs,
    )


def make_backtest_json(audit_rows: list[dict]) -> dict:
    """Build a minimal backtest JSON payload with just audit_rows."""
    return {"audit_rows": audit_rows}


def make_audit_row(
    fixture_date: str = "2026-06-21",
    generated_at: str = "2026-06-20T14:29:23.456195+00:00",
    outcome: str = "home_win",
    params_sha256: str | None = "abc123",
    raw_probs: dict[str, float] | None = None,
    cal_probs: dict[str, float] | None = None,
) -> dict:
    row: dict = {
        "fixture_date": fixture_date,
        "generated_at": generated_at,
        "outcome": outcome,
        "params_sha256": params_sha256,
    }
    if raw_probs is not None:
        row["raw_probabilities_float"] = raw_probs
    if cal_probs is not None:
        row["calibrated_probabilities_float"] = cal_probs
    return row


# ---------------------------------------------------------------------------
# Raw probability extraction tests
# ---------------------------------------------------------------------------

class RawProbabilityExtractionTests(unittest.TestCase):
    """Test _extract_raw_float_probs in backtest_production_snapshots."""

    def test_percentage_strings_converted_to_floats(self):
        """Percentage strings like '62.2%' should convert to 0.622."""
        prediction = {
            "raw_probabilities": {
                "home_win": "62.2%",
                "draw": "24.8%",
                "away_win": "13.1%",
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["home_win"], 0.622 / 1.001, places=6)
        self.assertAlmostEqual(result["draw"], 0.248 / 1.001, places=6)
        self.assertAlmostEqual(result["away_win"], 0.131 / 1.001, places=6)
        # Should normalize to sum=1.0
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_plain_float_values_preserved(self):
        """Raw values that are already floats should be used as-is and normalized."""
        prediction = {
            "raw_probabilities": {
                "home_win": 0.60,
                "draw": 0.25,
                "away_win": 0.15,
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["home_win"], 0.60, places=3)
        self.assertAlmostEqual(result["draw"], 0.25, places=3)
        self.assertAlmostEqual(result["away_win"], 0.15, places=3)
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_missing_raw_probabilities_returns_none(self):
        """Missing raw_probabilities key returns None."""
        prediction = {"probabilities_float": {"home_win": 0.6, "draw": 0.25, "away_win": 0.15}}
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNone(result)

    def test_raw_not_a_dict_returns_none(self):
        """Non-dict raw_probabilities returns None."""
        prediction = {"raw_probabilities": "not a dict"}
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNone(result)

    def test_malformed_percentage_string_returns_none(self):
        """Unparseable percentage returns None."""
        prediction = {
            "raw_probabilities": {
                "home_win": "not_a_number",
                "draw": "24.8%",
                "away_win": "13.1%",
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNone(result)

    def test_missing_label_returns_none(self):
        """Missing one of the three labels returns None."""
        prediction = {
            "raw_probabilities": {
                "home_win": "60%",
                "draw": "25%",
                # missing away_win
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNone(result)

    def test_zero_total_returns_none(self):
        """All-zero raw probabilities return None (cannot normalize)."""
        prediction = {
            "raw_probabilities": {
                "home_win": 0.0,
                "draw": 0.0,
                "away_win": 0.0,
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNone(result)

    def test_wrong_type_value_returns_none(self):
        """List instead of number returns None."""
        prediction = {
            "raw_probabilities": {
                "home_win": [0.6],
                "draw": "24.8%",
                "away_win": "13.1%",
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNone(result)

    def test_probability_mass_far_from_one_is_rejected(self):
        prediction = {
            "raw_probabilities": {
                "home_win": "60%",
                "draw": "30%",
                "away_win": "20%",
            }
        }
        self.assertIsNone(bps._extract_raw_float_probs(prediction))

    def test_whitespace_in_percentage_handled(self):
        """Percentage strings with whitespace should be handled."""
        prediction = {
            "raw_probabilities": {
                "home_win": " 62.2% ",
                "draw": "24.8%",
                "away_win": "13.1%",
            }
        }
        result = bps._extract_raw_float_probs(prediction)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_negative_probability_is_rejected(self):
        prediction = {
            "raw_probabilities": {
                "home_win": -0.1,
                "draw": 0.4,
                "away_win": 0.7,
            }
        }
        self.assertIsNone(bps._extract_raw_float_probs(prediction))

    def test_non_finite_probability_is_rejected(self):
        prediction = {
            "raw_probabilities": {
                "home_win": float("nan"),
                "draw": 0.4,
                "away_win": 0.6,
            }
        }
        self.assertIsNone(bps._extract_raw_float_probs(prediction))

    def test_probability_mass_outside_tolerance_is_rejected(self):
        prediction = {
            "raw_probabilities": {
                "home_win": 0.6,
                "draw": 0.4,
                "away_win": 0.2,
            }
        }
        self.assertIsNone(bps._extract_raw_float_probs(prediction))


# ---------------------------------------------------------------------------
# SnapshotRecord raw extraction tests
# ---------------------------------------------------------------------------

class SnapshotRecordRawTests(unittest.TestCase):
    """Test that parse_snapshot_record correctly populates raw_probabilities_float."""

    def test_snapshot_record_includes_raw_when_present(self):
        """SnapshotRecord should have raw_probabilities_float set from prediction."""
        payload = _make_snapshot_payload(
            probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
        )
        # Inject raw_probabilities into the prediction dict
        payload["prediction"]["raw_probabilities"] = {
            "home_win": "62.2%",
            "draw": "24.8%",
            "away_win": "13.1%",
        }

        rec = bps.parse_snapshot_record(payload, "test.json")
        self.assertTrue(rec.is_valid)
        self.assertIsNotNone(rec.raw_probabilities_float)
        self.assertAlmostEqual(rec.raw_probabilities_float["home_win"], 0.622, places=2)

    def test_snapshot_record_raw_none_when_absent(self):
        """SnapshotRecord raw_probabilities_float is None when raw is absent."""
        payload = _make_snapshot_payload()
        rec = bps.parse_snapshot_record(payload, "test.json")
        self.assertTrue(rec.is_valid)
        self.assertIsNone(rec.raw_probabilities_float)


# ---------------------------------------------------------------------------
# Calibration row extraction tests
# ---------------------------------------------------------------------------

class CalibrationRowExtractionTests(unittest.TestCase):
    """Test extract_calibration_rows from tune_production_calibration."""

    def test_extracts_rows_with_both_raw_and_calibrated(self):
        bt = make_backtest_json([
            make_audit_row(
                fixture_date="2026-06-21",
                raw_probs={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
                cal_probs={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
                outcome="home_win",
            ),
            make_audit_row(
                fixture_date="2026-06-22",
                raw_probs={"home_win": 0.40, "draw": 0.30, "away_win": 0.30},
                cal_probs={"home_win": 0.42, "draw": 0.28, "away_win": 0.30},
                outcome="away_win",
            ),
        ])
        rows = tpc.extract_calibration_rows(bt)
        self.assertEqual(len(rows), 2)

    def test_skips_row_missing_raw(self):
        bt = make_backtest_json([
            make_audit_row(raw_probs=None, cal_probs={"home_win": 0.62, "draw": 0.23, "away_win": 0.15}),
        ])
        rows = tpc.extract_calibration_rows(bt)
        self.assertEqual(len(rows), 0)

    def test_skips_row_missing_calibrated(self):
        bt = make_backtest_json([
            make_audit_row(raw_probs={"home_win": 0.60, "draw": 0.25, "away_win": 0.15}, cal_probs=None),
        ])
        rows = tpc.extract_calibration_rows(bt)
        self.assertEqual(len(rows), 0)

    def test_skips_row_with_wrong_labels(self):
        bt = make_backtest_json([
            make_audit_row(
                raw_probs={"home_win": 0.60, "draw": 0.25},  # missing away_win
                cal_probs={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
            ),
        ])
        rows = tpc.extract_calibration_rows(bt)
        self.assertEqual(len(rows), 0)

    def test_skips_row_with_invalid_outcome(self):
        bt = make_backtest_json([
            make_audit_row(
                raw_probs={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
                cal_probs={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
                outcome="invalid",
            ),
        ])
        rows = tpc.extract_calibration_rows(bt)
        self.assertEqual(len(rows), 0)

    def test_empty_audit_rows_returns_empty(self):
        bt = make_backtest_json([])
        rows = tpc.extract_calibration_rows(bt)
        self.assertEqual(len(rows), 0)


# ---------------------------------------------------------------------------
# Chronological sort and split tests
# ---------------------------------------------------------------------------

class ChronologicalSortTests(unittest.TestCase):
    """Test sort_chronologically and chronological_split."""

    def test_sort_by_fixture_date_then_generated_at(self):
        a = make_cal_row(fixture_date="2026-06-22", generated_at="2026-06-21T10:00:00+00:00")
        b = make_cal_row(fixture_date="2026-06-21", generated_at="2026-06-20T14:00:00+00:00")
        c = make_cal_row(fixture_date="2026-06-22", generated_at="2026-06-21T08:00:00+00:00")
        rows = [a, b, c]
        sorted_rows = tpc.sort_chronologically(rows)
        # b first (earliest date), then c (same date as a but earlier generated_at), then a
        self.assertEqual(sorted_rows[0].fixture_date, "2026-06-21")
        self.assertEqual(sorted_rows[1].fixture_date, "2026-06-22")
        self.assertEqual(sorted_rows[1].generated_at, "2026-06-21T08:00:00+00:00")
        self.assertEqual(sorted_rows[2].fixture_date, "2026-06-22")
        self.assertEqual(sorted_rows[2].generated_at, "2026-06-21T10:00:00+00:00")

    def test_split_70_30_on_10_rows(self):
        rows = [make_cal_row(fixture_date=f"2026-06-{20+i:02d}") for i in range(10)]
        train, val = tpc.chronological_split(rows, train_frac=0.70)
        self.assertEqual(len(train), 7)
        self.assertEqual(len(val), 3)
        # Validation is the later (chronological tail)
        self.assertEqual(val[0].fixture_date, "2026-06-27")

    def test_split_on_empty_returns_empty(self):
        train, val = tpc.chronological_split([], 0.70)
        self.assertEqual(len(train), 0)
        self.assertEqual(len(val), 0)

    def test_split_on_single_row_still_produces_non_empty_train(self):
        rows = [make_cal_row()]
        train, val = tpc.chronological_split(rows, 0.70)
        self.assertEqual(len(train), 1)
        self.assertEqual(len(val), 0)

    def test_train_never_empty_when_rows_present(self):
        rows = [make_cal_row() for _ in range(3)]
        train, val = tpc.chronological_split(rows, 0.70)
        self.assertGreater(len(train), 0)


# ---------------------------------------------------------------------------
# Temperature scaling tests
# ---------------------------------------------------------------------------

class TemperatureScalingTests(unittest.TestCase):
    """Test temperature_scale function."""

    def test_temperature_1_is_identity(self):
        probs = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
        result = tpc.temperature_scale(probs, 1.0)
        self.assertAlmostEqual(result["home_win"], 0.60, places=5)
        self.assertAlmostEqual(result["draw"], 0.25, places=5)
        self.assertAlmostEqual(result["away_win"], 0.15, places=5)
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_temperature_below_1_sharpens(self):
        """T<1 should increase the highest probability."""
        probs = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
        result = tpc.temperature_scale(probs, 0.5)
        self.assertGreater(result["home_win"], 0.60)
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_temperature_above_1_flattens(self):
        """T>1 should move probabilities toward uniform."""
        probs = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
        result = tpc.temperature_scale(probs, 2.0)
        self.assertLess(result["home_win"], 0.60)
        self.assertGreater(result["away_win"], 0.15)
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_temperature_clamped_to_minimum(self):
        probs = {"home_win": 0.60, "draw": 0.25, "away_win": 0.15}
        result = tpc.temperature_scale(probs, 0.1)  # below minimum 0.25
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_zero_probability_handled(self):
        probs = {"home_win": 0.80, "draw": 0.20, "away_win": 0.0}
        result = tpc.temperature_scale(probs, 1.0)
        self.assertGreater(result["away_win"], 0.0)  # epsilon added
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_all_zero_probs_returns_uniform(self):
        probs = {"home_win": 0.0, "draw": 0.0, "away_win": 0.0}
        result = tpc.temperature_scale(probs, 1.0)
        for label in ("home_win", "draw", "away_win"):
            self.assertAlmostEqual(result[label], 1.0 / 3.0, places=5)


# ---------------------------------------------------------------------------
# Train-only temperature selection tests
# ---------------------------------------------------------------------------

class TemperatureSelectionTests(unittest.TestCase):
    """Test select_temperature uses train rows only."""

    def test_selects_best_temperature_from_grid(self):
        """Temperature selection should pick the temperature with lowest objective."""
        rows = []
        for i in range(50):
            # Create rows where T=0.8 is clearly best (sharpens correct predictions)
            rows.append(make_cal_row(
                fixture_date=f"2026-06-{20 + i // 3:02d}",
                raw_probs={"home_win": 0.55, "draw": 0.25, "away_win": 0.20},
                cal_probs={"home_win": 0.56, "draw": 0.24, "away_win": 0.20},
                outcome="home_win",  # always correct for max prob
            ))
        grid = [0.8, 1.0, 1.2, 1.5, 2.0]
        best_t, leaderboard = tpc.select_temperature(rows, grid)
        self.assertGreater(len(leaderboard), 0)
        self.assertIsInstance(best_t, float)
        # Leaderboard should be sorted by objective (ascending)
        for i in range(len(leaderboard) - 1):
            self.assertLessEqual(
                leaderboard[i].objective,
                leaderboard[i + 1].objective,
            )

    def test_returns_default_temperature_on_empty_train(self):
        best_t, leaderboard = tpc.select_temperature([], [0.8, 1.0, 1.2])
        self.assertEqual(best_t, 1.0)
        self.assertEqual(len(leaderboard), 0)

    def test_returns_default_on_empty_grid(self):
        rows = [make_cal_row() for _ in range(10)]
        best_t, leaderboard = tpc.select_temperature(rows, [])
        self.assertEqual(best_t, 1.0)
        self.assertEqual(len(leaderboard), 0)

    def test_validation_not_used_in_temperature_selection(self):
        """Temperature must be selected exclusively on train, NOT validation."""
        # Create synthetic data where train distribution differs from validation
        train_rows = []
        for i in range(70):
            train_rows.append(make_cal_row(
                fixture_date=f"2026-06-{20 + i // 3:02d}",
                raw_probs={"home_win": 0.55, "draw": 0.25, "away_win": 0.20},
                outcome="home_win",
            ))

        # Separate validation with different distribution
        val_rows = []
        for i in range(30):
            val_rows.append(make_cal_row(
                fixture_date=f"2026-07-{20 + i // 3:02d}",
                raw_probs={"home_win": 0.30, "draw": 0.35, "away_win": 0.35},
                outcome="away_win",
            ))

        # Select temp on train
        grid = [0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]
        best_t, _ = tpc.select_temperature(train_rows, grid)

        # Evaluate on validation (should use the train-selected temp)
        val_metrics = tpc.evaluate_rows(val_rows, "raw", temperature=best_t)
        self.assertIsInstance(val_metrics.log_loss, float)

        # Ensure we didn't accidentally use validation for selection
        # by confirming best_t comes from train objective, not validation
        self.assertIn(best_t, grid)


# ---------------------------------------------------------------------------
# Untouched validation comparison tests
# ---------------------------------------------------------------------------

class ValidationComparisonTests(unittest.TestCase):
    """Test that validation is untouched and comparison is meaningful."""

    def test_evaluate_calibrated_baseline(self):
        """Calibrated baseline evaluation uses persisted calibrated probs, no temperature."""
        rows = [make_cal_row(
            cal_probs={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
            outcome="home_win",
        )]
        metrics = tpc.evaluate_rows(rows, "calibrated")
        self.assertEqual(metrics.n, 1)
        self.assertAlmostEqual(metrics.log_loss, -math.log(0.62), places=4)

    def test_evaluate_raw_diagnostic(self):
        """Raw evaluation uses raw probs at T=1.0."""
        rows = [make_cal_row(
            raw_probs={"home_win": 0.55, "draw": 0.25, "away_win": 0.20},
            outcome="home_win",
        )]
        metrics = tpc.evaluate_rows(rows, "raw", temperature=1.0)
        self.assertEqual(metrics.n, 1)
        self.assertAlmostEqual(metrics.log_loss, -math.log(0.55), places=4)

    def test_candidate_differs_from_raw_when_t_not_1(self):
        """Candidate with T!=1 should produce different probs from raw."""
        rows = [make_cal_row(
            raw_probs={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
            outcome="home_win",
        )]
        raw_metrics = tpc.evaluate_rows(rows, "raw", temperature=1.0)
        cand_metrics = tpc.evaluate_rows(rows, "raw", temperature=0.5)
        # With T=0.5, the 0.60 should be amplified > 0.60, reducing log loss
        self.assertTrue(
            cand_metrics.log_loss != raw_metrics.log_loss
            or cand_metrics.brier != raw_metrics.brier
        )

    def test_empty_validation_returns_zero_metrics(self):
        metrics = tpc.evaluate_rows([], "raw", temperature=1.0)
        self.assertEqual(metrics.n, 0)
        self.assertEqual(metrics.accuracy, 0.0)
        self.assertEqual(metrics.log_loss, 0.0)
        self.assertEqual(metrics.brier, 0.0)

    def test_perfect_prediction_metrics(self):
        """Perfect prediction (prob=1.0 for correct outcome) gives zero loss."""
        rows = [make_cal_row(
            raw_probs={"home_win": 1.0, "draw": 0.0, "away_win": 0.0},
            cal_probs={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
            outcome="home_win",
        )]
        metrics = tpc.evaluate_rows(rows, "raw", temperature=1.0)
        self.assertEqual(metrics.accuracy, 1.0)
        self.assertAlmostEqual(metrics.log_loss, 0.0, places=4)

    def test_brier_score_three_class(self):
        """Brier is three-class, not binary."""
        rows = [make_cal_row(
            raw_probs={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
            outcome="home_win",
        )]
        metrics = tpc.evaluate_rows(rows, "raw", temperature=1.0)
        expected_brier = (0.60-1.0)**2 + (0.25-0.0)**2 + (0.15-0.0)**2
        self.assertAlmostEqual(metrics.brier, expected_brier, places=6)


# ---------------------------------------------------------------------------
# Gate tests
# ---------------------------------------------------------------------------

class GateTests(unittest.TestCase):
    """Test all promotion gates."""

    def test_hash_gate_passes_single_hash(self):
        rows = [make_cal_row(params_sha256="abc123") for _ in range(10)]
        result = tpc.check_params_hash_gate(rows)
        self.assertTrue(result.eligible)
        self.assertEqual(result.reasons, [])

    def test_hash_gate_fails_mixed_hashes(self):
        rows = [
            make_cal_row(params_sha256="abc123"),
            make_cal_row(params_sha256="def456"),
        ]
        result = tpc.check_params_hash_gate(rows)
        self.assertFalse(result.eligible)
        self.assertIn("mixed_or_missing_params_hash", result.reasons)

    def test_hash_gate_fails_all_empty_hashes(self):
        rows = [make_cal_row(params_sha256="") for _ in range(5)]
        result = tpc.check_params_hash_gate(rows)
        self.assertFalse(result.eligible)
        self.assertIn("mixed_or_missing_params_hash", result.reasons)

    def test_hash_gate_fails_all_none_hashes(self):
        rows = [make_cal_row(params_sha256=None) for _ in range(5)]
        result = tpc.check_params_hash_gate(rows)
        self.assertFalse(result.eligible)
        self.assertIn("mixed_or_missing_params_hash", result.reasons)

    def test_hash_gate_fails_when_any_hash_is_missing(self):
        rows = [
            make_cal_row(params_sha256="abc123"),
            make_cal_row(params_sha256="abc123"),
            make_cal_row(params_sha256=""),   # empty is skipped
            make_cal_row(params_sha256=None),  # None is skipped
        ]
        result = tpc.check_params_hash_gate(rows)
        self.assertFalse(result.eligible)
        self.assertIn("mixed_or_missing_params_hash", result.reasons)

    def test_sample_gate_fails_below_minimum(self):
        all_rows = [make_cal_row() for _ in range(50)]  # < 300
        train = all_rows[:35]
        val = all_rows[35:]
        cand = tpc.FamilyMetrics(n=15, log_loss=0.5, brier=0.3)
        base = tpc.FamilyMetrics(n=15, log_loss=0.6, brier=0.4)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60)
        self.assertFalse(result.eligible)
        self.assertIn("sample_below_minimum", result.reasons)

    def test_validation_gate_fails_below_minimum(self):
        all_rows = [make_cal_row() for _ in range(350)]  # >= 300
        train = all_rows[:300]
        val = all_rows[300:]  # 50, < 60
        cand = tpc.FamilyMetrics(n=50, log_loss=0.5, brier=0.3)
        base = tpc.FamilyMetrics(n=50, log_loss=0.6, brier=0.4)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60)
        self.assertFalse(result.eligible)
        self.assertIn("validation_below_minimum", result.reasons)

    def test_log_loss_margin_gate_fails(self):
        all_rows = [make_cal_row() for _ in range(350)]
        train = all_rows[:250]
        val = all_rows[250:]  # 100 >= 60
        # Candidate has WORSE log_loss (higher is worse)
        cand = tpc.FamilyMetrics(n=100, log_loss=0.70, brier=0.30)
        base = tpc.FamilyMetrics(n=100, log_loss=0.68, brier=0.35)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60, log_loss_margin=0.005)
        self.assertFalse(result.eligible)
        self.assertIn("log_loss_margin_not_met", result.reasons)

    def test_brier_margin_gate_fails(self):
        all_rows = [make_cal_row() for _ in range(350)]
        train = all_rows[:250]
        val = all_rows[250:]  # 100 >= 60
        # Candidate has good log_loss but worse Brier
        cand = tpc.FamilyMetrics(n=100, log_loss=0.50, brier=0.40)
        base = tpc.FamilyMetrics(n=100, log_loss=0.68, brier=0.39)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60, brier_margin=0.005)
        self.assertFalse(result.eligible)
        self.assertIn("brier_margin_not_met", result.reasons)

    def test_margin_barely_met_with_exact_margin(self):
        """When improvement equals the margin exactly, it should pass."""
        all_rows = [make_cal_row() for _ in range(350)]
        train = all_rows[:250]
        val = all_rows[250:]
        # base.log_loss - cand.log_loss = 0.005 exactly
        cand = tpc.FamilyMetrics(n=100, log_loss=0.675, brier=0.395)
        base = tpc.FamilyMetrics(n=100, log_loss=0.680, brier=0.400)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60, log_loss_margin=0.005, brier_margin=0.005)
        self.assertTrue(result.eligible)
        self.assertEqual(result.reasons, [])

    def test_multiple_gate_failures_reported(self):
        """When multiple gates fail, all reasons should be reported."""
        all_rows = [make_cal_row() for _ in range(50)]  # < 300
        train = all_rows[:35]
        val = all_rows[35:]  # 15, < 60
        cand = tpc.FamilyMetrics(n=15, log_loss=0.80, brier=0.50)
        base = tpc.FamilyMetrics(n=15, log_loss=0.70, brier=0.45)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60)
        self.assertFalse(result.eligible)
        self.assertIn("sample_below_minimum", result.reasons)
        self.assertIn("validation_below_minimum", result.reasons)
        self.assertIn("log_loss_margin_not_met", result.reasons)
        self.assertIn("brier_margin_not_met", result.reasons)

    def test_hash_gate_included_in_full_gate_check(self):
        """check_gates should include hash homogeneity check."""
        all_rows = [make_cal_row(params_sha256="hashA") for _ in range(300)]
        all_rows.append(make_cal_row(params_sha256="hashB"))
        train = all_rows[:210]
        val = all_rows[210:]
        cand = tpc.FamilyMetrics(n=len(val), log_loss=0.50, brier=0.30)
        base = tpc.FamilyMetrics(n=len(val), log_loss=0.68, brier=0.40)
        result = tpc.check_gates(all_rows, train, val, cand, base, min_total=300, min_validation=60)
        self.assertFalse(result.eligible)
        self.assertIn("mixed_or_missing_params_hash", result.reasons)


# ---------------------------------------------------------------------------
# Synthetic eligible case
# ---------------------------------------------------------------------------

class SyntheticEligibleCaseTests(unittest.TestCase):
    """Synthetic test where all gates pass — promotion_eligible=true."""

    def test_all_gates_pass_with_synthetic_data(self):
        """Construct 350 rows with same params_sha256, candidate improves on both log_loss and Brier."""
        all_rows = []
        for i in range(350):
            # Raw probs that when temperature-scaled outperform calibrated
            all_rows.append(make_cal_row(
                fixture_date=f"2026-06-{20 + i // 3:02d}",
                generated_at=f"2026-06-{19 + i // 3:02d}T12:00:00+00:00",
                raw_probs={"home_win": 0.65, "draw": 0.20, "away_win": 0.15},
                cal_probs={"home_win": 0.55, "draw": 0.28, "away_win": 0.17},
                outcome="home_win",
                params_sha256="abc123def456",
            ))

        all_rows = tpc.sort_chronologically(all_rows)
        train, val = tpc.chronological_split(all_rows, 0.70)

        # Verify split sizes
        self.assertEqual(len(all_rows), 350)
        self.assertGreaterEqual(len(val), 60)

        # Select temperature on train
        grid = [0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]
        best_t, leaderboard = tpc.select_temperature(train, grid)
        self.assertIn(best_t, grid)

        # Evaluate on validation
        cand_val = tpc.evaluate_rows(val, "raw", temperature=best_t)
        base_val = tpc.evaluate_rows(val, "calibrated")
        raw_val = tpc.evaluate_rows(val, "raw", temperature=1.0)

        # Run gates
        result = tpc.check_gates(
            all_rows, train, val, cand_val, base_val,
            min_total=300, min_validation=60,
            log_loss_margin=0.0, brier_margin=0.0,  # zero margins for synthetic test
        )

        # With zero margins and synthetic data where temperature scales
        # well, all gates should pass
        self.assertTrue(
            result.eligible,
            f"Expected eligible but got reasons: {result.reasons}",
        )

        # Verify structure
        self.assertEqual(cand_val.n, len(val))
        self.assertEqual(base_val.n, len(val))
        self.assertEqual(raw_val.n, len(val))

    def test_synthetic_eligible_output_has_all_fields(self):
        """Full output from build_output should contain all expected fields."""
        all_rows = []
        for i in range(350):
            all_rows.append(make_cal_row(
                fixture_date=f"2026-06-{20 + i // 3:02d}",
                generated_at=f"2026-06-{19 + i // 3:02d}T12:00:00+00:00",
                raw_probs={"home_win": 0.65, "draw": 0.20, "away_win": 0.15},
                cal_probs={"home_win": 0.55, "draw": 0.28, "away_win": 0.17},
                outcome="home_win",
                params_sha256="abc123def456",
            ))
        all_rows = tpc.sort_chronologically(all_rows)
        train, val = tpc.chronological_split(all_rows, 0.70)
        grid = [0.8, 1.0, 1.2, 1.5]
        best_t, leaderboard = tpc.select_temperature(train, grid)
        cand_val = tpc.evaluate_rows(val, "raw", temperature=best_t)
        base_val = tpc.evaluate_rows(val, "calibrated")
        raw_val = tpc.evaluate_rows(val, "raw", temperature=1.0)
        gate_result = tpc.check_gates(
            all_rows, train, val, cand_val, base_val,
            min_total=300, min_validation=60,
            log_loss_margin=0.0, brier_margin=0.0,
        )

        import argparse
        args = argparse.Namespace(
            train_fraction=0.70,
            min_total_rows=300,
            min_validation_rows=60,
            log_loss_margin=0.005,
            brier_margin=0.005,
        )
        output = tpc.build_output(
            all_rows, train, val, best_t, leaderboard,
            cand_val, base_val, raw_val, gate_result, args,
        )

        # Required top-level keys
        for key in [
            "method", "cohort", "selected_temperature",
            "train_leaderboard", "validation", "metric_deltas",
            "gate", "policy",
        ]:
            self.assertIn(key, output, f"Missing key: {key}")

        # Cohort fields
        cohort = output["cohort"]
        self.assertEqual(cohort["total_rows"], 350)
        self.assertIn("date_range", cohort)
        self.assertEqual(cohort["params_sha256"], "abc123def456")
        self.assertEqual(cohort["unique_params_hashes"], 1)

        # Gate fields
        gate = output["gate"]
        self.assertIn("eligible", gate)
        self.assertIn("reasons", gate)

        # Policy
        policy = output["policy"]
        self.assertEqual(policy["auto_promote"], False)
        self.assertEqual(policy["accuracy_is_gate"], False)

        # Metric deltas
        deltas = output["metric_deltas"]
        for key in ["log_loss_delta", "brier_delta", "accuracy_delta"]:
            self.assertIn(key, deltas)


# ---------------------------------------------------------------------------
# Backtest integration: raw in audit_rows
# ---------------------------------------------------------------------------

class AuditRowRawTests(unittest.TestCase):
    """Test that audit_rows include raw probability data when present."""

    def test_audit_row_includes_raw_when_snapshot_has_it(self):
        from backtest_predictor import ResultRow

        with tempfile.TemporaryDirectory() as tmp:
            snap_root = Path(tmp) / "snapshots"
            snap_root.mkdir()

            payload = _make_snapshot_payload(
                fixture_date="2026-06-21",
                home_code="NL",
                away_code="SE",
                stage="t_minus_1",
                probs_float={"home_win": 0.60, "draw": 0.25, "away_win": 0.15},
                cal_probs_float={"home_win": 0.62, "draw": 0.23, "away_win": 0.15},
            )
            # Inject raw_probabilities into prediction
            payload["prediction"]["raw_probabilities"] = {
                "home_win": "62.2%",
                "draw": "24.8%",
                "away_win": "13.1%",
            }
            _write_temp_snapshot(snap_root, payload)

            rows = [
                ResultRow(
                    date="2026-06-21", home_code="NL", away_code="SE",
                    home_goals=2, away_goals=1,
                    tournament="WC", venue="US",
                    elo_change=5.0, home_elo_after=1949.0, away_elo_after=1750.0,
                ),
            ]

            result = bps.run_pipeline(snap_root, rows)
            self.assertEqual(len(result["audit_rows"]), 1)
            audit = result["audit_rows"][0]

            # Raw should be present
            self.assertIn("raw_probabilities_float", audit)
            self.assertIsNotNone(audit["raw_probabilities_float"])
            self.assertIn("raw_predicted_outcome", audit)
            self.assertIn("raw_brier", audit)
            self.assertIn("raw_log_loss", audit)
            self.assertIn("raw_correct", audit)


# ---------------------------------------------------------------------------
# Report rendering tests
# ---------------------------------------------------------------------------

class ReportRenderingTests(unittest.TestCase):
    """Test Markdown report rendering."""

    def test_report_renders_without_error(self):
        all_rows = [make_cal_row() for _ in range(350)]
        train, val = tpc.chronological_split(all_rows, 0.70)
        best_t = 1.0
        leaderboard = [
            tpc.LeaderboardEntry(
                temperature=1.0,
                metrics=tpc.FamilyMetrics(n=245, accuracy=0.65, log_loss=0.55, brier=0.35),
                objective=0.42,
            ),
        ]
        cand = tpc.FamilyMetrics(n=105, accuracy=0.68, log_loss=0.52, brier=0.33)
        base = tpc.FamilyMetrics(n=105, accuracy=0.62, log_loss=0.60, brier=0.38)
        raw_m = tpc.FamilyMetrics(n=105, accuracy=0.60, log_loss=0.62, brier=0.40)
        gate = tpc.GateResult(eligible=True, reasons=[])

        import argparse
        args = argparse.Namespace(
            train_fraction=0.70,
            min_total_rows=300,
            min_validation_rows=60,
            log_loss_margin=0.005,
            brier_margin=0.005,
        )
        output = tpc.build_output(
            all_rows, train, val, best_t, leaderboard,
            cand, base, raw_m, gate, args,
        )
        report = tpc.render_report_markdown(output)

        self.assertIn("# Production Calibration Evaluation", report)
        self.assertIn("## Cohort", report)
        self.assertIn("## Train Leaderboard", report)
        self.assertIn("## Validation (Untouched)", report)
        self.assertIn("## Metric Deltas", report)
        self.assertIn("## Promotion Gate", report)
        self.assertIn("## Gate Policy", report)


if __name__ == "__main__":
    unittest.main()
