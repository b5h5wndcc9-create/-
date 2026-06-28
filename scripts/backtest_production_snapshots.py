#!/usr/bin/env python3
"""Score immutable pre-match prediction snapshots against completed results.

This module NEVER regenerates historical predictions with current model code.
It reads frozen snapshot JSON files, joins them to completed Elo result rows,
and reports metrics per probability family using only the persisted probabilities.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TypeVar

from backtest_predictor import (
    ResultRow,
    load_latest,
    parse_row_date,
)
from feature_contracts import EXCLUSION_REASON_COUNTS


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STAGES = {"t_minus_1", "t_minus_75", "t_minus_15"}
STAGE_PRIORITY = ["t_minus_15", "t_minus_75", "t_minus_1"]
DEFAULT_SNAPSHOT_ROOT = Path(__file__).resolve().parent / "prediction_snapshots"
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "backtest_production_snapshots.json"
DEFAULT_REPORT_MD = Path(__file__).resolve().parent / "backtest_production_snapshots.md"
CALIBRATION_MIN_SAMPLE = 30
PROBABILITY_MASS_TOLERANCE = 0.005
ProductionViewRecord = TypeVar("ProductionViewRecord")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SnapshotRecord:
    """Parsed and validated snapshot ready for joining."""

    path: str
    generated_at: datetime
    stage: str
    fixture_date: str
    home_team: str
    away_team: str
    home_code: str
    away_code: str
    prediction_artifact: str
    params_sha256: str | None
    prediction: dict
    probabilities_float: dict[str, float]
    calibrated_probabilities_float: dict[str, float] | None
    blended_probabilities_float: dict[str, float] | None
    raw_probabilities_float: dict[str, float] | None
    lineup_projection_coverage: dict | None = None
    shadow_predictions: dict | None = None
    excluded_from_backtest: bool = False
    exclusion_reason: str | None = None
    legacy_unverified: bool = False
    validation_errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return len(self.validation_errors) == 0


@dataclass
class ScoredMatch:
    """One snapshot joined to one result row with all audit detail."""

    # Identity
    snapshot_path: str
    prediction_artifact: str
    stage: str
    generated_at: str
    params_sha256: str | None

    # Fixture
    fixture_date: str
    home_code: str
    away_code: str
    home_team: str
    away_team: str

    # Result
    result_date: str
    home_goals: int
    away_goals: int
    outcome: str
    tournament: str

    # Join diagnostic
    join_method: str  # exact | date_shifted
    date_offset: int  # days between fixture_date and result_date

    # Persisted probabilities (the only source of truth)
    probabilities_float: dict[str, float]
    calibrated_probabilities_float: dict[str, float] | None
    blended_probabilities_float: dict[str, float] | None

    # Computed per-family metrics
    prob_home_win: float = 0.0
    prob_draw: float = 0.0
    prob_away_win: float = 0.0
    predicted_outcome: str = ""
    outcome_probability: float = 0.0
    brier_final: float = 0.0
    log_loss_final: float = 0.0
    correct_final: bool = False

    cal_prob_home_win: float | None = None
    cal_prob_draw: float | None = None
    cal_prob_away_win: float | None = None
    cal_predicted_outcome: str | None = None
    cal_outcome_probability: float | None = None
    cal_brier: float | None = None
    cal_log_loss: float | None = None
    cal_correct: bool | None = None

    blend_prob_home_win: float | None = None
    blend_prob_draw: float | None = None
    blend_prob_away_win: float | None = None
    blend_predicted_outcome: str | None = None
    blend_outcome_probability: float | None = None
    blend_brier: float | None = None
    blend_log_loss: float | None = None
    blend_correct: bool | None = None

    raw_probabilities_float: dict[str, float] | None = None
    raw_prob_home_win: float | None = None
    raw_prob_draw: float | None = None
    raw_prob_away_win: float | None = None
    raw_predicted_outcome: str | None = None
    raw_outcome_probability: float | None = None
    raw_brier: float | None = None
    raw_log_loss: float | None = None
    raw_correct: bool | None = None
    legacy_unverified: bool = False


# ---------------------------------------------------------------------------
# Snapshot loading and validation
# ---------------------------------------------------------------------------

def load_snapshot_files(root: Path) -> list[Path]:
    """Recursively find all JSON snapshot files under *root*."""
    if not root.is_dir():
        return []
    return sorted(root.rglob("*.json"))


def parse_snapshot(path: Path) -> dict | None:
    """Read a single snapshot JSON file.  Returns *None* on parse failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return None


def validate_snapshot(payload: dict, path: str) -> list[str]:
    """Return a list of validation error strings (empty = valid)."""
    errors: list[str] = []

    # schema_version
    if not isinstance(payload.get("schema_version"), int):
        errors.append("missing or invalid schema_version")
    elif payload.get("schema_version") >= 2:
        if "scheduled_offset_minutes" not in payload:
            errors.append("missing scheduled_offset_minutes")
        elif not isinstance(payload.get("scheduled_offset_minutes"), (int, type(None))):
            errors.append("invalid scheduled_offset_minutes")
        data_as_of = payload.get("data_as_of")
        if not isinstance(data_as_of, str):
            errors.append("missing data_as_of")
        else:
            try:
                datetime.fromisoformat(data_as_of)
            except ValueError:
                errors.append(f"unparseable data_as_of: {data_as_of!r}")
        snapshot_inputs = payload.get("inputs")
        if not isinstance(snapshot_inputs, dict):
            errors.append("missing snapshot inputs")
        else:
            if not isinstance(snapshot_inputs.get("lineup_projection"), dict):
                errors.append("missing inputs.lineup_projection")
            if not isinstance(snapshot_inputs.get("lineup_projection_coverage"), dict):
                errors.append("missing inputs.lineup_projection_coverage")
        shadow_predictions = payload.get("shadow_predictions")
        if not isinstance(shadow_predictions, dict):
            errors.append("missing shadow_predictions")
        stage_validation = payload.get("stage_validation")
        if not isinstance(stage_validation, dict):
            errors.append("missing stage_validation")
        elif stage_validation.get("status") not in {"valid", "outside_window", "after_kickoff", "unverifiable"}:
            errors.append("invalid stage_validation.status")
        if not isinstance(payload.get("excluded_from_backtest"), bool):
            errors.append("missing or invalid excluded_from_backtest")
        if "exclusion_reason" not in payload:
            errors.append("missing exclusion_reason")

    # stage
    stage = payload.get("stage")
    if stage not in VALID_STAGES:
        errors.append(f"invalid or missing stage: {stage!r}")

    # generated_at
    generated_at = payload.get("generated_at")
    if not isinstance(generated_at, str):
        errors.append("missing generated_at")
    else:
        try:
            datetime.fromisoformat(generated_at)
        except ValueError:
            errors.append(f"unparseable generated_at: {generated_at!r}")

    # fixture
    fixture = payload.get("fixture")
    if not isinstance(fixture, dict):
        errors.append("missing or invalid fixture dict")
    else:
        fixture_date = fixture.get("date")
        if not isinstance(fixture_date, str):
            errors.append("missing fixture.date")
        else:
            try:
                date.fromisoformat(fixture_date)
            except ValueError:
                errors.append(f"unparseable fixture.date: {fixture_date!r}")

    # prediction
    prediction = payload.get("prediction")
    if not isinstance(prediction, dict):
        errors.append("missing or invalid prediction dict")
    else:
        inputs = prediction.get("inputs")
        if not isinstance(inputs, dict):
            errors.append("missing prediction.inputs")
        else:
            home_code = inputs.get("home_code")
            away_code = inputs.get("away_code")
            if not isinstance(home_code, str) or not home_code.strip():
                errors.append("missing or empty prediction.inputs.home_code")
            if not isinstance(away_code, str) or not away_code.strip():
                errors.append("missing or empty prediction.inputs.away_code")

        # probability mass check
        probs_float = prediction.get("probabilities_float")
        if isinstance(probs_float, dict):
            mass = sum(probs_float.get(k, 0.0) for k in ("home_win", "draw", "away_win"))
            if abs(mass - 1.0) > PROBABILITY_MASS_TOLERANCE:
                errors.append(f"probabilities_float mass {mass:.6f} outside tolerance")

    return errors


def parse_snapshot_record(payload: dict, path: str) -> SnapshotRecord:
    """Build a validated SnapshotRecord from a raw snapshot payload."""
    errors = validate_snapshot(payload, path)

    fixture = payload.get("fixture") or {}
    prediction = payload.get("prediction") or {}
    inputs = prediction.get("inputs") or {}
    workflow = prediction.get("workflow") or {}

    probs_float = _extract_float_probs(prediction, "probabilities_float")
    cal_probs = _extract_float_probs(prediction, "calibrated_probabilities_float")
    blend_probs = _extract_float_probs(prediction, "blended_probabilities_float")
    raw_probs = _extract_raw_float_probs(prediction)

    generated_at = _parse_datetime(payload.get("generated_at", ""))
    snapshot_inputs = payload.get("inputs") if isinstance(payload.get("inputs"), dict) else {}
    schema_version = payload.get("schema_version")
    legacy_unverified = schema_version == 1 or "stage_validation" not in payload
    excluded_from_backtest = bool(payload.get("excluded_from_backtest", False))
    exclusion_reason = payload.get("exclusion_reason") if isinstance(payload.get("exclusion_reason"), str) else None

    return SnapshotRecord(
        path=path,
        generated_at=generated_at or datetime.min.replace(tzinfo=timezone.utc),
        stage=payload.get("stage", ""),
        fixture_date=fixture.get("date", ""),
        home_team=fixture.get("home", ""),
        away_team=fixture.get("away", ""),
        home_code=inputs.get("home_code", ""),
        away_code=inputs.get("away_code", ""),
        prediction_artifact=payload.get("prediction_artifact", ""),
        params_sha256=workflow.get("params_sha256"),
        prediction=prediction,
        probabilities_float=probs_float,
        calibrated_probabilities_float=cal_probs,
        blended_probabilities_float=blend_probs,
        raw_probabilities_float=raw_probs,
        lineup_projection_coverage=snapshot_inputs.get("lineup_projection_coverage"),
        shadow_predictions=payload.get("shadow_predictions") if isinstance(payload.get("shadow_predictions"), dict) else None,
        excluded_from_backtest=excluded_from_backtest,
        exclusion_reason=exclusion_reason,
        legacy_unverified=legacy_unverified,
        validation_errors=errors,
    )


def _extract_float_probs(prediction: dict, key: str) -> dict[str, float] | None:
    """Extract a float probability family, returning None if absent or invalid."""
    probs = prediction.get(key)
    if not isinstance(probs, dict):
        return None
    result = {}
    for label in ("home_win", "draw", "away_win"):
        val = probs.get(label)
        if isinstance(val, (int, float)):
            result[label] = float(val)
        else:
            return None
    return result if len(result) == 3 else None


def _extract_raw_float_probs(prediction: dict) -> dict[str, float] | None:
    """Extract and normalize persisted raw_probabilities from snapshot.

    Raw probabilities may be percentage strings (e.g. "62.2%") or floats.
    Returns normalized float probabilities or None if malformed.
    """
    raw = prediction.get("raw_probabilities")
    if not isinstance(raw, dict):
        return None
    floats: dict[str, float] = {}
    for label in ("home_win", "draw", "away_win"):
        val = raw.get(label)
        if isinstance(val, str):
            stripped = val.strip()
            if not stripped.endswith("%"):
                return None
            try:
                floats[label] = float(stripped[:-1]) / 100.0
            except (ValueError, AttributeError):
                return None
        elif isinstance(val, (int, float)):
            floats[label] = float(val)
        else:
            return None
    if len(floats) != 3:
        return None
    if any(not math.isfinite(value) or value < 0.0 for value in floats.values()):
        return None
    total = sum(floats.values())
    if total <= 0 or abs(total - 1.0) > PROBABILITY_MASS_TOLERANCE:
        return None
    normalized = {k: v / total for k, v in floats.items()}
    return normalized


def _parse_datetime(value: str) -> datetime | None:
    """Parse an ISO datetime string.  Returns None on failure."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Joining snapshots to results
# ---------------------------------------------------------------------------

def _normalize_date(date_str: str) -> str:
    """Normalize a date string to YYYY-MM-DD format for reliable lookup."""
    try:
        return parse_row_date(date_str).isoformat()
    except ValueError:
        return date_str


def build_result_index(
    rows: list[ResultRow],
) -> dict[tuple[str, str, str], list[ResultRow]]:
    """Index ResultRows by (date, home_code, away_code) for fast lookup.

    Dates are normalized to YYYY-MM-DD so that eloratings.net format
    (e.g. 2026-6-21) matches snapshot format (e.g. 2026-06-21).
    """
    index: dict[tuple[str, str, str], list[ResultRow]] = {}
    for row in rows:
        key = (_normalize_date(row.date), row.home_code, row.away_code)
        index.setdefault(key, []).append(row)
    return index


@dataclass
class JoinResult:
    """Outcome of joining one snapshot to result rows."""

    matched_row: ResultRow | None
    join_method: str  # exact | date_shifted | ambiguous | unmatched
    date_offset: int  # 0 for exact, +/-1 for shifted


def join_snapshot_to_results(
    record: SnapshotRecord,
    index: dict[tuple[str, str, str], list[ResultRow]],
) -> JoinResult:
    """Join a single validated snapshot to result rows.

    Strategy:
    1. Try exact match on (fixture_date, home_code, away_code).
    2. If no exact match, try adjacent dates (+/-1 day).
       Only accept when the candidate is unique across all adjacent dates.
    3. Classify as unambiguous date_shifted or ambiguous.
    """
    codes = (record.home_code, record.away_code)
    fixture_date_normalized = _normalize_date(record.fixture_date)

    # -- exact match --
    exact_key = (fixture_date_normalized, *codes)
    exact_rows = index.get(exact_key, [])
    if len(exact_rows) == 1:
        return JoinResult(exact_rows[0], "exact", 0)
    if len(exact_rows) > 1:
        # Multiple rows for same date+teams: pick first (shouldn't happen)
        return JoinResult(exact_rows[0], "exact", 0)

    # -- adjacent date search --
    candidates: list[tuple[ResultRow, int]] = []
    for offset in (-1, 1):
        adj_date = _shift_date(fixture_date_normalized, offset)
        if adj_date is None:
            continue
        adj_key = (adj_date, *codes)
        for row in index.get(adj_key, []):
            candidates.append((row, offset))

    if len(candidates) == 1:
        row, offset = candidates[0]
        return JoinResult(row, "date_shifted", offset)
    if len(candidates) > 1:
        return JoinResult(None, "ambiguous", 0)

    return JoinResult(None, "unmatched", 0)


def _shift_date(date_str: str, days: int) -> str | None:
    """Shift a YYYY-MM-DD string by *days*.  Returns None on parse failure."""
    from datetime import timedelta

    try:
        d = parse_row_date(date_str)
        return (d + timedelta(days=days)).isoformat()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate_snapshots(
    records: list[SnapshotRecord],
    stage_priority: list[str] | None = None,
) -> list[SnapshotRecord]:
    """Deduplicate snapshots for the same (fixture_date, home_code, away_code, stage).

    Within each fixture+stage group, keep the most recent generated_at.
    """
    if stage_priority is None:
        stage_priority = STAGE_PRIORITY

    groups: dict[tuple[str, str, str, str], list[SnapshotRecord]] = {}
    for rec in records:
        key = (rec.fixture_date, rec.home_code, rec.away_code, rec.stage)
        groups.setdefault(key, []).append(rec)

    deduped: list[SnapshotRecord] = []
    for key, group in groups.items():
        # Keep most recent generated_at
        best = max(group, key=lambda r: r.generated_at)
        deduped.append(best)

    return deduped


def select_production_view(
    records: list[ProductionViewRecord],
    stage_priority: list[str] | None = None,
) -> list[ProductionViewRecord]:
    """Select the closest available pre-kickoff record for each fixture."""
    priority = stage_priority or STAGE_PRIORITY
    priority_map = {stage: index for index, stage in enumerate(priority)}
    groups: dict[tuple[str, str, str], list[ProductionViewRecord]] = {}
    for record in records:
        key = (record.fixture_date, record.home_code, record.away_code)
        groups.setdefault(key, []).append(record)

    selected: list[ProductionViewRecord] = []
    for group in groups.values():
        best_priority = min(priority_map.get(record.stage, 99) for record in group)
        best_stage_records = [
            record for record in group if priority_map.get(record.stage, 99) == best_priority
        ]
        selected.append(max(best_stage_records, key=lambda record: record.generated_at))
    return selected


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_snapshot_against_result(
    record: SnapshotRecord,
    result_row: ResultRow,
    join_result: JoinResult,
) -> ScoredMatch:
    """Score one snapshot against a matched result using ONLY persisted probabilities."""
    sm = ScoredMatch(
        snapshot_path=record.path,
        prediction_artifact=record.prediction_artifact,
        stage=record.stage,
        generated_at=record.generated_at.isoformat(),
        params_sha256=record.params_sha256,
        fixture_date=record.fixture_date,
        home_code=record.home_code,
        away_code=record.away_code,
        home_team=record.home_team,
        away_team=record.away_team,
        result_date=result_row.date,
        home_goals=result_row.home_goals,
        away_goals=result_row.away_goals,
        outcome=result_row.outcome,
        tournament=result_row.tournament,
        join_method=join_result.join_method,
        date_offset=join_result.date_offset,
        probabilities_float=record.probabilities_float,
        calibrated_probabilities_float=record.calibrated_probabilities_float,
        blended_probabilities_float=record.blended_probabilities_float,
        raw_probabilities_float=record.raw_probabilities_float,
        legacy_unverified=record.legacy_unverified,
    )

    # Score final probabilities
    _score_family(sm, record.probabilities_float, "final")
    _score_family(sm, record.calibrated_probabilities_float, "cal")
    _score_family(sm, record.blended_probabilities_float, "blend")
    _score_family(sm, record.raw_probabilities_float, "raw")

    return sm


def _score_family(sm: ScoredMatch, probs: dict[str, float] | None, family: str) -> None:
    """Compute per-family metrics and store on the ScoredMatch."""
    if probs is None:
        return

    h = probs.get("home_win", 0.0)
    d = probs.get("draw", 0.0)
    a = probs.get("away_win", 0.0)
    predicted = max(
        [("home_win", h), ("draw", d), ("away_win", a)],
        key=lambda x: x[1],
    )[0]
    outcome_prob = probs.get(sm.outcome, 0.0)
    brier = _brier_score(probs, sm.outcome)
    log_loss = -math.log(max(1e-12, outcome_prob))
    correct = predicted == sm.outcome

    if family == "final":
        sm.prob_home_win = h
        sm.prob_draw = d
        sm.prob_away_win = a
        sm.predicted_outcome = predicted
        sm.outcome_probability = outcome_prob
        sm.brier_final = brier
        sm.log_loss_final = log_loss
        sm.correct_final = correct
    elif family == "cal":
        sm.cal_prob_home_win = h
        sm.cal_prob_draw = d
        sm.cal_prob_away_win = a
        sm.cal_predicted_outcome = predicted
        sm.cal_outcome_probability = outcome_prob
        sm.cal_brier = brier
        sm.cal_log_loss = log_loss
        sm.cal_correct = correct
    elif family == "blend":
        sm.blend_prob_home_win = h
        sm.blend_prob_draw = d
        sm.blend_prob_away_win = a
        sm.blend_predicted_outcome = predicted
        sm.blend_outcome_probability = outcome_prob
        sm.blend_brier = brier
        sm.blend_log_loss = log_loss
        sm.blend_correct = correct
    elif family == "raw":
        sm.raw_prob_home_win = h
        sm.raw_prob_draw = d
        sm.raw_prob_away_win = a
        sm.raw_predicted_outcome = predicted
        sm.raw_outcome_probability = outcome_prob
        sm.raw_brier = brier
        sm.raw_log_loss = log_loss
        sm.raw_correct = correct


def _brier_score(probs: dict[str, float], actual: str) -> float:
    """Three-class Brier score."""
    labels = ("home_win", "draw", "away_win")
    return sum((probs.get(label, 0.0) - (1.0 if label == actual else 0.0)) ** 2 for label in labels)


# ---------------------------------------------------------------------------
# Metrics aggregation
# ---------------------------------------------------------------------------

@dataclass
class FamilyMetrics:
    """Aggregated metrics for one probability family."""

    family: str
    n: int = 0
    accuracy: float = 0.0
    log_loss: float = 0.0
    brier: float = 0.0
    calibration_buckets: list[dict] = field(default_factory=list)


def compute_family_metrics(
    scored: list[ScoredMatch],
    family: str,
) -> FamilyMetrics:
    """Compute metrics for one probability family across all scored matches."""
    # Select matches that have this family
    if family == "final":
        matches = [s for s in scored if s.probabilities_float]
        predicted_getter = lambda s: s.predicted_outcome
        outcome_prob_getter = lambda s: s.outcome_probability
    elif family == "calibrated":
        matches = [s for s in scored if s.calibrated_probabilities_float is not None]
        predicted_getter = lambda s: s.cal_predicted_outcome  # type: ignore[union-attr]
        outcome_prob_getter = lambda s: s.cal_outcome_probability  # type: ignore[union-attr]
    elif family == "blended":
        matches = [s for s in scored if s.blended_probabilities_float is not None]
        predicted_getter = lambda s: s.blend_predicted_outcome  # type: ignore[union-attr]
        outcome_prob_getter = lambda s: s.blend_outcome_probability  # type: ignore[union-attr]
    elif family == "raw":
        matches = [s for s in scored if s.raw_probabilities_float is not None]
        predicted_getter = lambda s: s.raw_predicted_outcome  # type: ignore[union-attr]
        outcome_prob_getter = lambda s: s.raw_outcome_probability  # type: ignore[union-attr]
    else:
        return FamilyMetrics(family=family)

    n = len(matches)
    if n == 0:
        return FamilyMetrics(family=family, n=0)

    correct = sum(1 for s in matches if predicted_getter(s) == s.outcome)
    accuracy = correct / n
    log_loss = sum(-math.log(max(1e-12, outcome_prob_getter(s))) for s in matches) / n
    brier = sum(_brier_for_match(s, family) for s in matches) / n
    buckets = _calibration_buckets(matches, family)

    return FamilyMetrics(
        family=family,
        n=n,
        accuracy=round(accuracy, 4),
        log_loss=round(log_loss, 4),
        brier=round(brier, 4),
        calibration_buckets=buckets,
    )


def _brier_for_match(sm: ScoredMatch, family: str) -> float:
    """Compute Brier score for one match using the given family."""
    if family == "final":
        probs = {"home_win": sm.prob_home_win, "draw": sm.prob_draw, "away_win": sm.prob_away_win}
    elif family == "calibrated":
        probs = {
            "home_win": sm.cal_prob_home_win or 0.0,
            "draw": sm.cal_prob_draw or 0.0,
            "away_win": sm.cal_prob_away_win or 0.0,
        }
    elif family == "blended":
        probs = {
            "home_win": sm.blend_prob_home_win or 0.0,
            "draw": sm.blend_prob_draw or 0.0,
            "away_win": sm.blend_prob_away_win or 0.0,
        }
    elif family == "raw":
        probs = {
            "home_win": sm.raw_prob_home_win or 0.0,
            "draw": sm.raw_prob_draw or 0.0,
            "away_win": sm.raw_prob_away_win or 0.0,
        }
    else:
        return 0.0
    return _brier_score(probs, sm.outcome)


def _calibration_buckets(
    scored: list[ScoredMatch],
    family: str,
) -> list[dict]:
    """Build calibration buckets (10% bins) for a probability family."""
    if family == "final":
        max_prob = lambda s: max(s.prob_home_win, s.prob_draw, s.prob_away_win)
        predicted = lambda s: s.predicted_outcome
    elif family == "calibrated":
        max_prob = lambda s: max(s.cal_prob_home_win or 0, s.cal_prob_draw or 0, s.cal_prob_away_win or 0)
        predicted = lambda s: s.cal_predicted_outcome or ""
    elif family == "blended":
        max_prob = lambda s: max(s.blend_prob_home_win or 0, s.blend_prob_draw or 0, s.blend_prob_away_win or 0)
        predicted = lambda s: s.blend_predicted_outcome or ""
    elif family == "raw":
        max_prob = lambda s: max(s.raw_prob_home_win or 0, s.raw_prob_draw or 0, s.raw_prob_away_win or 0)
        predicted = lambda s: s.raw_predicted_outcome or ""
    else:
        return []

    buckets = []
    for low in range(0, 100, 10):
        high = low + 10
        rows = [s for s in scored if low / 100 <= max_prob(s) < high / 100]
        if not rows:
            continue
        buckets.append({
            "bucket": f"{low}-{high}%",
            "n": len(rows),
            "avg_confidence": round(sum(max_prob(r) for r in rows) / len(rows), 3),
            "hit_rate": round(sum(1 for r in rows if predicted(r) == r.outcome) / len(rows), 3),
        })
    return buckets


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    snapshot_root: Path,
    result_rows: list[ResultRow],
    stage_priority: list[str] | None = None,
) -> dict:
    """Run the full pipeline: load -> validate -> join -> dedup -> score -> report.

    Returns a dict with summary, diagnostics, per-stage summaries, and audit rows.
    """
    if stage_priority is None:
        stage_priority = STAGE_PRIORITY

    # 1. Load and parse snapshots
    paths = load_snapshot_files(snapshot_root)
    raw_payloads: list[tuple[dict, str]] = []
    load_errors = 0
    for p in paths:
        payload = parse_snapshot(p)
        if payload is None:
            load_errors += 1
            continue
        raw_payloads.append((payload, str(p.resolve())))

    # 2. Parse into records
    records: list[SnapshotRecord] = []
    invalid_count = 0
    for payload, path_str in raw_payloads:
        rec = parse_snapshot_record(payload, path_str)
        if rec.is_valid:
            records.append(rec)
        else:
            invalid_count += 1

    # 3. Deduplicate per stage
    deduped = deduplicate_snapshots(records, stage_priority)
    excluded_records = [rec for rec in deduped if rec.excluded_from_backtest]
    excluded_reason_counts = dict(EXCLUSION_REASON_COUNTS)
    for rec in excluded_records:
        reason = rec.exclusion_reason or "unknown"
        excluded_reason_counts[reason] = excluded_reason_counts.get(reason, 0) + 1
    eligible_records = [rec for rec in deduped if not rec.excluded_from_backtest]

    # 4. Build result index
    index = build_result_index(result_rows)

    # 5. Join (against all deduped records for full diagnostics)
    join_diagnostics: dict[str, int] = {"exact": 0, "date_shifted": 0, "ambiguous": 0, "unmatched": 0, "invalid": invalid_count}
    joined: list[tuple[SnapshotRecord, ResultRow, JoinResult]] = []
    unmatched_snapshots: list[dict] = []

    for rec in eligible_records:
        jr = join_snapshot_to_results(rec, index)
        if jr.matched_row is not None:
            joined.append((rec, jr.matched_row, jr))
            join_diagnostics[jr.join_method] = join_diagnostics.get(jr.join_method, 0) + 1
        else:
            join_diagnostics[jr.join_method] = join_diagnostics.get(jr.join_method, 0) + 1
            if jr.join_method == "unmatched":
                unmatched_snapshots.append({
                    "fixture_date": rec.fixture_date,
                    "home_code": rec.home_code,
                    "away_code": rec.away_code,
                    "home_team": rec.home_team,
                    "away_team": rec.away_team,
                    "stage": rec.stage,
                    "path": rec.path,
                })

    # 6. Score
    all_scored = [
        score_snapshot_against_result(rec, row, jr)
        for rec, row, jr in joined
    ]

    # 7. Select production view (best stage per fixture)
    # Map scored matches back to their source records for selection
    production_scored = select_production_view(all_scored, stage_priority)
    production_scored.sort(key=lambda m: (m.fixture_date, m.home_code, m.away_code))

    # 8. Per-stage summaries
    per_stage_summaries: dict[str, dict] = {}
    for stage in VALID_STAGES:
        stage_scored = [s for s in all_scored if s.stage == stage and not s.legacy_unverified]
        if stage_scored:
            final_metrics = compute_family_metrics(stage_scored, "final")
            per_stage_summaries[stage] = _metrics_to_dict(final_metrics)

    # 9. Production metrics per family
    production_metrics: dict[str, dict] = {}
    for family in ["final", "calibrated", "blended", "raw"]:
        fm = compute_family_metrics(production_scored, family)
        production_metrics[family] = _metrics_to_dict(fm)

    # 10. Date range
    if production_scored:
        dates = sorted(set(sm.fixture_date for sm in production_scored))
        date_range = [dates[0], dates[-1]] if dates else []
    else:
        date_range = []

    # 11. Build result
    return {
        "pipeline": {
            "snapshot_root": str(snapshot_root.resolve()),
            "snapshot_files_found": len(paths),
            "load_errors": load_errors,
            "invalid_snapshots": invalid_count,
            "deduplicated_records": len(deduped),
            "eligible_records": len(eligible_records),
            "excluded_count": len(excluded_records),
            "legacy_unverified_count": sum(1 for rec in deduped if rec.legacy_unverified),
            "total_result_rows": len(result_rows),
        },
        "excluded_count": len(excluded_records),
        "excluded_reason_counts": excluded_reason_counts,
        "join_diagnostics": join_diagnostics,
        "unmatched_snapshots": unmatched_snapshots[:50],  # truncate for readability
        "sample_size": len(production_scored),
        "calibration_ready": len(production_scored) >= CALIBRATION_MIN_SAMPLE,
        "calibration_minimum": CALIBRATION_MIN_SAMPLE,
        "date_range": date_range,
        "production_metrics": production_metrics,
        "per_stage_summaries": per_stage_summaries,
        "stage_priority_used": stage_priority,
        "audit_rows": [_scored_to_dict(sm) for sm in production_scored],
    }


def _metrics_to_dict(fm: FamilyMetrics) -> dict:
    """Serialize FamilyMetrics to a plain dict."""
    return {
        "family": fm.family,
        "n": fm.n,
        "accuracy": fm.accuracy,
        "log_loss": fm.log_loss,
        "brier": fm.brier,
        "calibration_buckets": fm.calibration_buckets,
    }


def _scored_to_dict(sm: ScoredMatch) -> dict:
    """Serialize one ScoredMatch to an audit dict."""
    d = {
        "snapshot_path": sm.snapshot_path,
        "prediction_artifact": sm.prediction_artifact,
        "stage": sm.stage,
        "generated_at": sm.generated_at,
        "params_sha256": sm.params_sha256,
        "fixture_date": sm.fixture_date,
        "home_code": sm.home_code,
        "away_code": sm.away_code,
        "home_team": sm.home_team,
        "away_team": sm.away_team,
        "result_date": sm.result_date,
        "home_goals": sm.home_goals,
        "away_goals": sm.away_goals,
        "outcome": sm.outcome,
        "tournament": sm.tournament,
        "join_method": sm.join_method,
        "date_offset": sm.date_offset,
        "legacy_unverified": sm.legacy_unverified,
        # Final probabilities
        "probabilities_float": sm.probabilities_float,
        "predicted_outcome": sm.predicted_outcome,
        "outcome_probability": sm.outcome_probability,
        "brier": round(sm.brier_final, 6),
        "log_loss": round(sm.log_loss_final, 6),
        "correct": sm.correct_final,
    }
    if sm.calibrated_probabilities_float is not None:
        d["calibrated_probabilities_float"] = sm.calibrated_probabilities_float
        d["cal_predicted_outcome"] = sm.cal_predicted_outcome
        d["cal_outcome_probability"] = sm.cal_outcome_probability
        d["cal_brier"] = round(sm.cal_brier or 0.0, 6)
        d["cal_correct"] = sm.cal_correct
    if sm.blended_probabilities_float is not None:
        d["blended_probabilities_float"] = sm.blended_probabilities_float
        d["blend_predicted_outcome"] = sm.blend_predicted_outcome
        d["blend_outcome_probability"] = sm.blend_outcome_probability
        d["blend_brier"] = round(sm.blend_brier or 0.0, 6)
        d["blend_correct"] = sm.blend_correct
    if sm.raw_probabilities_float is not None:
        d["raw_probabilities_float"] = sm.raw_probabilities_float
        d["raw_predicted_outcome"] = sm.raw_predicted_outcome
        d["raw_outcome_probability"] = sm.raw_outcome_probability
        d["raw_brier"] = round(sm.raw_brier or 0.0, 6)
        d["raw_log_loss"] = round(sm.raw_log_loss or 0.0, 6)
        d["raw_correct"] = sm.raw_correct
    return d


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def render_report_markdown(result: dict) -> str:
    """Render the backtest result as a Markdown report string."""
    lines = [
        "# Production Snapshot Backtest",
        "",
        "## Pipeline",
        "",
    ]
    pipe = result["pipeline"]
    lines.extend([
        f"- Snapshot root: {pipe['snapshot_root']}",
        f"- Snapshot files found: {pipe['snapshot_files_found']}",
        f"- Load errors: {pipe['load_errors']}",
        f"- Invalid snapshots: {pipe['invalid_snapshots']}",
        f"- Deduplicated records: {pipe['deduplicated_records']}",
        f"- Excluded from backtest: {result.get('excluded_count', 0)}",
        f"- Legacy unverified records: {pipe.get('legacy_unverified_count', 0)}",
        f"- Total result rows: {pipe['total_result_rows']}",
        "",
        "## Join Diagnostics",
        "",
    ])
    excluded_reason_counts = result.get("excluded_reason_counts") or {}
    if excluded_reason_counts:
        lines.extend(["## Exclusions", ""])
        for reason, count in excluded_reason_counts.items():
            lines.append(f"- {reason}: {count}")
        lines.append("")
    jd = result["join_diagnostics"]
    lines.extend([
        f"- Exact matches: {jd.get('exact', 0)}",
        f"- Date-shifted matches: {jd.get('date_shifted', 0)}",
        f"- Ambiguous candidates: {jd.get('ambiguous', 0)}",
        f"- Unmatched: {jd.get('unmatched', 0)}",
        f"- Invalid (excluded): {jd.get('invalid', 0)}",
        "",
    ])

    # Sample size status
    lines.extend([
        "## Sample Size",
        "",
        f"- Matched fixtures (production view): {result['sample_size']}",
        f"- Calibration ready: {result['calibration_ready']} (minimum {result['calibration_minimum']})",
        f"- Date range: {result['date_range'][0] if result['date_range'] else 'N/A'} to {result['date_range'][1] if result['date_range'] else 'N/A'}",
        "",
    ])

    # Production metrics
    lines.extend([
        "## Production Metrics",
        "",
    ])
    for family_key in ["final", "calibrated", "blended", "raw"]:
        fm = result["production_metrics"].get(family_key)
        if fm is None or fm["n"] == 0:
            continue
        label = {
            "final": "Final Published Probabilities (probabilities_float)",
            "calibrated": "Calibrated Probabilities (calibrated_probabilities_float)",
            "blended": "Blended Probabilities (blended_probabilities_float)",
            "raw": "Raw Model Probabilities (raw_probabilities)",
        }.get(family_key, family_key)
        lines.extend([
            f"### {label}",
            "",
            f"- N: {fm['n']}",
            f"- Accuracy: {fm['accuracy']}",
            f"- Log loss: {fm['log_loss']}",
            f"- Brier: {fm['brier']}",
            "",
        ])
        if fm["calibration_buckets"]:
            lines.append("| Bucket | N | Avg Confidence | Hit Rate |")
            lines.append("|--------|---|----------------|----------|")
            for b in fm["calibration_buckets"]:
                lines.append(f"| {b['bucket']} | {b['n']} | {b['avg_confidence']} | {b['hit_rate']} |")
            lines.append("")

    # Per-stage summaries
    per_stage = result.get("per_stage_summaries", {})
    if per_stage:
        lines.extend([
            "## Per-Stage Summaries",
            "",
        ])
        for stage in STAGE_PRIORITY:
            if stage not in per_stage:
                continue
            sm = per_stage[stage]
            lines.extend([
                f"### {stage}",
                f"- N: {sm['n']}, Accuracy: {sm['accuracy']}, Log loss: {sm['log_loss']}, Brier: {sm['brier']}",
                "",
            ])

    # Unmatched snapshots
    unmatched = result.get("unmatched_snapshots", [])
    if unmatched:
        lines.extend([
            "## Unmatched Snapshots (first 50)",
            "",
        ])
        for u in unmatched[:20]:
            lines.append(f"- {u['fixture_date']} {u['home_code']} vs {u['away_code']} ({u['stage']})")

    # Audit sample
    audit_rows = result.get("audit_rows", [])
    if audit_rows:
        lines.extend([
            "",
            "## Audit Rows (first 20)",
            "",
        ])
        for sm in audit_rows[:20]:
            lines.append(
                f"- {sm['fixture_date']} {sm['home_code']} {sm['home_goals']}-{sm['away_goals']} {sm['away_code']} "
                f"| stage={sm['stage']} join={sm['join_method']} offset={sm['date_offset']} "
                f"| pred={sm['predicted_outcome']} "
                f"({sm['probabilities_float'].get('home_win',0):.2f}/{sm['probabilities_float'].get('draw',0):.2f}/{sm['probabilities_float'].get('away_win',0):.2f}) "
                f"| correct={sm['correct']}"
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Backtest immutable prediction snapshots against completed Elo results."
    )
    parser.add_argument(
        "--snapshot-root",
        default=str(DEFAULT_SNAPSHOT_ROOT),
        help="Root directory containing snapshot JSON files.",
    )
    parser.add_argument(
        "--result-source",
        choices=("latest",),
        default="latest",
        help="Source for result rows (only 'latest' supported).",
    )
    parser.add_argument(
        "--cache-hours",
        type=float,
        default=12.0,
        help="Maximum age in hours for cached Elo results.",
    )
    parser.add_argument(
        "--min-sample",
        type=int,
        default=CALIBRATION_MIN_SAMPLE,
        help="Minimum matched fixtures before claiming calibration readiness.",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT_JSON),
        help="Output path for JSON results.",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT_MD),
        help="Output path for Markdown report.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    """Entry point: load snapshots, join results, score, and report."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)
    snapshot_root = Path(args.snapshot_root)
    min_sample = args.min_sample

    # Load result rows
    result_rows = load_latest(args.cache_hours)

    # Run pipeline
    result = run_pipeline(snapshot_root, result_rows)

    # Override calibration minimum
    result["calibration_minimum"] = min_sample
    result["calibration_ready"] = result["sample_size"] >= min_sample

    # Write outputs
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(render_report_markdown(result), encoding="utf-8")

    # Console summary
    console = {
        "json": str(out_path.resolve()),
        "report": str(report_path.resolve()),
        "snapshot_files": result["pipeline"]["snapshot_files_found"],
        "matched_fixtures": result["sample_size"],
        "calibration_ready": result["calibration_ready"],
        "join_diagnostics": result["join_diagnostics"],
    }
    for family_key in ["final", "calibrated", "blended", "raw"]:
        fm = result["production_metrics"].get(family_key)
        if fm and fm["n"] > 0:
            console[f"{family_key}_accuracy"] = fm["accuracy"]
            console[f"{family_key}_log_loss"] = fm["log_loss"]
            console[f"{family_key}_brier"] = fm["brier"]

    indent = 2 if args.pretty else None
    print(json.dumps(console, ensure_ascii=False, indent=indent))
    return result


if __name__ == "__main__":
    main()
