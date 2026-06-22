#!/usr/bin/env python3
"""Evaluate temperature calibration exclusively from immutable production snapshots.

This module NEVER calls worldcup_predictor.predict or regenerates rows.
It consumes the backtest JSON produced by backtest_production_snapshots.py,
selects temperature on a chronological train split, and gates promotion
against the persisted calibrated probabilities as the current baseline.

Promotion is gated on sample size, validation size, homogeneous params_sha256,
and configurable metric-margin improvements.  Accuracy is diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ("home_win", "draw", "away_win")
DEFAULT_BACKTEST_JSON = Path(__file__).resolve().parent / "backtest_production_snapshots.json"
DEFAULT_OUTPUT_JSON = Path(__file__).resolve().parent / "tune_production_calibration.json"
DEFAULT_OUTPUT_MD = Path(__file__).resolve().parent / "tune_production_calibration.md"
DEFAULT_TEMPERATURE_GRID = "0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.8,2.0"
DEFAULT_MIN_TOTAL_ROWS = 300
DEFAULT_MIN_VALIDATION_ROWS = 60
DEFAULT_MARGIN = 0.005


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CalibrationRow:
    """One matched snapshot row ready for calibration evaluation."""

    fixture_date: str
    generated_at: str
    outcome: str
    params_sha256: str | None
    raw_probabilities_float: dict[str, float]  # persisted raw model output
    calibrated_probabilities_float: dict[str, float]  # current baseline

    @property
    def is_valid(self) -> bool:
        return (
            self.raw_probabilities_float is not None
            and self.calibrated_probabilities_float is not None
            and len(self.raw_probabilities_float) == 3
            and len(self.calibrated_probabilities_float) == 3
        )


@dataclass
class FamilyMetrics:
    """Metrics for one probability family."""

    n: int = 0
    accuracy: float = 0.0
    log_loss: float = 0.0
    brier: float = 0.0


@dataclass
class GateResult:
    """Result of the promotion gate check."""

    eligible: bool = False
    reasons: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Row extraction from backtest JSON
# ---------------------------------------------------------------------------

def load_backtest(path: Path) -> dict:
    """Load the backtest JSON produced by backtest_production_snapshots.py."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def extract_calibration_rows(backtest: dict) -> list[CalibrationRow]:
    """Extract calibration-ready rows from backtest audit_rows.

    Only rows with BOTH raw_probabilities_float and calibrated_probabilities_float
    are included.  Rows missing either family are silently skipped.
    """
    audit_rows = backtest.get("audit_rows", [])
    rows: list[CalibrationRow] = []
    for ar in audit_rows:
        raw = ar.get("raw_probabilities_float")
        cal = ar.get("calibrated_probabilities_float")
        if not isinstance(raw, dict) or not isinstance(cal, dict):
            continue
        if set(raw.keys()) != set(LABELS) or set(cal.keys()) != set(LABELS):
            continue
        row = CalibrationRow(
            fixture_date=ar.get("fixture_date", ""),
            generated_at=ar.get("generated_at", ""),
            outcome=ar.get("outcome", ""),
            params_sha256=ar.get("params_sha256"),
            raw_probabilities_float={
                k: float(raw.get(k, 0.0)) for k in LABELS
            },
            calibrated_probabilities_float={
                k: float(cal.get(k, 0.0)) for k in LABELS
            },
        )
        if row.is_valid and row.outcome in LABELS:
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Chronological sorting and split
# ---------------------------------------------------------------------------

def sort_chronologically(rows: list[CalibrationRow]) -> list[CalibrationRow]:
    """Sort rows strictly by fixture_date, then generated_at."""
    return sorted(rows, key=lambda r: (r.fixture_date, r.generated_at))


def chronological_split(
    rows: list[CalibrationRow],
    train_frac: float = 0.70,
) -> tuple[list[CalibrationRow], list[CalibrationRow]]:
    """Split sorted rows into train and untouched validation.

    The split index is determined by train_frac.  Validation rows are NEVER
    used for temperature selection.
    """
    if not rows:
        return [], []
    split_idx = max(1, int(len(rows) * train_frac))
    return rows[:split_idx], rows[split_idx:]


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------

def temperature_scale(probabilities: dict[str, float], temperature: float) -> dict[str, float]:
    """Apply temperature scaling to a probability distribution.

    temperature=1.0 is identity.  temperature<1 sharpens, temperature>1 flattens.
    """
    temperature = max(0.25, float(temperature))
    powered = {
        label: max(1e-12, probabilities.get(label, 0.0)) ** (1.0 / temperature)
        for label in LABELS
    }
    total = sum(powered.values())
    if total <= 0:
        return {label: 1.0 / 3.0 for label in LABELS}
    return {label: value / total for label, value in powered.items()}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_rows(
    rows: list[CalibrationRow],
    probs_key: str,
    temperature: float | None = None,
) -> FamilyMetrics:
    """Evaluate a set of rows using a specific probability source.

    probs_key:
      - "raw": use raw_probabilities_float (optionally temperature-scaled)
      - "calibrated": use calibrated_probabilities_float (baseline, no scaling)
    """
    if not rows:
        return FamilyMetrics()

    n = len(rows)
    total_log_loss = 0.0
    total_brier = 0.0
    correct = 0

    for row in rows:
        if probs_key == "calibrated":
            probs = dict(row.calibrated_probabilities_float)
        elif probs_key == "raw":
            if temperature is not None and temperature != 1.0:
                probs = temperature_scale(row.raw_probabilities_float, temperature)
            else:
                probs = dict(row.raw_probabilities_float)
        else:
            raise ValueError(f"Unknown probs_key: {probs_key}")

        actual = row.outcome
        predicted = max(probs, key=probs.get)
        if predicted == actual:
            correct += 1

        outcome_prob = max(1e-12, probs.get(actual, 0.0))
        total_log_loss += -math.log(outcome_prob)

        # Three-class Brier
        brier = sum(
            (probs.get(label, 0.0) - (1.0 if label == actual else 0.0)) ** 2
            for label in LABELS
        )
        total_brier += brier

    return FamilyMetrics(
        n=n,
        accuracy=round(correct / n, 6),
        log_loss=round(total_log_loss / n, 6),
        brier=round(total_brier / n, 6),
    )


# ---------------------------------------------------------------------------
# Temperature selection (train only)
# ---------------------------------------------------------------------------

@dataclass
class LeaderboardEntry:
    temperature: float
    metrics: FamilyMetrics
    objective: float


def select_temperature(
    train_rows: list[CalibrationRow],
    temperature_grid: list[float],
) -> tuple[float, list[LeaderboardEntry]]:
    """Grid-search temperature on train rows only.

    Objective = 0.60 * log_loss + 0.35 * brier - 0.05 * accuracy
    (lower is better).

    Returns (best_temperature, leaderboard_sorted_by_objective).
    """
    if not train_rows or not temperature_grid:
        return 1.0, []

    leaderboard: list[LeaderboardEntry] = []
    for temp in temperature_grid:
        metrics = evaluate_rows(train_rows, "raw", temperature=temp)
        obj = 0.60 * metrics.log_loss + 0.35 * metrics.brier - 0.05 * metrics.accuracy
        leaderboard.append(LeaderboardEntry(
            temperature=temp,
            metrics=metrics,
            objective=round(obj, 6),
        ))

    leaderboard.sort(key=lambda e: e.objective)
    best = leaderboard[0].temperature
    return best, leaderboard


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

def check_params_hash_gate(rows: list[CalibrationRow]) -> GateResult:
    """All rows must share the same non-empty params_sha256."""
    hashes = [(row.params_sha256 or "").strip() for row in rows]
    if not hashes or any(not value for value in hashes) or len(set(hashes)) != 1:
        return GateResult(False, ["mixed_or_missing_params_hash"])
    return GateResult(True)


def check_gates(
    all_rows: list[CalibrationRow],
    train_rows: list[CalibrationRow],
    validation_rows: list[CalibrationRow],
    candidate_metrics: FamilyMetrics,
    baseline_metrics: FamilyMetrics,
    min_total: int = DEFAULT_MIN_TOTAL_ROWS,
    min_validation: int = DEFAULT_MIN_VALIDATION_ROWS,
    log_loss_margin: float = DEFAULT_MARGIN,
    brier_margin: float = DEFAULT_MARGIN,
) -> GateResult:
    """Run all promotion gates.

    Gates (in order):
    1. Total matched rows >= min_total
    2. Validation rows >= min_validation
    3. Homogeneous non-empty params_sha256 across ALL rows
    4. Validation log_loss improvement >= log_loss_margin
    5. Validation Brier improvement >= brier_margin

    Accuracy is diagnostic, NOT a gate.
    """
    reasons: list[str] = []

    # Gate 1: total sample
    if len(all_rows) < min_total:
        reasons.append("sample_below_minimum")

    # Gate 2: validation size
    if len(validation_rows) < min_validation:
        reasons.append("validation_below_minimum")

    # Gate 3: params hash homogeneity
    hash_gate = check_params_hash_gate(all_rows)
    if not hash_gate.eligible:
        reasons.extend(hash_gate.reasons)

    # Gate 4: log_loss improvement
    log_loss_delta = baseline_metrics.log_loss - candidate_metrics.log_loss
    if log_loss_delta < log_loss_margin:
        reasons.append("log_loss_margin_not_met")

    # Gate 5: Brier improvement
    brier_delta = baseline_metrics.brier - candidate_metrics.brier
    if brier_delta < brier_margin:
        reasons.append("brier_margin_not_met")

    eligible = len(reasons) == 0
    return GateResult(eligible=eligible, reasons=reasons)


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------

def render_report_markdown(output: dict) -> str:
    """Render the calibration report as Markdown."""
    lines = [
        "# Production Calibration Evaluation",
        "",
        "## Cohort",
        "",
    ]
    cohort = output.get("cohort", {})
    lines.extend([
        f"- Total calibration rows: {cohort.get('total_rows', 0)}",
        f"- Train rows: {cohort.get('train_rows', 0)}",
        f"- Validation rows: {cohort.get('validation_rows', 0)}",
        f"- Train fraction: {cohort.get('train_fraction', 0.70)}",
        f"- Date range: {cohort.get('date_range', ['N/A', 'N/A'])[0]} to {cohort.get('date_range', ['N/A', 'N/A'])[1]}",
        f"- Params SHA256: {cohort.get('params_sha256', 'N/A')}",
        f"- Unique params hashes: {cohort.get('unique_params_hashes', 0)}",
        "",
    ])

    # Selected temperature
    lines.extend([
        "## Selected Temperature",
        "",
        f"- Best temperature: {output.get('selected_temperature', 'N/A')}",
        "",
    ])

    # Train leaderboard
    leaderboard = output.get("train_leaderboard", [])
    if leaderboard:
        lines.extend([
            "## Train Leaderboard",
            "",
            "| Temperature | N | Accuracy | Log Loss | Brier | Objective |",
            "|-------------|---|----------|----------|-------|-----------|",
        ])
        for entry in leaderboard:
            m = entry.get("metrics", {})
            lines.append(
                f"| {entry['temperature']} | {m.get('n', 0)} | "
                f"{m.get('accuracy', 0)} | {m.get('log_loss', 0)} | "
                f"{m.get('brier', 0)} | {entry.get('objective', 0)} |"
            )
        lines.append("")

    # Validation
    validation = output.get("validation", {})
    lines.extend([
        "## Validation (Untouched)",
        "",
    ])
    for key, label in [
        ("baseline", "Current Persisted Calibrated (baseline)"),
        ("candidate", "Temperature-Scaled Candidate"),
        ("raw", "Raw Model Output (T=1.0, diagnostic)"),
    ]:
        m = validation.get(key, {})
        if m:
            lines.extend([
                f"### {label}",
                f"- N: {m.get('n', 0)}",
                f"- Accuracy: {m.get('accuracy', 0)}",
                f"- Log Loss: {m.get('log_loss', 0)}",
                f"- Brier: {m.get('brier', 0)}",
                "",
            ])

    # Deltas
    deltas = output.get("metric_deltas", {})
    if deltas:
        lines.extend([
            "## Metric Deltas (Candidate - Baseline)",
            "",
            f"- Log Loss delta: {deltas.get('log_loss_delta', 0)} (negative = improvement)",
            f"- Brier delta: {deltas.get('brier_delta', 0)} (negative = improvement)",
            f"- Accuracy delta: {deltas.get('accuracy_delta', 0)} (diagnostic only)",
            "",
        ])

    # Gate
    gate = output.get("gate", {})
    lines.extend([
        "## Promotion Gate",
        "",
        f"- Eligible: {gate.get('eligible', False)}",
        f"- Reasons: {', '.join(gate.get('reasons', [])) or 'none'}",
        "",
    ])

    # Policy
    policy = output.get("policy", {})
    lines.extend([
        "## Gate Policy",
        "",
        f"- Min total rows: {policy.get('min_total_rows', 'N/A')}",
        f"- Min validation rows: {policy.get('min_validation_rows', 'N/A')}",
        f"- Log loss margin: {policy.get('log_loss_margin', 'N/A')}",
        f"- Brier margin: {policy.get('brier_margin', 'N/A')}",
        f"- Auto promote: {policy.get('auto_promote', False)}",
        f"- Accuracy is gate: {policy.get('accuracy_is_gate', False)}",
        "",
    ])

    return "\n".join(lines) + "\n"


def build_output(
    all_rows: list[CalibrationRow],
    train_rows: list[CalibrationRow],
    validation_rows: list[CalibrationRow],
    best_temperature: float,
    train_leaderboard: list[LeaderboardEntry],
    candidate_validation: FamilyMetrics,
    baseline_validation: FamilyMetrics,
    raw_validation: FamilyMetrics,
    gate_result: GateResult,
    args: argparse.Namespace,
) -> dict:
    """Assemble the final output dict."""

    # Date range
    if all_rows:
        dates = sorted(set(r.fixture_date for r in all_rows))
        date_range = [dates[0], dates[-1]]
    else:
        date_range = []

    # Params hash summary
    hashes = set()
    for r in all_rows:
        h = (r.params_sha256 or "").strip()
        if h:
            hashes.add(h)
    params_sha256 = sorted(hashes)[0] if len(hashes) == 1 else None

    # Metric deltas (baseline - candidate, so positive = improvement)
    log_loss_delta = round(baseline_validation.log_loss - candidate_validation.log_loss, 6)
    brier_delta = round(baseline_validation.brier - candidate_validation.brier, 6)
    accuracy_delta = round(candidate_validation.accuracy - baseline_validation.accuracy, 6)

    return {
        "method": "temperature_scaling_on_persisted_raw_probabilities",
        "cohort": {
            "total_rows": len(all_rows),
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "train_fraction": args.train_fraction,
            "date_range": date_range,
            "params_sha256": params_sha256,
            "unique_params_hashes": len(hashes),
        },
        "selected_temperature": best_temperature,
        "train_leaderboard": [
            {
                "temperature": e.temperature,
                "metrics": {
                    "n": e.metrics.n,
                    "accuracy": e.metrics.accuracy,
                    "log_loss": e.metrics.log_loss,
                    "brier": e.metrics.brier,
                },
                "objective": e.objective,
            }
            for e in train_leaderboard
        ],
        "validation": {
            "baseline": {
                "n": baseline_validation.n,
                "accuracy": baseline_validation.accuracy,
                "log_loss": baseline_validation.log_loss,
                "brier": baseline_validation.brier,
            },
            "candidate": {
                "n": candidate_validation.n,
                "accuracy": candidate_validation.accuracy,
                "log_loss": candidate_validation.log_loss,
                "brier": candidate_validation.brier,
            },
            "raw": {
                "n": raw_validation.n,
                "accuracy": raw_validation.accuracy,
                "log_loss": raw_validation.log_loss,
                "brier": raw_validation.brier,
            },
        },
        "metric_deltas": {
            "log_loss_delta": log_loss_delta,
            "brier_delta": brier_delta,
            "accuracy_delta": accuracy_delta,
        },
        "gate": {
            "eligible": gate_result.eligible,
            "reasons": gate_result.reasons,
        },
        "policy": {
            "min_total_rows": args.min_total_rows,
            "min_validation_rows": args.min_validation_rows,
            "log_loss_margin": args.log_loss_margin,
            "brier_margin": args.brier_margin,
            "auto_promote": False,
            "accuracy_is_gate": False,
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate temperature calibration on persisted snapshot backtest data."
    )
    parser.add_argument(
        "--backtest-json",
        default=str(DEFAULT_BACKTEST_JSON),
        help="Path to backtest_production_snapshots.json output.",
    )
    parser.add_argument(
        "--temperature-grid",
        default=DEFAULT_TEMPERATURE_GRID,
        help="Comma-separated temperature values to grid-search.",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.70,
        help="Fraction of rows for train (default 0.70).",
    )
    parser.add_argument(
        "--min-total-rows",
        type=int,
        default=DEFAULT_MIN_TOTAL_ROWS,
        help="Minimum total matched rows for promotion eligibility.",
    )
    parser.add_argument(
        "--min-validation-rows",
        type=int,
        default=DEFAULT_MIN_VALIDATION_ROWS,
        help="Minimum validation rows for promotion eligibility.",
    )
    parser.add_argument(
        "--log-loss-margin",
        type=float,
        default=DEFAULT_MARGIN,
        help="Minimum log-loss improvement vs baseline.",
    )
    parser.add_argument(
        "--brier-margin",
        type=float,
        default=DEFAULT_MARGIN,
        help="Minimum Brier improvement vs baseline.",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT_JSON),
        help="Output path for JSON results.",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_OUTPUT_MD),
        help="Output path for Markdown report.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args(argv)

    # Load backtest data
    backtest_path = Path(args.backtest_json)
    if not backtest_path.exists():
        raise SystemExit(f"Backtest JSON not found: {backtest_path}")

    backtest = load_backtest(backtest_path)

    # Extract calibration rows (must have both raw and calibrated)
    all_rows = extract_calibration_rows(backtest)
    all_rows = sort_chronologically(all_rows)

    # Chronological split
    train_rows, validation_rows = chronological_split(all_rows, args.train_fraction)

    # Parse temperature grid
    temperatures = [
        float(v.strip()) for v in args.temperature_grid.split(",") if v.strip()
    ]

    # Select temperature on train only
    best_temperature, train_leaderboard = select_temperature(train_rows, temperatures)

    # Evaluate on untouched validation
    candidate_validation = evaluate_rows(
        validation_rows, "raw", temperature=best_temperature
    )
    baseline_validation = evaluate_rows(validation_rows, "calibrated")
    raw_validation = evaluate_rows(validation_rows, "raw", temperature=1.0)

    # Run gates
    gate_result = check_gates(
        all_rows,
        train_rows,
        validation_rows,
        candidate_validation,
        baseline_validation,
        min_total=args.min_total_rows,
        min_validation=args.min_validation_rows,
        log_loss_margin=args.log_loss_margin,
        brier_margin=args.brier_margin,
    )

    # Build output
    output = build_output(
        all_rows,
        train_rows,
        validation_rows,
        best_temperature,
        train_leaderboard,
        candidate_validation,
        baseline_validation,
        raw_validation,
        gate_result,
        args,
    )

    # Write outputs
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_path.write_text(render_report_markdown(output), encoding="utf-8")

    # Console summary
    indent = 2 if args.pretty else None
    print(json.dumps(output, ensure_ascii=False, indent=indent))
    return output


if __name__ == "__main__":
    main()
