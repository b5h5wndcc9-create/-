#!/usr/bin/env python3
"""Evaluate probability-temperature calibration on a chronological holdout.

This analyzer never promotes parameters automatically.  It reports whether the
sample and untouched validation metrics are strong enough for a later change.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import backtest_predictor as backtest
import worldcup_predictor as predictor


LABELS = ("home_win", "draw", "away_win")


def temperature_scale(probabilities: dict[str, float], temperature: float) -> dict[str, float]:
    temperature = max(0.25, float(temperature))
    powered = {label: max(1e-12, probabilities[label]) ** (1.0 / temperature) for label in LABELS}
    total = sum(powered.values())
    return {label: value / total for label, value in powered.items()}


def metrics(rows: list[dict], temperature: float | None = None, use_current: bool = False) -> dict:
    scored = []
    for row in rows:
        if use_current:
            probabilities = row["current"]
        else:
            probabilities = temperature_scale(row["raw"], temperature or 1.0)
        actual = row["actual"]
        predicted = max(probabilities, key=probabilities.get)
        scored.append((probabilities, actual, predicted))
    n = len(scored)
    return {
        "matches": n,
        "accuracy": round(sum(predicted == actual for _, actual, predicted in scored) / n, 6),
        "log_loss": round(-sum(math.log(max(1e-12, probabilities[actual])) for probabilities, actual, _ in scored) / n, 6),
        "brier": round(
            sum(sum((probabilities[label] - (1.0 if label == actual else 0.0)) ** 2 for label in LABELS) for probabilities, actual, _ in scored) / n,
            6,
        ),
    }


def objective(value: dict) -> float:
    return 0.60 * value["log_loss"] + 0.35 * value["brier"] - 0.05 * value["accuracy"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate chronological probability-temperature calibration.")
    parser.add_argument("--source", choices=("latest", "team-pages"), default="latest")
    parser.add_argument("--team-pages", nargs="*", default=[])
    parser.add_argument("--cache-hours", type=float, default=12.0)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--params-file")
    parser.add_argument("--temperature-grid", default="0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.8,2.0")
    parser.add_argument("--min-rows", type=int, default=300)
    parser.add_argument("--min-validation-rows", type=int, default=60)
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "calibration_analysis.latest.json"))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    loaded = backtest.dedupe_rows(backtest.load_rows(args))
    rows = sorted(loaded, key=lambda row: backtest.parse_row_date(row.date))
    if args.limit:
        rows = rows[-args.limit :]
    if len(rows) < 20:
        raise SystemExit("At least 20 rows are required")
    params = predictor.load_model_params(args.params_file)
    rest_lookup = backtest.build_rest_lookup(loaded)
    samples = []
    for row in rows:
        scored = backtest.score_row(row, params, 10, rest_lookup, use_fatigue=True)
        samples.append(
            {
                "date": row.date,
                "actual": row.outcome,
                "raw": {label: backtest.pct_to_prob(scored["raw_probabilities"][label]) for label in LABELS},
                "current": dict(scored["outcome_probs"]),
            }
        )
    split = max(1, int(len(samples) * 0.70))
    train, validation = samples[:split], samples[split:]
    temperatures = [float(value.strip()) for value in args.temperature_grid.split(",") if value.strip()]
    leaderboard = []
    for temperature in temperatures:
        value = metrics(train, temperature=temperature)
        leaderboard.append({"temperature": temperature, "metrics": value, "objective": round(objective(value), 6)})
    leaderboard.sort(key=lambda item: item["objective"])
    best_temperature = leaderboard[0]["temperature"]
    candidate_validation = metrics(validation, temperature=best_temperature)
    current_validation = metrics(validation, use_current=True)
    raw_validation = metrics(validation, temperature=1.0)
    sample_ok = len(samples) >= args.min_rows and len(validation) >= args.min_validation_rows
    improves_both = candidate_validation["log_loss"] < current_validation["log_loss"] and candidate_validation["brier"] < current_validation["brier"]
    output = {
        "method": "temperature_scaling_on_raw_outcome_probabilities",
        "rows": {"total": len(samples), "train": len(train), "validation": len(validation), "date_range": [samples[0]["date"], samples[-1]["date"]]},
        "best_temperature": best_temperature,
        "train_leaderboard": leaderboard,
        "validation": {"candidate": candidate_validation, "current": current_validation, "raw": raw_validation},
        "promotion_eligible": bool(sample_ok and improves_both),
        "promotion_reasons": [
            *([] if sample_ok else ["sample_below_minimum"]),
            *([] if improves_both else ["validation_log_loss_or_brier_not_improved"]),
        ],
        "policy": {"min_rows": args.min_rows, "min_validation_rows": args.min_validation_rows, "auto_promote": False},
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
