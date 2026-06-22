#!/usr/bin/env python3
"""Chronological ablation for FotMob tournament xG shadow features.

The script reconstructs each team's tournament xG state using only matches
completed before the target fixture. It never edits production parameters.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from datetime import date, datetime, timezone
from itertools import groupby
from pathlib import Path

import backtest_predictor
import worldcup_predictor as predictor


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_HISTORY = SCRIPT_DIR / "fotmob_worldcup_match_xg.latest.json"
DEFAULT_OUT = SCRIPT_DIR / "fotmob_xg_shadow_backtest.latest.json"
DEFAULT_REPORT = SCRIPT_DIR / "fotmob_xg_shadow_backtest.latest.md"


def date_distance(left: str, right: str) -> int:
    return abs((date.fromisoformat(left) - date.fromisoformat(right)).days)


def kickoff_order_key(match: dict) -> datetime | None:
    """Return a comparable UTC kickoff, or None when chronology is unknowable."""
    value = match.get("kickoff_utc")
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def orient_result(match: dict, result_rows: list[backtest_predictor.ResultRow]) -> dict | None:
    home_code = str(match.get("home_code") or "").upper()
    away_code = str(match.get("away_code") or "").upper()
    home_goals = int(match.get("home_goals", -1))
    away_goals = int(match.get("away_goals", -1))
    candidates = []
    for row in result_rows:
        if date_distance(str(match.get("date")), row.date) > 1:
            continue
        direct = (
            row.home_code == home_code
            and row.away_code == away_code
            and row.home_goals == home_goals
            and row.away_goals == away_goals
        )
        reverse = (
            row.home_code == away_code
            and row.away_code == home_code
            and row.home_goals == away_goals
            and row.away_goals == home_goals
        )
        if direct or reverse:
            candidates.append((date_distance(str(match.get("date")), row.date), not direct, row))
    if not candidates:
        return None
    distance, reversed_orientation, row = min(candidates, key=lambda item: (item[0], item[1]))
    return {
        "date": str(match.get("date")),
        "home_code": home_code,
        "away_code": away_code,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "tournament": row.tournament,
        "neutral": row.neutral,
        "home_elo_before": row.away_elo_before if reversed_orientation else row.home_elo_before,
        "away_elo_before": row.home_elo_before if reversed_orientation else row.away_elo_before,
        "outcome": "home_win" if home_goals > away_goals else "away_win" if home_goals < away_goals else "draw",
        "join_orientation": "reverse" if reversed_orientation else "direct",
        "date_adjustment_days": distance,
    }


def historical_shadow_rows(history_rows: list[dict], result_rows: list[backtest_predictor.ResultRow]) -> tuple[list[dict], list[dict]]:
    running: dict[str, dict[str, float]] = {}
    prepared = []
    unmatched = []
    chronological = []
    for match in history_rows:
        kickoff = kickoff_order_key(match)
        if kickoff is None:
            unmatched.append({"match_id": match.get("match_id"), "reason": "kickoff_missing_or_invalid"})
            continue
        chronological.append((kickoff, match))

    chronological.sort(key=lambda item: (item[0], item[1].get("match_id") or 0))
    for _, simultaneous_matches in groupby(chronological, key=lambda item: item[0]):
        bucket = [match for _, match in simultaneous_matches]

        # Score every fixture in the kickoff bucket against the same pre-kickoff
        # state. Updating per row would leak one simultaneous result into another.
        for match in bucket:
            home_code = str(match.get("home_code") or "").upper()
            away_code = str(match.get("away_code") or "").upper()
            home_state = running.get(home_code, {"for": 0.0, "against": 0.0, "matches": 0.0})
            away_state = running.get(away_code, {"for": 0.0, "against": 0.0, "matches": 0.0})
            result = orient_result(match, result_rows)
            if result and home_state["matches"] > 0 and away_state["matches"] > 0:
                home_for = home_state["for"] / home_state["matches"]
                home_against = home_state["against"] / home_state["matches"]
                away_for = away_state["for"] / away_state["matches"]
                away_against = away_state["against"] / away_state["matches"]
                prepared.append(
                    {
                        "result": result,
                        "match_id": match.get("match_id"),
                        "home_recent": (home_for + away_against) / 2.0,
                        "away_recent": (away_for + home_against) / 2.0,
                        "home_prior_matches": int(home_state["matches"]),
                        "away_prior_matches": int(away_state["matches"]),
                    }
                )
            elif not result:
                unmatched.append({"match_id": match.get("match_id"), "reason": "world_elo_result_not_found"})

        for match in bucket:
            home_code = str(match.get("home_code") or "").upper()
            away_code = str(match.get("away_code") or "").upper()
            home_state = running.get(home_code, {"for": 0.0, "against": 0.0, "matches": 0.0})
            away_state = running.get(away_code, {"for": 0.0, "against": 0.0, "matches": 0.0})
            home_xg = float(match["home_xg"])
            away_xg = float(match["away_xg"])
            running[home_code] = {
                "for": home_state["for"] + home_xg,
                "against": home_state["against"] + away_xg,
                "matches": home_state["matches"] + 1,
            }
            running[away_code] = {
                "for": away_state["for"] + away_xg,
                "against": away_state["against"] + home_xg,
                "matches": away_state["matches"] + 1,
            }
    return prepared, unmatched


def predict_record(record: dict, model_params: predictor.ModelParams, weight: float) -> dict:
    row = record["result"]
    home = predictor.TeamInput(row["home_code"], row["home_elo_before"], code=row["home_code"])
    away = predictor.TeamInput(row["away_code"], row["away_elo_before"], code=row["away_code"])
    context = predictor.build_match_context(
        home,
        away,
        {
            "match": {
                "fixture_tournament": row["tournament"],
                "enable_tournament_adjustment": True,
                "enable_group_context_adjustment": False,
            },
            "home": {},
            "away": {},
        },
        {},
        model_params=model_params,
    )
    context = replace(
        context,
        home_recent_xg=record["home_recent"],
        away_recent_xg=record["away_recent"],
        home_recent_xg_weight=weight,
        away_recent_xg_weight=weight,
    )
    result = predictor.predict(home, away, neutral=row["neutral"], context=context, model_params=model_params)
    probs = result.get("probabilities_float") or {}
    predicted = max(probs, key=probs.get)
    return {
        "date": row["date"],
        "match_id": record["match_id"],
        "match": f"{row['home_code']} {row['home_goals']}-{row['away_goals']} {row['away_code']}",
        "actual": row["outcome"],
        "predicted": predicted,
        "probabilities": probs,
        "actual_probability": probs[row["outcome"]],
        "home_expected_goals": result["expected_goals"]["home"],
        "away_expected_goals": result["expected_goals"]["away"],
    }


def metrics(scored: list[dict]) -> dict:
    if not scored:
        return {"matches": 0}
    n = len(scored)
    brier = 0.0
    for row in scored:
        for label in ("home_win", "draw", "away_win"):
            brier += (row["probabilities"][label] - (1.0 if row["actual"] == label else 0.0)) ** 2
    return {
        "matches": n,
        "accuracy": round(sum(row["actual"] == row["predicted"] for row in scored) / n, 6),
        "log_loss": round(-sum(math.log(max(1e-12, row["actual_probability"])) for row in scored) / n, 6),
        "brier": round(brier / n, 6),
    }


def objective(value: dict) -> float:
    return 0.60 * value.get("log_loss", 99.0) + 0.35 * value.get("brier", 99.0) - 0.05 * value.get("accuracy", 0.0)


def run_backtest(history: dict, result_rows: list[backtest_predictor.ResultRow], model_params: predictor.ModelParams, weights: list[float], minimum_samples: int) -> dict:
    records, unmatched = historical_shadow_rows(history.get("matches") or [], result_rows)
    split_index = max(1, int(len(records) * 0.70)) if records else 0
    train = records[:split_index]
    validation = records[split_index:]
    evaluations = {}
    for weight in weights:
        key = f"{weight:.4f}"
        train_scored = [predict_record(record, model_params, weight) for record in train]
        validation_scored = [predict_record(record, model_params, weight) for record in validation]
        evaluations[key] = {
            "weight": weight,
            "train": metrics(train_scored),
            "validation": metrics(validation_scored),
        }
    best_key = min(evaluations, key=lambda key: objective(evaluations[key]["train"])) if evaluations else None
    baseline_key = next((key for key, value in evaluations.items() if abs(value["weight"]) <= 1e-12), None)
    best = evaluations.get(best_key) if best_key else None
    baseline = evaluations.get(baseline_key) if baseline_key else None
    enough_samples = len(records) >= minimum_samples and len(validation) >= max(20, minimum_samples // 5)
    improves_validation = bool(
        best
        and baseline
        and best["validation"].get("matches")
        and best["validation"].get("log_loss", 99) < baseline["validation"].get("log_loss", 99)
        and best["validation"].get("brier", 99) < baseline["validation"].get("brier", 99)
    )
    promotion_eligible = bool(enough_samples and baseline and best and best["weight"] > 0 and improves_validation)
    reasons = []
    if not enough_samples:
        reasons.append(f"eligible sample {len(records)} is below minimum {minimum_samples}")
    if baseline is None:
        reasons.append("zero-weight production baseline is missing")
    if best and best["weight"] <= 0:
        reasons.append("training did not select a positive shadow weight")
    if best and baseline and best["validation"].get("matches") and not improves_validation:
        reasons.append("diagnostic candidate did not improve both validation Log Loss and Brier")
    return {
        "status": "promotion_candidate" if promotion_eligible else "shadow_only",
        "source": history.get("source"),
        "chronological_no_leakage": True,
        "completed_source_matches": len(history.get("matches") or []),
        "eligible_matches": len(records),
        "train_matches": len(train),
        "validation_matches": len(validation),
        "minimum_samples": minimum_samples,
        "evaluations": evaluations,
        "diagnostic_best_weight": best["weight"] if best else None,
        "recommended_production_weight": best["weight"] if promotion_eligible else 0.0,
        "promotion_eligible": promotion_eligible,
        "promotion_reasons": reasons,
        "unmatched": unmatched,
    }


def write_report(path: Path, result: dict) -> None:
    lines = [
        "# FotMob Tournament xG Shadow Backtest",
        "",
        f"- Status: {result['status']}",
        f"- Chronological/no leakage: {result['chronological_no_leakage']}",
        f"- Completed source matches: {result['completed_source_matches']}",
        f"- Eligible matches with prior xG: {result['eligible_matches']}",
        f"- Train/validation: {result['train_matches']}/{result['validation_matches']}",
        f"- Promotion eligible: {result['promotion_eligible']}",
        f"- Recommended production weight: {result['recommended_production_weight']}",
        "",
        "## Weight comparison",
        "",
        "| Weight | Train Log Loss | Train Brier | Validation Log Loss | Validation Brier |",
        "|---:|---:|---:|---:|---:|",
    ]
    for evaluation in result.get("evaluations", {}).values():
        train = evaluation["train"]
        validation = evaluation["validation"]
        lines.append(
            f"| {evaluation['weight']:.3f} | {train.get('log_loss')} | {train.get('brier')} | "
            f"{validation.get('log_loss')} | {validation.get('brier')} |"
        )
    if result.get("promotion_reasons"):
        lines.extend(["", "## Promotion gate", ""])
        lines.extend(f"- {reason}" for reason in result["promotion_reasons"])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest zero-weight FotMob tournament xG shadow features.")
    parser.add_argument("--history-file", default=str(DEFAULT_HISTORY))
    parser.add_argument("--params-file")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    parser.add_argument("--minimum-samples", type=int, default=60)
    parser.add_argument("--cache-hours", type=float, default=12.0)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    history = json.loads(Path(args.history_file).read_text(encoding="utf-8-sig"))
    result_rows = backtest_predictor.dedupe_rows(backtest_predictor.load_latest(args.cache_hours))
    result = run_backtest(history, result_rows, predictor.load_model_params(args.params_file), args.weights, args.minimum_samples)
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report_path, result)
    output = {
        "json": str(out_path.resolve()),
        "report": str(report_path.resolve()),
        "status": result["status"],
        "eligible_matches": result["eligible_matches"],
        "promotion_eligible": result["promotion_eligible"],
        "recommended_production_weight": result["recommended_production_weight"],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
