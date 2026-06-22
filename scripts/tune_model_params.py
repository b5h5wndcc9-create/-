#!/usr/bin/env python3
"""Grid-search model parameters with chronological train/validation split."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import backtest_predictor as backtest
import worldcup_predictor as predictor


def parse_float_grid(value: str, default: list[float]) -> list[float]:
    if not value:
        return default
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def tournament_type_matches(row: backtest.ResultRow, tournament_type: str) -> bool:
    if tournament_type == "All":
        return True
    text = f"{row.tournament} {row.venue}".lower()
    tournament = row.tournament.lower()
    if tournament_type == "World Cup":
        return "world cup" in tournament and "qual" not in tournament
    if tournament_type == "Friendly":
        return "friendly" in tournament
    if tournament_type == "Qualifier":
        return "qual" in tournament
    if tournament_type == "Knockout":
        return any(token in text for token in ("knockout", "quarter", "semi", "final", "round of", "third place"))
    if tournament_type == "Group Stage":
        return "group" in text or ("world cup" in tournament and "qual" not in tournament)
    return True


def objective(summary: dict) -> float:
    return (
        0.60 * float(summary.get("outcome_log_loss", 99.0))
        + 0.35 * float(summary.get("outcome_brier", 99.0))
        - 0.05 * float(summary.get("outcome_accuracy", 0.0))
    )


def evaluate(
    rows: list[backtest.ResultRow],
    rest_lookup: dict,
    params: predictor.ModelParams,
    max_goals: int,
    use_fatigue: bool,
) -> tuple[dict, list[dict]]:
    scored = [
        backtest.score_row(row, params, max_goals, rest_lookup, use_fatigue=use_fatigue)
        for row in rows
    ]
    return backtest.summarize(scored, rows), scored


def params_to_json(params: predictor.ModelParams) -> dict:
    return {
        "base_total_goals": params.base_total_goals,
        "home_advantage_elo": params.home_advantage_elo,
        "mismatch_boost_cap": params.mismatch_boost_cap,
        "mismatch_boost_divisor": params.mismatch_boost_divisor,
        "draw_multiplier": params.draw_multiplier,
        "dixon_coles_rho": params.dixon_coles_rho,
        "recent_xg_max_weight": params.recent_xg_max_weight,
        "recent_xg_full_sample": params.recent_xg_full_sample,
        "favorite_late_goal_elo_threshold": params.favorite_late_goal_elo_threshold,
        "favorite_late_goal_xg": params.favorite_late_goal_xg,
        "underdog_consolation_xg": params.underdog_consolation_xg,
    }


def validate_sample_policy(
    total_rows: int,
    validation_rows: int,
    min_rows: int,
    min_validation_rows: int,
    allow_small_sample: bool,
) -> None:
    if allow_small_sample:
        return
    if total_rows < min_rows:
        raise SystemExit(
            f"Refusing small-sample tuning: {total_rows} rows available, {min_rows} required. "
            "Use --allow-small-sample for an experiment that cannot be promoted."
        )
    if validation_rows < min_validation_rows:
        raise SystemExit(
            f"Refusing undersized validation: {validation_rows} rows available, "
            f"{min_validation_rows} required. Use --allow-small-sample for an experiment."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune predictor model parameters with grid search.")
    parser.add_argument("--source", choices=("latest", "team-pages"), default="latest")
    parser.add_argument("--team-pages", nargs="*", default=[])
    parser.add_argument("--cache-hours", type=float, default=12.0)
    parser.add_argument("--limit", type=int, help="Use the most recent N rows before chronological train/validation split")
    parser.add_argument("--min-rows", type=int, default=300, help="Minimum rows required for promotable tuning")
    parser.add_argument("--min-validation-rows", type=int, default=60, help="Minimum untouched validation rows")
    parser.add_argument("--allow-small-sample", action="store_true", help="Allow experimental tuning below promotion thresholds")
    parser.add_argument(
        "--tournament-type",
        choices=("All", "World Cup", "Friendly", "Qualifier", "Knockout", "Group Stage"),
        default="All",
    )
    parser.add_argument("--base-total-goals-grid", default="2.45,2.55,2.65")
    parser.add_argument("--home-advantage-elo-grid", default="45,55,65")
    parser.add_argument("--mismatch-boost-cap-grid", default="0.65,0.75")
    parser.add_argument("--mismatch-boost-divisor-grid", default="650,750")
    parser.add_argument("--draw-multiplier-grid", default="0.95,1.0,1.05")
    parser.add_argument("--dc-rho-grid", default="-0.03,0.0,0.03")
    parser.add_argument("--max-goals", type=int, default=10)
    parser.add_argument("--include-fatigue-shadow", action="store_true", help="Include the non-production fatigue candidate in experimental tuning")
    parser.add_argument("--no-fatigue", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--out", default="best_params.json")
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    loaded_rows = backtest.dedupe_rows(backtest.load_rows(args))
    rows = [row for row in loaded_rows if tournament_type_matches(row, args.tournament_type)]
    rows = sorted(rows, key=lambda row: backtest.parse_row_date(row.date))
    if args.limit:
        rows = rows[-args.limit :]
    if len(rows) < 20:
        raise SystemExit(f"Not enough rows to tune after filters: {len(rows)}")

    split_index = max(1, int(len(rows) * 0.70))
    train_rows = rows[:split_index]
    validation_rows = rows[split_index:]
    if not validation_rows:
        raise SystemExit("Validation split is empty; use more rows.")
    validate_sample_policy(
        len(rows),
        len(validation_rows),
        args.min_rows,
        args.min_validation_rows,
        args.allow_small_sample,
    )
    rest_lookup = backtest.build_rest_lookup(loaded_rows)

    grids = {
        "base_total_goals": parse_float_grid(args.base_total_goals_grid, []),
        "home_advantage_elo": parse_float_grid(args.home_advantage_elo_grid, []),
        "mismatch_boost_cap": parse_float_grid(args.mismatch_boost_cap_grid, []),
        "mismatch_boost_divisor": parse_float_grid(args.mismatch_boost_divisor_grid, []),
        "draw_multiplier": parse_float_grid(args.draw_multiplier_grid, []),
        "dixon_coles_rho": parse_float_grid(args.dc_rho_grid, []),
    }

    default_params = predictor.load_model_params(None)
    best = None
    leaderboard = []
    keys = list(grids)
    for values in itertools.product(*(grids[key] for key in keys)):
        candidate_values = dict(zip(keys, values))
        params = predictor.ModelParams(
            base_total_goals=candidate_values["base_total_goals"],
            home_advantage_elo=candidate_values["home_advantage_elo"],
            mismatch_boost_cap=candidate_values["mismatch_boost_cap"],
            mismatch_boost_divisor=candidate_values["mismatch_boost_divisor"],
            draw_multiplier=candidate_values["draw_multiplier"],
            dixon_coles_rho=candidate_values["dixon_coles_rho"],
            recent_xg_max_weight=default_params.recent_xg_max_weight,
            recent_xg_full_sample=default_params.recent_xg_full_sample,
            favorite_late_goal_elo_threshold=default_params.favorite_late_goal_elo_threshold,
            favorite_late_goal_xg=default_params.favorite_late_goal_xg,
            underdog_consolation_xg=default_params.underdog_consolation_xg,
        )
        train_summary, _ = evaluate(train_rows, rest_lookup, params, args.max_goals, use_fatigue=not args.no_fatigue)
        score = objective(train_summary)
        item = {
            "score": round(score, 6),
            "params": params_to_json(params),
            "train_summary": train_summary,
        }
        leaderboard.append(item)
        if best is None or score < best["score"]:
            best = item

    if best is None:
        raise SystemExit("No parameter combinations were evaluated.")

    best_params = predictor.model_params_from_dict(best["params"])
    validation_summary, validation_sample = evaluate(
        validation_rows,
        rest_lookup,
        best_params,
        args.max_goals,
            use_fatigue=args.include_fatigue_shadow and not args.no_fatigue,
    )
    baseline_validation_summary, _ = evaluate(
        validation_rows,
        rest_lookup,
        default_params,
        args.max_goals,
        use_fatigue=args.include_fatigue_shadow and not args.no_fatigue,
    )
    sample_is_promotable = len(rows) >= args.min_rows and len(validation_rows) >= args.min_validation_rows
    improves_log_loss = validation_summary.get("outcome_log_loss", 99.0) < baseline_validation_summary.get("outcome_log_loss", 99.0)
    improves_brier = validation_summary.get("outcome_brier", 99.0) < baseline_validation_summary.get("outcome_brier", 99.0)
    promotion_reasons = []
    if not sample_is_promotable:
        promotion_reasons.append("sample_below_minimum")
    if not improves_log_loss:
        promotion_reasons.append("validation_log_loss_not_improved")
    if not improves_brier:
        promotion_reasons.append("validation_brier_not_improved")
    output = {
        "objective_formula": "0.60*outcome_log_loss + 0.35*outcome_brier - 0.05*outcome_accuracy",
        "tournament_type": args.tournament_type,
        "rows": {
            "total": len(rows),
            "train": len(train_rows),
            "validation": len(validation_rows),
            "date_range": [rows[0].date, rows[-1].date],
        },
        "best_params": params_to_json(best_params),
        "train_summary": best["train_summary"],
        "train_score": best["score"],
        "validation_summary": validation_summary,
        "validation_score": round(objective(validation_summary), 6),
        "baseline_validation_summary": baseline_validation_summary,
        "sample_policy": {
            "min_rows": args.min_rows,
            "min_validation_rows": args.min_validation_rows,
            "allow_small_sample": args.allow_small_sample,
        },
        "promotion_eligible": sample_is_promotable and improves_log_loss and improves_brier,
        "promotion_reasons": promotion_reasons,
        "leaderboard": sorted(leaderboard, key=lambda item: item["score"])[:20],
        "validation_sample": validation_sample[:20],
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_params": output["best_params"], "train_summary": output["train_summary"], "validation_summary": validation_summary, "out": str(out_path.resolve())}, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
