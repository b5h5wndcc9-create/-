#!/usr/bin/env python3
"""Backtest the national-team predictor using the same predict() path as live runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from http_cache import BACKTEST_HEADERS, fetch_cached_text
import worldcup_predictor as predictor


ELO_BASE_URL = "https://www.eloratings.net"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "worldcup_predictor" / "backtest"


@dataclass(frozen=True)
class ResultRow:
    date: str
    home_code: str
    away_code: str
    home_goals: int
    away_goals: int
    tournament: str
    venue: str
    elo_change: float
    home_elo_after: float
    away_elo_after: float

    @property
    def home_elo_before(self) -> float:
        return self.home_elo_after - self.elo_change

    @property
    def away_elo_before(self) -> float:
        return self.away_elo_after + self.elo_change

    @property
    def neutral(self) -> bool:
        return bool(self.venue) and self.venue != self.home_code

    @property
    def outcome(self) -> str:
        if self.home_goals > self.away_goals:
            return "home_win"
        if self.home_goals < self.away_goals:
            return "away_win"
        return "draw"


def parse_signed_float(value: str) -> float:
    value = value.strip().replace("\u2212", "-")
    return float(value) if value else 0.0


def parse_row_date(value: str) -> date:
    parts = [int(part) for part in value.split("-")]
    if len(parts) != 3:
        raise ValueError(f"Invalid row date: {value}")
    year, month, day = parts
    return date(year, month, day)


def parse_result_rows(tsv: str) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for fields in csv.reader(tsv.splitlines(), delimiter="\t"):
        if len(fields) < 12:
            continue
        try:
            row = ResultRow(
                date=f"{fields[0]}-{fields[1]}-{fields[2]}",
                home_code=fields[3],
                away_code=fields[4],
                home_goals=int(fields[5]),
                away_goals=int(fields[6]),
                tournament=fields[7],
                venue=fields[8],
                elo_change=parse_signed_float(fields[9]),
                home_elo_after=parse_signed_float(fields[10]),
                away_elo_after=parse_signed_float(fields[11]),
            )
            parse_row_date(row.date)
            rows.append(row)
        except (ValueError, IndexError):
            continue
    return rows


def load_latest(cache_hours: float) -> list[ResultRow]:
    text = fetch_cached_text(
        f"{ELO_BASE_URL}/latest.tsv",
        DEFAULT_CACHE_DIR / "latest.tsv",
        max_age_seconds=cache_hours * 3600,
        headers=BACKTEST_HEADERS,
        timeout=30,
        errors="replace",
        stale_if_error=True,
    )
    return parse_result_rows(text)


def load_team_page(page: str, cache_hours: float) -> list[ResultRow]:
    page = page.strip().strip("/")
    text = fetch_cached_text(
        f"{ELO_BASE_URL}/{page}.tsv",
        DEFAULT_CACHE_DIR / f"{page}.tsv",
        max_age_seconds=cache_hours * 3600,
        headers=BACKTEST_HEADERS,
        timeout=30,
        errors="replace",
        stale_if_error=True,
    )
    return parse_result_rows(text)


def dedupe_rows(rows: list[ResultRow]) -> list[ResultRow]:
    seen = set()
    out = []
    for row in rows:
        key = row_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def row_key(row: ResultRow) -> tuple:
    return (row.date, row.home_code, row.away_code, row.home_goals, row.away_goals, row.tournament)


def build_rest_lookup(rows: list[ResultRow]) -> dict[tuple, tuple[int | None, int | None]]:
    rest_lookup: dict[tuple, tuple[int | None, int | None]] = {}
    last_played: dict[str, date] = {}
    for row in sorted(rows, key=lambda item: parse_row_date(item.date)):
        match_date = parse_row_date(row.date)
        home_last = last_played.get(row.home_code)
        away_last = last_played.get(row.away_code)
        home_rest = (match_date - home_last).days if home_last else None
        away_rest = (match_date - away_last).days if away_last else None
        rest_lookup[row_key(row)] = (home_rest, away_rest)
        last_played[row.home_code] = match_date
        last_played[row.away_code] = match_date
    return rest_lookup


def pct_to_prob(value: str | None) -> float:
    try:
        return float(str(value).rstrip("%")) / 100.0
    except Exception:
        return 0.0


def result_top_scores(result: dict) -> list[tuple[int, int]]:
    scores = []
    for item in result.get("top_scores") or []:
        try:
            home_s, away_s = str(item.get("score", "")).split("-", 1)
            scores.append((int(home_s), int(away_s)))
        except Exception:
            continue
    return scores


def score_row(
    row: ResultRow,
    model_params: predictor.ModelParams,
    max_goals: int,
    rest_lookup: dict[tuple, tuple[int | None, int | None]],
    use_fatigue: bool,
) -> dict:
    home = predictor.TeamInput(row.home_code, row.home_elo_before, code=row.home_code)
    away = predictor.TeamInput(row.away_code, row.away_elo_before, code=row.away_code)
    home_rest, away_rest = rest_lookup.get(row_key(row), (None, None))
    fatigue_data_available = home_rest is not None and away_rest is not None
    context_data = {
        "match": {
            "fixture_tournament": row.tournament,
            "enable_tournament_adjustment": True,
            "enable_group_context_adjustment": False,
        },
        "home": {},
        "away": {},
    }
    if use_fatigue and fatigue_data_available:
        context_data["home"]["rest_days"] = home_rest
        context_data["away"]["rest_days"] = away_rest

    context = predictor.build_match_context(
        home,
        away,
        context_data,
        {},
        model_params=model_params,
        apply_fatigue=use_fatigue,
    )
    result = predictor.predict(
        home,
        away,
        neutral=row.neutral,
        max_goals=max_goals,
        context=context,
        model_params=model_params,
    )
    outcome_probs = {
        key: pct_to_prob(result.get("probabilities", {}).get(key))
        for key in ("home_win", "draw", "away_win")
    }
    predicted = max(outcome_probs, key=outcome_probs.get)
    top_scores = result_top_scores(result)
    actual_score = (row.home_goals, row.away_goals)
    predicted_over = pct_to_prob(result.get("over_under_2_5", {}).get("over")) >= 0.5
    fatigue_context = (result.get("context_adjustments") or {}).get("fatigue_context") or {}
    return {
        "date": row.date,
        "match": f"{row.home_code} {row.home_goals}-{row.away_goals} {row.away_code}",
        "tournament": row.tournament,
        "neutral": row.neutral,
        "home_xg": result["expected_goals"]["home"],
        "away_xg": result["expected_goals"]["away"],
        "outcome": row.outcome,
        "predicted_outcome": predicted,
        "outcome_probability": outcome_probs[row.outcome],
        "outcome_probs": outcome_probs,
        "top_score": f"{top_scores[0][0]}-{top_scores[0][1]}" if top_scores else None,
        "top_score_hit": bool(top_scores and actual_score == top_scores[0]),
        "top5_score_hit": actual_score in top_scores,
        "over_25": pct_to_prob(result.get("over_under_2_5", {}).get("over")),
        "over_25_correct": (row.home_goals + row.away_goals > 2.5) == predicted_over,
        "fatigue_data_available": fatigue_data_available,
        "fatigue_adjustment_applied": bool(fatigue_context.get("applied_to_model")),
        "raw_probabilities": result.get("raw_probabilities"),
        "calibrated_probabilities": result.get("calibrated_probabilities"),
        "data_quality": result.get("data_quality"),
    }


def brier_score(probs: dict[str, float], actual: str) -> float:
    labels = ("home_win", "draw", "away_win")
    return sum((probs[label] - (1.0 if label == actual else 0.0)) ** 2 for label in labels)


def calibration_buckets(scored: list[dict]) -> list[dict]:
    buckets = []
    for low in range(0, 100, 10):
        high = low + 10
        rows = [row for row in scored if low / 100 <= max(row["outcome_probs"].values()) < high / 100]
        if not rows:
            continue
        buckets.append(
            {
                "bucket": f"{low}-{high}%",
                "n": len(rows),
                "avg_confidence": round(sum(max(r["outcome_probs"].values()) for r in rows) / len(rows), 3),
                "hit_rate": round(sum(r["predicted_outcome"] == r["outcome"] for r in rows) / len(rows), 3),
            }
        )
    return buckets


def summarize(scored: list[dict], rows: list[ResultRow]) -> dict:
    if not scored:
        return {"matches": 0}
    n = len(scored)
    return {
        "matches": n,
        "date_range": [min(row.date for row in rows), max(row.date for row in rows)],
        "outcome_accuracy": round(sum(r["predicted_outcome"] == r["outcome"] for r in scored) / n, 3),
        "outcome_log_loss": round(-sum(math.log(max(1e-12, r["outcome_probability"])) for r in scored) / n, 3),
        "outcome_brier": round(sum(brier_score(r["outcome_probs"], r["outcome"]) for r in scored) / n, 3),
        "top_score_hit_rate": round(sum(r["top_score_hit"] for r in scored) / n, 3),
        "top5_score_hit_rate": round(sum(r["top5_score_hit"] for r in scored) / n, 3),
        "over_2_5_accuracy": round(sum(r["over_25_correct"] for r in scored) / n, 3),
        "avg_actual_goals": round(sum(row.home_goals + row.away_goals for row in rows) / n, 3),
        "avg_predicted_goals": round(sum(r["home_xg"] + r["away_xg"] for r in scored) / n, 3),
        "fatigue_data_available_rate": round(sum(r["fatigue_data_available"] for r in scored) / n, 3),
        "fatigue_adjustment_applied_rate": round(sum(r["fatigue_adjustment_applied"] for r in scored) / n, 3),
        "calibration": calibration_buckets(scored),
    }


def metric_delta(with_fatigue: dict, baseline: dict) -> dict:
    return {
        "outcome_log_loss": round(with_fatigue.get("outcome_log_loss", 0.0) - baseline.get("outcome_log_loss", 0.0), 4),
        "outcome_brier": round(with_fatigue.get("outcome_brier", 0.0) - baseline.get("outcome_brier", 0.0), 4),
        "outcome_accuracy": round(with_fatigue.get("outcome_accuracy", 0.0) - baseline.get("outcome_accuracy", 0.0), 4),
    }


def write_markdown(path: Path, summary: dict, scored: list[dict], args: argparse.Namespace) -> None:
    lines = [
        "# Predictor Backtest",
        "",
        f"- Matches: {summary.get('matches', 0)}",
        f"- Date range: {summary.get('date_range', ['N/A', 'N/A'])[0]} to {summary.get('date_range', ['N/A', 'N/A'])[1]}",
        f"- Outcome accuracy: {summary.get('outcome_accuracy')}",
        f"- Outcome log loss: {summary.get('outcome_log_loss')}",
        f"- Outcome Brier: {summary.get('outcome_brier')}",
        f"- Fatigue data available rate: {summary.get('fatigue_data_available_rate')}",
        f"- Fatigue adjustment applied rate: {summary.get('fatigue_adjustment_applied_rate')}",
        "",
        "## Settings",
        "",
        f"- Source: {args.source}",
        f"- Team pages: {', '.join(args.team_pages) if args.team_pages else 'none'}",
        f"- Params file: {args.params_file or 'configs/model_params_default.json'}",
        "",
        "## Calibration",
        "",
    ]
    for bucket in summary.get("calibration", []):
        lines.append(f"- {bucket['bucket']}: n={bucket['n']}, avg_conf={bucket['avg_confidence']}, hit_rate={bucket['hit_rate']}")
    lines.extend(["", "## Recent Sample", ""])
    for item in scored[:20]:
        probs = item["outcome_probs"]
        lines.append(
            f"- {item['date']} {item['match']} | pred={item['predicted_outcome']} "
            f"({probs['home_win']:.2f}/{probs['draw']:.2f}/{probs['away_win']:.2f}) "
            f"| fatigue={item['fatigue_adjustment_applied']} | top_score={item['top_score']}"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest the Elo + Poisson score predictor.")
    parser.add_argument("--source", choices=("latest", "team-pages"), default="latest")
    parser.add_argument("--team-pages", nargs="*", default=[], help="World Football Elo page names, e.g. Germany Brazil")
    parser.add_argument("--cache-hours", type=float, default=12.0)
    parser.add_argument("--limit", type=int, help="Limit to the most recent N rows after rest-day features are calculated")
    parser.add_argument("--params-file", help="JSON model parameter file. Defaults to configs/model_params_default.json")
    parser.add_argument("--max-goals", type=int, default=10)
    parser.add_argument("--ablation", action="store_true", help="Compare baseline vs with-fatigue")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "backtest_latest.json"))
    parser.add_argument("--report", default=str(Path(__file__).resolve().parent / "backtest_latest.md"))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def load_rows(args: argparse.Namespace) -> list[ResultRow]:
    if args.source == "team-pages":
        if not args.team_pages:
            raise SystemExit("--source team-pages requires --team-pages")
        rows = []
        for page in args.team_pages:
            rows.extend(load_team_page(page, args.cache_hours))
        return dedupe_rows(rows)
    return load_latest(args.cache_hours)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    model_params = predictor.load_model_params(args.params_file)
    all_rows = dedupe_rows(load_rows(args))
    all_rows = sorted(all_rows, key=lambda row: parse_row_date(row.date), reverse=True)
    rest_lookup = build_rest_lookup(all_rows)
    scored_rows = all_rows[: args.limit] if args.limit else all_rows

    scored_production = [
        score_row(row, model_params, args.max_goals, rest_lookup, use_fatigue=False)
        for row in scored_rows
    ]
    summary = summarize(scored_production, scored_rows)
    result = {
        "summary": summary,
        "settings": vars(args),
        "sample": scored_production[:50],
    }

    if args.ablation:
        scored_with_fatigue = [
            score_row(row, model_params, args.max_goals, rest_lookup, use_fatigue=True)
            for row in scored_rows
        ]
        fatigue_summary = summarize(scored_with_fatigue, scored_rows)
        result["ablation"] = {
            "baseline": summary,
            "with_fatigue": fatigue_summary,
            "delta_with_fatigue_minus_baseline": metric_delta(fatigue_summary, summary),
        }

    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report_path, summary, scored_production, args)
    output = {"json": str(out_path.resolve()), "report": str(report_path.resolve()), **summary}
    if args.ablation:
        output["ablation"] = result["ablation"]
    print(json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
