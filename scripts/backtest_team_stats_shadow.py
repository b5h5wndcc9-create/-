#!/usr/bin/env python3
"""Shadow ablation for pre-match team statistics.

This never edits production parameters. It tests whether prior completed
team-stat aggregates can improve already-recorded prediction probabilities.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LEDGER = SCRIPT_DIR / "api_football_postmatch.latest.json"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "worldcup_predictor"
DEFAULT_XHS_STATS = SCRIPT_DIR / "xhs_match_stats.latest.json"
DEFAULT_OUT = SCRIPT_DIR / "team_stats_shadow_backtest.latest.json"
DEFAULT_REPORT = SCRIPT_DIR / "team_stats_shadow_backtest.latest.md"
OUTCOMES = ("home_win", "draw", "away_win")
STAT_TYPES = {
    "possession": "Ball Possession",
    "corners": "Corner Kicks",
    "total_shots": "Total Shots",
    "shots_on_goal": "Shots on Goal",
    "offsides": "Offsides",
    "fouls": "Fouls",
    "yellow_cards": "Yellow Cards",
    "red_cards": "Red Cards",
    "penalties": "Penalty",
    "pass_success": "Passes %",
    "expected_goals": "expected_goals",
}


def load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip().rstrip("%"))
    except ValueError:
        return None


def kickoff_key(match: dict) -> datetime | None:
    value = match.get("kickoff")
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def stats_for_fixture(cache_dir: Path, fixture_id: object) -> dict[str, dict[str, float]]:
    payload = load_json(cache_dir / f"api_football_fixtures_statistics_fixture_{fixture_id}.json")
    result = {}
    for row in payload.get("response") or []:
        team = str((row.get("team") or {}).get("name") or "").strip()
        values = {str(item.get("type")): item.get("value") for item in row.get("statistics") or []}
        stats = {
            field: number
            for field, api_name in STAT_TYPES.items()
            for number in [as_float(values.get(api_name))]
            if number is not None
        }
        if team and stats:
            result[team] = stats
    return result


def match_date(match: dict) -> str:
    if match.get("local_date"):
        return str(match.get("local_date"))
    kickoff = kickoff_key(match)
    return kickoff.date().isoformat() if kickoff else ""


def stats_for_fixture_xhs(xhs_payload: dict, match: dict) -> dict[str, dict[str, float]]:
    home = str(match.get("home") or "")
    away = str(match.get("away") or "")
    local_date = match_date(match)
    wanted_id = match.get("xhs_match_id")
    for row in xhs_payload.get("matches") or []:
        stats = row.get("stats") or {}
        home_stats = stats.get("home") or {}
        away_stats = stats.get("away") or {}
        if not home_stats or not away_stats:
            continue
        if wanted_id and str(row.get("xhs_match_id")) == str(wanted_id):
            return {home: home_stats, away: away_stats}
        if str(row.get("date") or "") != local_date:
            continue
        row_home = str(row.get("home") or "")
        row_away = str(row.get("away") or "")
        if team_key(row_home) == team_key(home) and team_key(row_away) == team_key(away):
            return {home: home_stats, away: away_stats}
        if team_key(row_home) == team_key(away) and team_key(row_away) == team_key(home):
            return {home: away_stats, away: home_stats}
    return {}


def history_key(match: dict) -> tuple[str, str, str]:
    return (match_date(match), team_key(match.get("home")), team_key(match.get("away")))


def xhs_history_rows(xhs_payload: dict) -> list[dict]:
    rows = []
    for row in xhs_payload.get("matches") or []:
        stats = row.get("stats") or {}
        home_stats = stats.get("home") or {}
        away_stats = stats.get("away") or {}
        if not home_stats or not away_stats:
            continue
        home = str(row.get("home") or "").strip()
        away = str(row.get("away") or "").strip()
        date_value = str(row.get("date") or "")
        if not home or not away or not date_value:
            continue
        rows.append({"date": date_value, "home": home, "away": away, "stats": {"home": home_stats, "away": away_stats}})
    return sorted(rows, key=lambda item: (item["date"], team_key(item["home"]), team_key(item["away"])))


def stats_for_match(cache_dir: Path, xhs_payload: dict, match: dict) -> tuple[dict[str, dict[str, float]], str]:
    stats = stats_for_fixture(cache_dir, match.get("fixture_id"))
    home = str(match.get("home") or "")
    away = str(match.get("away") or "")
    if stats.get(home) and stats.get(away):
        return stats, "api_football"
    stats = stats_for_fixture_xhs(xhs_payload, match)
    if stats:
        return stats, "xiaohongshu_match_detail"
    return {}, "missing"


def team_key(name: object) -> str:
    return str(name or "").strip().casefold()


def add_stats(state: dict, team: str, own: dict[str, float], opp: dict[str, float]) -> None:
    row = state.setdefault(team_key(team), {"matches": 0.0, "own": defaultdict(float), "opp": defaultdict(float)})
    row["matches"] += 1.0
    for key, value in own.items():
        row["own"][key] += value
    for key, value in opp.items():
        row["opp"][key] += value


def apply_match_stats(state: dict, match: dict, stats: dict[str, dict[str, float]]) -> bool:
    home = str(match.get("home") or "")
    away = str(match.get("away") or "")
    home_stats = stats.get(home)
    away_stats = stats.get(away)
    if not home_stats or not away_stats:
        return False
    add_stats(state, home, home_stats, away_stats)
    add_stats(state, away, away_stats, home_stats)
    return True


def averages(row: dict | None) -> dict:
    if not row or row.get("matches", 0) <= 0:
        return {}
    matches = float(row["matches"])
    return {
        "matches": int(matches),
        "own": {key: value / matches for key, value in row["own"].items()},
        "opp": {key: value / matches for key, value in row["opp"].items()},
    }


def pressure_score(avg: dict) -> float:
    own = avg.get("own") or {}
    opp = avg.get("opp") or {}
    return (
        0.55 * own.get("shots_on_goal", 0.0)
        + 0.20 * own.get("total_shots", 0.0)
        + 0.15 * own.get("corners", 0.0)
        + 0.90 * own.get("expected_goals", 0.0)
        + 0.03 * own.get("possession", 0.0)
        + 0.02 * own.get("pass_success", 0.0)
        - 0.45 * opp.get("shots_on_goal", 0.0)
        - 0.15 * opp.get("total_shots", 0.0)
        - 0.25 * own.get("red_cards", 0.0)
        - 0.06 * own.get("yellow_cards", 0.0)
    )


def baseline_probs(match: dict) -> dict | None:
    evaluation = match.get("evaluation") or {}
    for family in ("blended", "calibrated"):
        probs = (evaluation.get(family) or {}).get("probabilities")
        if isinstance(probs, dict) and all(label in probs for label in OUTCOMES):
            return {label: float(probs[label]) for label in OUTCOMES}
    return None


def actual_outcome(match: dict) -> str | None:
    evaluation = match.get("evaluation") or {}
    outcome = evaluation.get("actual_outcome")
    return outcome if outcome in OUTCOMES else None


def adjust_probs(probs: dict[str, float], edge: float, weight: float) -> dict[str, float]:
    home_scale = math.exp(max(-2.0, min(2.0, weight * edge)))
    away_scale = math.exp(max(-2.0, min(2.0, -weight * edge)))
    adjusted = {
        "home_win": probs["home_win"] * home_scale,
        "draw": probs["draw"],
        "away_win": probs["away_win"] * away_scale,
    }
    total = sum(adjusted.values()) or 1.0
    return {key: adjusted[key] / total for key in OUTCOMES}


def metrics(rows: list[dict], family: str) -> dict:
    if not rows:
        return {"matches": 0}
    brier = 0.0
    log_loss = 0.0
    hits = 0
    for row in rows:
        probs = row[family]
        actual = row["actual"]
        log_loss += -math.log(max(1e-12, probs[actual]))
        hits += int(max(OUTCOMES, key=probs.get) == actual)
        brier += sum((probs[label] - (1.0 if label == actual else 0.0)) ** 2 for label in OUTCOMES)
    n = len(rows)
    return {
        "matches": n,
        "accuracy": round(hits / n, 6),
        "log_loss": round(log_loss / n, 6),
        "brier": round(brier / n, 6),
    }


def objective(value: dict) -> float:
    return 0.60 * value.get("log_loss", 99.0) + 0.35 * value.get("brier", 99.0) - 0.05 * value.get("accuracy", 0.0)


def chronological_rows(ledger: dict, cache_dir: Path, xhs_payload: dict | None = None) -> tuple[list[dict], list[dict], dict]:
    state: dict = {}
    scored = []
    skipped = []
    pairs = []
    source_counts: dict[str, int] = defaultdict(int)
    xhs_payload = xhs_payload or {}
    xhs_history = xhs_history_rows(xhs_payload)
    applied_history: set[tuple[str, str, str]] = set()
    for match in ledger.get("matches") or []:
        kickoff = kickoff_key(match)
        if kickoff is None:
            skipped.append({"fixture_id": match.get("fixture_id"), "reason": "missing_kickoff"})
            continue
        pairs.append((kickoff, match))
    pairs.sort(key=lambda item: (item[0], int(item[1].get("fixture_id") or 0)))

    for kickoff, bucket_iter in groupby(pairs, key=lambda item: item[0]):
        bucket = [match for _, match in bucket_iter]
        cutoff_date = min(match_date(match) for match in bucket if match_date(match))
        for history in xhs_history:
            if history["date"] >= cutoff_date:
                break
            key = history_key(history)
            if key in applied_history:
                continue
            stats = {history["home"]: history["stats"]["home"], history["away"]: history["stats"]["away"]}
            if apply_match_stats(state, history, stats):
                applied_history.add(key)
                source_counts["xiaohongshu_match_detail"] += 1

        for match in bucket:
            probs = baseline_probs(match)
            actual = actual_outcome(match)
            home_avg = averages(state.get(team_key(match.get("home"))))
            away_avg = averages(state.get(team_key(match.get("away"))))
            if not probs or not actual:
                skipped.append({"fixture_id": match.get("fixture_id"), "reason": "missing_baseline_or_actual"})
                continue
            if not home_avg or not away_avg:
                skipped.append({"fixture_id": match.get("fixture_id"), "reason": "missing_prior_team_stats"})
                continue
            edge = pressure_score(home_avg) - pressure_score(away_avg)
            scored.append(
                {
                    "fixture_id": match.get("fixture_id"),
                    "kickoff": kickoff.isoformat(),
                    "match": f"{match.get('home')} vs {match.get('away')}",
                    "actual": actual,
                    "baseline": probs,
                    "edge": round(edge, 6),
                    "home_prior_matches": home_avg["matches"],
                    "away_prior_matches": away_avg["matches"],
                }
            )

        for match in bucket:
            stats, source = stats_for_match(cache_dir, xhs_payload, match)
            if source == "missing":
                source_counts[source] += 1
                continue
            key = history_key(match)
            if key in applied_history:
                continue
            if apply_match_stats(state, match, stats):
                applied_history.add(key)
                source_counts[source] += 1
    return scored, skipped, dict(source_counts)


def run_backtest(ledger: dict, cache_dir: Path, weights: list[float], min_samples: int, xhs_payload: dict | None = None) -> dict:
    rows, skipped, source_counts = chronological_rows(ledger, cache_dir, xhs_payload)
    split = max(1, int(len(rows) * 0.70)) if rows else 0
    train = rows[:split]
    validation = rows[split:]
    evaluations = {}
    for weight in weights:
        key = f"{weight:.4f}"
        weighted = [
            {**row, "shadow": adjust_probs(row["baseline"], row["edge"], weight)}
            for row in rows
        ]
        evaluations[key] = {
            "weight": weight,
            "train": {
                "baseline": metrics(weighted[:split], "baseline"),
                "shadow": metrics(weighted[:split], "shadow"),
            },
            "validation": {
                "baseline": metrics(weighted[split:], "baseline"),
                "shadow": metrics(weighted[split:], "shadow"),
            },
        }
    best_key = min(evaluations, key=lambda key: objective(evaluations[key]["train"]["shadow"])) if evaluations else None
    best = evaluations.get(best_key) if best_key else None
    baseline_validation = best["validation"]["baseline"] if best else {"matches": 0}
    shadow_validation = best["validation"]["shadow"] if best else {"matches": 0}
    improves = bool(
        best
        and shadow_validation.get("matches")
        and shadow_validation.get("log_loss", 99) < baseline_validation.get("log_loss", 99)
        and shadow_validation.get("brier", 99) < baseline_validation.get("brier", 99)
    )
    enough = len(rows) >= min_samples and len(validation) >= max(5, min_samples // 5)
    return {
        "status": "promotion_candidate" if enough and improves and best and best["weight"] > 0 else "shadow_only",
        "mode": "shadow",
        "applied_to_model": False,
        "model_weight": 0.0,
        "chronological_no_leakage": True,
        "completed_source_matches": len(ledger.get("matches") or []),
        "stats_source_counts": source_counts,
        "eligible_matches": len(rows),
        "train_matches": len(train),
        "validation_matches": len(validation),
        "minimum_samples": min_samples,
        "diagnostic_best_weight": best["weight"] if best else None,
        "recommended_production_weight": best["weight"] if enough and improves and best and best["weight"] > 0 else 0.0,
        "evaluations": evaluations,
        "skipped": skipped[:50],
        "reasons": [
            *(["sample below promotion threshold"] if not enough else []),
            *(["validation did not improve both log_loss and brier"] if not improves else []),
        ],
    }


def write_report(path: Path, result: dict) -> None:
    best_key = f"{result.get('diagnostic_best_weight', 0.0):.4f}" if result.get("diagnostic_best_weight") is not None else None
    best = (result.get("evaluations") or {}).get(best_key or "") or {}
    lines = [
        "# Team Stats Shadow Backtest",
        "",
        f"- Status: {result.get('status')}",
        f"- Eligible matches: {result.get('eligible_matches')}",
        f"- Stats source counts: {result.get('stats_source_counts')}",
        f"- Best diagnostic weight: {result.get('diagnostic_best_weight')}",
        f"- Recommended production weight: {result.get('recommended_production_weight')}",
        f"- Applied to model: {result.get('applied_to_model')}",
        "",
        "## Best Weight Metrics",
        "",
        f"- Train baseline: {(best.get('train') or {}).get('baseline')}",
        f"- Train shadow: {(best.get('train') or {}).get('shadow')}",
        f"- Validation baseline: {(best.get('validation') or {}).get('baseline')}",
        f"- Validation shadow: {(best.get('validation') or {}).get('shadow')}",
        "",
        "## Reasons",
        "",
        *[f"- {reason}" for reason in result.get("reasons") or ["none"]],
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest team-stat shadow probability adjustments.")
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--xhs-stats", default=str(DEFAULT_XHS_STATS))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--weights", default="0,0.01,0.02,0.03,0.04,0.05,0.075,0.1")
    parser.add_argument("--minimum-samples", type=int, default=50)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = [float(item) for item in args.weights.split(",") if item.strip()]
    result = run_backtest(
        load_json(Path(args.ledger)),
        Path(args.cache_dir),
        weights,
        args.minimum_samples,
        load_json(Path(args.xhs_stats)),
    )
    out = Path(args.out)
    report = Path(args.report)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
