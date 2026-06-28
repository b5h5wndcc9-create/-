#!/usr/bin/env python3
"""Collect API-Football results/xG/red cards and evaluate immutable predictions."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import worldcup_predictor as predictor
import xhs_player_data


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_ROOT = SCRIPT_DIR / "prediction_snapshots"
DEFAULT_LEDGER = SCRIPT_DIR / "api_football_postmatch.latest.json"
DEFAULT_RECENT_XG = SCRIPT_DIR / "api_football_recent_xg.latest.json"
DEFAULT_XHS_RANK_FILE = SCRIPT_DIR / "xhs_shooters.latest.json"
DEFAULT_XHS_PLAYER_PROFILES_FILE = SCRIPT_DIR / "xhs_worldcup_players.latest.json"
COMPLETED_STATUSES = {"FT", "AET", "PEN"}
OUTCOMES = ("home_win", "draw", "away_win")
STAGE_PRIORITY = {"t_minus_1": 1, "t_minus_75": 2, "t_minus_15": 3}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect completed API-Football matches and evaluate predictions.")
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--api-football-key", default=predictor.read_env_var("API_FOOTBALL_KEY"))
    parser.add_argument("--cache-hours", type=float, default=0.0)
    parser.add_argument("--league-id", type=int, default=1, help="API-Football competition id. Default: World Cup (1).")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--snapshot-root", default=str(DEFAULT_SNAPSHOT_ROOT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    parser.add_argument("--recent-xg-out", default=str(DEFAULT_RECENT_XG))
    parser.add_argument("--rolling-window", type=int, default=6)
    parser.add_argument("--monitor-min-sample", type=int, default=30)
    parser.add_argument("--tuning-min-sample", type=int, default=100)
    parser.add_argument("--skip-xhs-player-refresh", action="store_true", help="Do not refresh XHS player rankings after all daily matches finish")
    parser.add_argument("--xhs-rank-file", default=str(DEFAULT_XHS_RANK_FILE))
    parser.add_argument("--xhs-player-profiles-file", default=str(DEFAULT_XHS_PLAYER_PROFILES_FILE))
    parser.add_argument("--xhs-player-cache-hours", type=float, default=24.0)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def normalized_probabilities(value: object) -> dict[str, float] | None:
    if not isinstance(value, dict):
        return None
    result = {key: as_float(value.get(key)) for key in OUTCOMES}
    if any(item is None for item in result.values()):
        return None
    probabilities = {key: float(item) for key, item in result.items() if item is not None}
    total = sum(probabilities.values())
    if total <= 0:
        return None
    if total > 1.5:
        probabilities = {key: item / 100.0 for key, item in probabilities.items()}
        total = sum(probabilities.values())
    return {key: item / total for key, item in probabilities.items()}


def actual_outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home_win"
    if home_goals < away_goals:
        return "away_win"
    return "draw"


def probability_metrics(probabilities: dict[str, float] | None, outcome: str) -> dict | None:
    if not probabilities:
        return None
    predicted = max(probabilities, key=probabilities.get)
    actual_probability = max(1e-12, probabilities[outcome])
    brier = sum((probabilities[key] - (1.0 if key == outcome else 0.0)) ** 2 for key in OUTCOMES)
    return {
        "probabilities": {key: round(probabilities[key], 6) for key in OUTCOMES},
        "predicted_outcome": predicted,
        "actual_probability": round(actual_probability, 6),
        "accuracy": predicted == outcome,
        "log_loss": round(-math.log(actual_probability), 6),
        "brier": round(brier, 6),
    }


def statistics_by_team(payload: dict) -> dict[str, dict[str, object]]:
    result = {}
    for row in payload.get("response") or []:
        team = str((row.get("team") or {}).get("name") or "").strip()
        if team:
            result[team] = {str(item.get("type")): item.get("value") for item in row.get("statistics") or []}
    return result


def red_cards_by_team(events_payload: dict) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for event in events_payload.get("response") or []:
        if event.get("type") == "Card" and "Red Card" in str(event.get("detail") or ""):
            team = str((event.get("team") or {}).get("name") or "").strip()
            if team:
                counts[team] += 1
    return dict(counts)


def snapshot_matches(snapshot: dict, fixture_id: int, home: str, away: str) -> bool:
    fixture = snapshot.get("fixture") or {}
    prediction = snapshot.get("prediction") or {}
    workflow = prediction.get("workflow") or {}
    candidate_id = fixture.get("api_football_fixture") or workflow.get("api_football_fixture")
    if candidate_id is not None and str(candidate_id) == str(fixture_id):
        return True
    return predictor.names_match(home, str(fixture.get("home") or "")) and predictor.names_match(
        away, str(fixture.get("away") or "")
    )


def select_snapshots_by_stage(
    root: Path,
    target_date: str,
    fixture_id: int,
    home: str,
    away: str,
    kickoff: str,
) -> dict[str, dict]:
    directory = root / target_date
    if not directory.exists():
        return {}
    kickoff_dt = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
    candidates: dict[str, tuple[datetime, Path, dict]] = {}
    for path in directory.rglob("*.json"):
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8-sig"))
            generated = datetime.fromisoformat(str(snapshot.get("generated_at")).replace("Z", "+00:00"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
        if generated.tzinfo is None:
            generated = generated.replace(tzinfo=timezone.utc)
        if generated >= kickoff_dt or not snapshot_matches(snapshot, fixture_id, home, away):
            continue
        stage = str(snapshot.get("stage") or "")
        if stage not in STAGE_PRIORITY:
            continue
        current = candidates.get(stage)
        if current is None or generated > current[0]:
            candidates[stage] = (generated, path, snapshot)
    return {
        stage: {"snapshot": snapshot, "path": str(path.resolve())}
        for stage, (_, path, snapshot) in candidates.items()
    }


def select_snapshot(root: Path, target_date: str, fixture_id: int, home: str, away: str, kickoff: str) -> tuple[dict | None, str | None]:
    candidates = select_snapshots_by_stage(root, target_date, fixture_id, home, away, kickoff)
    if not candidates:
        return None, None
    stage = max(candidates, key=lambda item: STAGE_PRIORITY.get(item, 0))
    return candidates[stage]["snapshot"], candidates[stage]["path"]


def evaluate_snapshot(snapshot: dict | None, home_goals: int, away_goals: int) -> dict:
    if not snapshot:
        return {"status": "missing_prediction_snapshot"}
    prediction = snapshot.get("prediction") or {}
    outcome = actual_outcome(home_goals, away_goals)
    calibrated = normalized_probabilities(prediction.get("calibrated_probabilities_float") or prediction.get("calibrated_probabilities"))
    market_present = bool(prediction.get("market_implied_probabilities") or prediction.get("market_implied_probabilities_float"))
    blended = normalized_probabilities(prediction.get("blended_probabilities_float") or prediction.get("blended_probabilities")) if market_present else None
    market_weight_shadow = prediction.get("dynamic_market_weight_shadow") or {}
    data_quality = prediction.get("data_quality") or {}
    shadow_probabilities = normalized_probabilities(
        market_weight_shadow.get("candidate_probabilities_float") or market_weight_shadow.get("candidate_probabilities")
    )
    score = f"{home_goals}-{away_goals}"
    top_scores = [str(item.get("score")) for item in prediction.get("top_scores") or []]
    return {
        "status": "evaluated",
        "stage": snapshot.get("stage"),
        "prediction_generated_at": snapshot.get("generated_at"),
        "excluded_from_backtest": bool(snapshot.get("excluded_from_backtest", False)),
        "exclusion_reason": snapshot.get("exclusion_reason"),
        "actual_outcome": outcome,
        "actual_score": score,
        "calibrated": probability_metrics(calibrated, outcome),
        "blended": probability_metrics(blended, outcome),
        "dynamic_market_weight_shadow": probability_metrics(shadow_probabilities, outcome),
        "dynamic_market_weight_shadow_context": {
            "status": market_weight_shadow.get("status"),
            "baseline_market_weight": market_weight_shadow.get("baseline_market_weight"),
            "proposed_market_weight": market_weight_shadow.get("proposed_market_weight"),
            "preblend_input_quality": market_weight_shadow.get("preblend_input_quality"),
        },
        "segment_context": {
            "confidence_grade": data_quality.get("confidence_grade"),
            "recent_xg_status": data_quality.get("recent_xg_status"),
            "lineup_status": data_quality.get("lineup_status"),
            "odds_status": data_quality.get("odds_status"),
            "market_aligned": data_quality.get("model_market_direction_aligned"),
            "publication_status": data_quality.get("publication_status"),
        },
        "market_blend_applied": market_present,
        "top_score_hit": bool(top_scores and top_scores[0] == score),
        "top5_score_hit": score in top_scores[:5],
        "predicted_xg": prediction.get("expected_goals"),
    }


def completed_match_record(
    item: dict,
    statistics_payload: dict,
    events_payload: dict,
    snapshot: dict | None,
    snapshot_path: str | None,
    timezone_name: str,
    stage_snapshots: dict[str, dict] | None = None,
    detail_fetch_status: dict | None = None,
) -> dict | None:
    fixture = item.get("fixture") or {}
    status = (fixture.get("status") or {}).get("short")
    goals = item.get("goals") or {}
    if status not in COMPLETED_STATUSES or goals.get("home") is None or goals.get("away") is None:
        return None
    home = str((item.get("teams") or {}).get("home", {}).get("name") or "")
    away = str((item.get("teams") or {}).get("away", {}).get("name") or "")
    home_goals, away_goals = int(goals["home"]), int(goals["away"])
    stats = statistics_by_team(statistics_payload)
    cards = red_cards_by_team(events_payload)
    home_stats, away_stats = stats.get(home, {}), stats.get(away, {})
    kickoff = str(fixture.get("date") or "")
    local_date = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).astimezone(ZoneInfo(timezone_name)).date().isoformat()
    stage_evaluations = {
        stage: {
            **evaluate_snapshot(candidate.get("snapshot"), home_goals, away_goals),
            "snapshot_path": candidate.get("path"),
        }
        for stage, candidate in (stage_snapshots or {}).items()
    }
    return {
        "fixture_id": int(fixture.get("id")),
        "kickoff": kickoff,
        "local_date": local_date,
        "status": status,
        "home": home,
        "away": away,
        "home_goals": home_goals,
        "away_goals": away_goals,
        "home_xg": as_float(home_stats.get("expected_goals")),
        "away_xg": as_float(away_stats.get("expected_goals")),
        "home_red_cards": cards.get(home, int(as_float(home_stats.get("Red Cards")) or 0)),
        "away_red_cards": cards.get(away, int(as_float(away_stats.get("Red Cards")) or 0)),
        "snapshot_path": snapshot_path,
        "evaluation": evaluate_snapshot(snapshot, home_goals, away_goals),
        "stage_evaluations": stage_evaluations,
        "detail_fetch_status": detail_fetch_status or {"statistics": "loaded", "events": "loaded", "errors": []},
        "source": "API-Football",
    }


def family_summary(matches: list[dict], family: str) -> dict:
    rows = [match for match in matches if (match.get("evaluation") or {}).get(family)]
    if not rows:
        return {"matches": 0}
    metrics = [(row["evaluation"][family], row["evaluation"]["actual_outcome"]) for row in rows]
    home_bucket = [(metric, outcome) for metric, outcome in metrics if 0.50 <= metric["probabilities"]["home_win"] < 0.60]
    calibration = []
    for low in range(30, 100, 10):
        high = low + 10
        bucket = [
            (metric, outcome)
            for metric, outcome in metrics
            if low / 100 <= max(metric["probabilities"].values()) < high / 100
        ]
        if bucket:
            calibration.append(
                {
                    "bucket": f"{low}-{high}%",
                    "matches": len(bucket),
                    "avg_confidence": round(
                        sum(max(metric["probabilities"].values()) for metric, _ in bucket) / len(bucket),
                        4,
                    ),
                    "hit_rate": round(sum(metric["accuracy"] for metric, _ in bucket) / len(bucket), 4),
                }
            )
    return {
        "matches": len(rows),
        "accuracy": round(sum(metric["accuracy"] for metric, _ in metrics) / len(rows), 4),
        "log_loss": round(sum(metric["log_loss"] for metric, _ in metrics) / len(rows), 4),
        "brier": round(sum(metric["brier"] for metric, _ in metrics) / len(rows), 4),
        "favorite_calibration": calibration,
        "home_favorite_50_60": {
            "matches": len(home_bucket),
            "draws": sum(outcome == "draw" for _, outcome in home_bucket),
            "draw_rate": round(sum(outcome == "draw" for _, outcome in home_bucket) / len(home_bucket), 4) if home_bucket else None,
            "avg_home_probability": round(sum(metric["probabilities"]["home_win"] for metric, _ in home_bucket) / len(home_bucket), 4) if home_bucket else None,
        },
    }


def stage_summary(matches: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for match in matches:
        for stage, evaluation in (match.get("stage_evaluations") or {}).items():
            if evaluation.get("status") == "evaluated" and not evaluation.get("excluded_from_backtest"):
                grouped[stage].append({"evaluation": evaluation})
    return {
        stage: {
            "matches": len(rows),
            "calibrated": family_summary(rows, "calibrated"),
            "blended": family_summary(rows, "blended"),
            "dynamic_market_weight_shadow": family_summary(rows, "dynamic_market_weight_shadow"),
        }
        for stage, rows in sorted(grouped.items(), key=lambda item: STAGE_PRIORITY.get(item[0], 0))
    }


def quality_summary(matches: list[dict], field: str) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for match in matches:
        evaluation = match.get("evaluation") or {}
        value = (evaluation.get("segment_context") or {}).get(field)
        grouped[str(value) if value is not None else "unknown"].append(match)
    return {
        value: {
            "matches": len(rows),
            "calibrated": family_summary(rows, "calibrated"),
            "blended": family_summary(rows, "blended"),
        }
        for value, rows in sorted(grouped.items())
    }


def evaluation_summary(matches: list[dict], monitor_min_sample: int, tuning_min_sample: int) -> dict:
    all_evaluated = [row for row in matches if (row.get("evaluation") or {}).get("status") == "evaluated"]
    excluded = [row for row in all_evaluated if (row.get("evaluation") or {}).get("excluded_from_backtest")]
    excluded_reason_counts: dict[str, int] = defaultdict(int)
    for row in excluded:
        reason = (row.get("evaluation") or {}).get("exclusion_reason") or "unknown"
        excluded_reason_counts[str(reason)] += 1
    evaluated = [row for row in all_evaluated if not (row.get("evaluation") or {}).get("excluded_from_backtest")]
    n = len(evaluated)
    if n < monitor_min_sample:
        sample_status = "insufficient_monitor_only"
    elif n < tuning_min_sample:
        sample_status = "monitor_only"
    else:
        sample_status = "eligible_for_tuning_review"
    return {
        "evaluated_matches": n,
        "excluded_count": len(excluded),
        "excluded_reason_counts": dict(sorted(excluded_reason_counts.items())),
        "sample_status": sample_status,
        "monitor_min_sample": monitor_min_sample,
        "tuning_min_sample": tuning_min_sample,
        "auto_tuning_enabled": False,
        "calibrated": family_summary(evaluated, "calibrated"),
        "blended": family_summary(evaluated, "blended"),
        "dynamic_market_weight_shadow": family_summary(evaluated, "dynamic_market_weight_shadow"),
        "by_stage": stage_summary(evaluated),
        "by_recent_xg_status": quality_summary(evaluated, "recent_xg_status"),
        "by_lineup_status": quality_summary(evaluated, "lineup_status"),
        "by_odds_status": quality_summary(evaluated, "odds_status"),
        "by_market_alignment": quality_summary(evaluated, "market_aligned"),
        "top_score_hit_rate": round(sum(row["evaluation"]["top_score_hit"] for row in evaluated) / n, 4) if n else None,
        "top5_score_hit_rate": round(sum(row["evaluation"]["top5_score_hit"] for row in evaluated) / n, 4) if n else None,
    }


def build_recent_xg(matches: list[dict], rolling_window: int) -> dict:
    samples: dict[str, list[tuple[str, float, float, int]]] = defaultdict(list)
    for row in matches:
        if row.get("home_xg") is None or row.get("away_xg") is None:
            continue
        fixture_id = int(row["fixture_id"])
        kickoff = str(row["kickoff"])
        samples[row["home"]].append((kickoff, float(row["home_xg"]), float(row["away_xg"]), fixture_id))
        samples[row["away"]].append((kickoff, float(row["away_xg"]), float(row["home_xg"]), fixture_id))
    teams = {}
    for team, rows in samples.items():
        selected = sorted(rows, key=lambda item: item[0])[-rolling_window:]
        teams[team] = {
            "recent_xg_for": round(sum(item[1] for item in selected) / len(selected), 4),
            "recent_xg_against": round(sum(item[2] for item in selected) / len(selected), 4),
            "recent_xg_matches": len(selected),
            "recent_xg_source": f"api-football:completed_fixture_xg:last_{len(selected)}",
            "fixture_ids": [item[3] for item in selected],
            "last_kickoff": selected[-1][0],
        }
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rolling_window": rolling_window,
        "source": "API-Football fixtures/statistics expected_goals",
        "teams": teams,
    }


def is_target_competition(item: dict, league_id: int, season: int) -> bool:
    league = item.get("league") or {}
    return str(league.get("id")) == str(league_id) and str(league.get("season")) == str(season)


def expected_fixture_ids_from_snapshots(root: Path, target_date: str) -> set[int]:
    """Scan prediction snapshots for the target date and return the set of
    expected API-Football fixture ids found in their metadata."""
    directory = root / target_date
    if not directory.exists():
        return set()
    expected: set[int] = set()
    for path in directory.rglob("*.json"):
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(snapshot, dict):
            continue
        fixture = snapshot.get("fixture") if isinstance(snapshot.get("fixture"), dict) else {}
        prediction = snapshot.get("prediction") if isinstance(snapshot.get("prediction"), dict) else {}
        workflow = prediction.get("workflow") if isinstance(prediction.get("workflow"), dict) else {}
        for source in (fixture, workflow):
            fid = source.get("api_football_fixture")
            if fid is not None:
                try:
                    expected.add(int(fid))
                    break
                except (TypeError, ValueError):
                    continue
    return expected


def refresh_xhs_player_data_after_completed_day(
    *,
    target_date: str,
    enabled: bool,
    all_completed: bool,
    target_fixtures: int,
    completed_fixtures: int,
    incomplete_fixtures: list[dict],
    previous_refreshes: dict,
    rank_file: Path,
    profiles_file: Path,
    cache_hours: float,
    gate_audit: dict | None = None,
) -> dict:
    if not enabled:
        return {"status": "disabled", "applied": False}
    if target_fixtures <= 0:
        return {"status": "skipped_no_target_fixtures", "applied": False, "target_date": target_date}
    if not all_completed:
        return {
            "status": "skipped_waiting_for_completed_day",
            "applied": False,
            "target_date": target_date,
            "target_fixtures": target_fixtures,
            "completed_fixtures": completed_fixtures,
            "incomplete_fixtures": incomplete_fixtures,
            "gate_audit": gate_audit,
        }

    previous = previous_refreshes.get(target_date) if isinstance(previous_refreshes, dict) else None
    if isinstance(previous, dict) and previous.get("status") in {"refreshed", "fresh_cache"} and previous.get("applied"):
        return {
            "status": "skipped_already_refreshed_for_date",
            "applied": False,
            "target_date": target_date,
            "previous_status": previous.get("status"),
            "previous_updated_at": previous.get("updated_at") or previous.get("fetched_at"),
        }

    postmatch_meta = {
        "target_date": target_date,
        "trigger": xhs_player_data.POSTMATCH_REFRESH_TRIGGER,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "applied": True,
    }
    result = xhs_player_data.refresh_player_data(
        rank_file, profiles_file,
        cache_hours=cache_hours, force=True,
        postmatch_meta=postmatch_meta,
    )
    result.update(
        {
            "target_date": target_date,
            "trigger": xhs_player_data.POSTMATCH_REFRESH_TRIGGER,
            "target_fixtures": target_fixtures,
            "completed_fixtures": completed_fixtures,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "gate_audit": gate_audit,
        }
    )
    return result


def collect_date(
    *,
    target_date: str,
    timezone_name: str,
    api_key: str,
    cache_hours: float,
    snapshot_root: Path,
    ledger_path: Path,
    recent_xg_path: Path,
    rolling_window: int,
    monitor_min_sample: int,
    tuning_min_sample: int,
    league_id: int = 1,
    season: int = 2026,
    refresh_xhs_players: bool = True,
    xhs_rank_file: Path = DEFAULT_XHS_RANK_FILE,
    xhs_player_profiles_file: Path = DEFAULT_XHS_PLAYER_PROFILES_FILE,
    xhs_player_cache_hours: float = 24.0,
) -> dict:
    fixtures = predictor.api_football_get("fixtures", api_key, {"date": target_date, "timezone": timezone_name}, cache_hours)
    existing = {}
    existing_payload = {}
    previous_refreshes = {}
    if ledger_path.exists():
        try:
            existing_payload = json.loads(ledger_path.read_text(encoding="utf-8-sig"))
            existing = {int(row["fixture_id"]): row for row in existing_payload.get("matches") or []}
            previous_refreshes = existing_payload.get("xhs_player_refreshes") or {}
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            existing = {}
            existing_payload = {}
            previous_refreshes = {}
    collected = 0
    target_items = [item for item in fixtures.get("response") or [] if is_target_competition(item, league_id, season)]
    incomplete_fixtures = []
    for item in target_items:
        fixture = item.get("fixture") or {}
        status = (fixture.get("status") or {}).get("short")
        if status not in COMPLETED_STATUSES:
            teams = item.get("teams") or {}
            incomplete_fixtures.append(
                {
                    "fixture_id": fixture.get("id"),
                    "status": status,
                    "home": (teams.get("home") or {}).get("name"),
                    "away": (teams.get("away") or {}).get("name"),
                }
            )
            continue
        fixture_id = int(fixture["id"])
        teams = item.get("teams") or {}
        home = str((teams.get("home") or {}).get("name") or "")
        away = str((teams.get("away") or {}).get("name") or "")
        kickoff = str(fixture.get("date") or "")
        local_date = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).astimezone(ZoneInfo(timezone_name)).date().isoformat()
        stage_snapshots = select_snapshots_by_stage(snapshot_root, local_date, fixture_id, home, away, kickoff)
        if stage_snapshots:
            selected_stage = max(stage_snapshots, key=lambda stage: STAGE_PRIORITY.get(stage, 0))
            snapshot = stage_snapshots[selected_stage]["snapshot"]
            snapshot_path = stage_snapshots[selected_stage]["path"]
        else:
            snapshot, snapshot_path = None, None
        detail_fetch_status = {"statistics": "loaded", "events": "loaded", "errors": []}
        try:
            stats = predictor.api_football_get("fixtures/statistics", api_key, {"fixture": str(fixture_id)}, cache_hours)
        except Exception as exc:
            stats = {"response": []}
            detail_fetch_status["statistics"] = "failed"
            detail_fetch_status["errors"].append(
                {
                    "endpoint": "fixtures/statistics",
                    "fixture_id": fixture_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(f"Warning: API-Football statistics fetch failed for fixture {fixture_id}: {exc}", file=sys.stderr)
        try:
            events = predictor.api_football_get("fixtures/events", api_key, {"fixture": str(fixture_id)}, cache_hours)
        except Exception as exc:
            events = {"response": []}
            detail_fetch_status["events"] = "failed"
            detail_fetch_status["errors"].append(
                {
                    "endpoint": "fixtures/events",
                    "fixture_id": fixture_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(f"Warning: API-Football events fetch failed for fixture {fixture_id}: {exc}", file=sys.stderr)
        record = completed_match_record(
            item,
            stats,
            events,
            snapshot,
            snapshot_path,
            timezone_name,
            stage_snapshots=stage_snapshots,
            detail_fetch_status=detail_fetch_status,
        )
        if record:
            existing[fixture_id] = record
            collected += 1
    matches = sorted(existing.values(), key=lambda row: (str(row.get("kickoff")), int(row.get("fixture_id", 0))))
    target_fixtures = len(target_items)
    completed_fixtures = target_fixtures - len(incomplete_fixtures)

    # Conservative guard: compare returned fixture ids against expected
    # ids from prediction snapshots so a partial provider response cannot
    # trigger XHS refresh early.
    expected_ids = expected_fixture_ids_from_snapshots(snapshot_root, target_date)
    returned_ids = {
        int((item.get("fixture") or {}).get("id"))
        for item in target_items
        if (item.get("fixture") or {}).get("id") is not None
    }
    missing_expected = expected_ids - returned_ids
    gate_audit: dict = {}
    if missing_expected:
        all_completed_safe = False
        gate_audit = {
            "status": "incomplete",
            "reason": "expected_fixtures_missing_from_provider_response",
            "missing_expected_fixture_ids": sorted(missing_expected),
            "expected_count": len(expected_ids),
            "returned_count": len(returned_ids),
        }
    elif not expected_ids:
        all_completed_safe = False
        gate_audit = {
            "status": "unverified",
            "reason": "no_expected_fixture_list_from_prediction_snapshots",
            "all_completed_from_provider": target_fixtures > 0 and not incomplete_fixtures,
        }
    else:
        all_completed_safe = target_fixtures > 0 and not incomplete_fixtures
        gate_audit = {
            "status": "verified",
            "expected_count": len(expected_ids),
            "returned_count": len(returned_ids),
            "all_ids_present": True,
        }

    xhs_player_refresh = refresh_xhs_player_data_after_completed_day(
        target_date=target_date,
        enabled=refresh_xhs_players,
        all_completed=all_completed_safe,
        target_fixtures=target_fixtures,
        completed_fixtures=completed_fixtures,
        incomplete_fixtures=incomplete_fixtures,
        previous_refreshes=previous_refreshes,
        rank_file=xhs_rank_file,
        profiles_file=xhs_player_profiles_file,
        cache_hours=xhs_player_cache_hours,
        gate_audit=gate_audit,
    )
    xhs_player_refreshes = dict(previous_refreshes) if isinstance(previous_refreshes, dict) else {}
    if xhs_player_refresh.get("status") in {"refreshed", "fresh_cache", "degraded_stale_cache", "failed"}:
        xhs_player_refreshes[target_date] = xhs_player_refresh
    ledger = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "API-Football",
        "matches": matches,
        "summary": evaluation_summary(matches, monitor_min_sample, tuning_min_sample),
        "xhs_player_refresh": xhs_player_refresh,
        "xhs_player_refreshes": xhs_player_refreshes,
    }
    atomic_write_json(ledger_path, ledger)
    recent_xg = build_recent_xg(matches, rolling_window)
    atomic_write_json(recent_xg_path, recent_xg)
    return {
        "date": target_date,
        "completed_matches_collected": collected,
        "ledger_matches": len(matches),
        "evaluated_matches": ledger["summary"]["evaluated_matches"],
        "sample_status": ledger["summary"]["sample_status"],
        "ledger": str(ledger_path.resolve()),
        "recent_xg": str(recent_xg_path.resolve()),
        "recent_xg_teams": len(recent_xg["teams"]),
        "xhs_player_refresh": xhs_player_refresh,
    }


def main() -> None:
    if hasattr(__import__("sys").stdout, "reconfigure"):
        __import__("sys").stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    if not args.api_football_key:
        raise SystemExit("API_FOOTBALL_KEY is required")
    result = collect_date(
        target_date=args.date,
        timezone_name=args.timezone,
        api_key=args.api_football_key,
        cache_hours=args.cache_hours,
        snapshot_root=Path(args.snapshot_root),
        ledger_path=Path(args.ledger),
        recent_xg_path=Path(args.recent_xg_out),
        rolling_window=max(1, args.rolling_window),
        monitor_min_sample=max(1, args.monitor_min_sample),
        tuning_min_sample=max(args.monitor_min_sample, args.tuning_min_sample),
        league_id=args.league_id,
        season=args.season,
        refresh_xhs_players=not args.skip_xhs_player_refresh,
        xhs_rank_file=Path(args.xhs_rank_file),
        xhs_player_profiles_file=Path(args.xhs_player_profiles_file),
        xhs_player_cache_hours=args.xhs_player_cache_hours,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
