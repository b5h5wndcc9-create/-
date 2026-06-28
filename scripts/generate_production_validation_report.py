#!/usr/bin/env python3
"""Read-only production validation report for completed World Cup fixtures."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from audit_snapshot_coverage import (
        BEST_STAGE_PRIORITY,
        DEFAULT_REPORT_ROOT,
        DEFAULT_SNAPSHOT_ROOT,
        ROOT,
        default_run_id,
        fixture_keys,
        git_metadata,
        input_hashes,
        load_json,
        load_snapshots,
        normalize_team,
        utc_now,
    )
except ImportError:  # pragma: no cover - used when imported as scripts.*
    from scripts.audit_snapshot_coverage import (
        BEST_STAGE_PRIORITY,
        DEFAULT_REPORT_ROOT,
        DEFAULT_SNAPSHOT_ROOT,
        ROOT,
        default_run_id,
        fixture_keys,
        git_metadata,
        input_hashes,
        load_json,
        load_snapshots,
        normalize_team,
        utc_now,
    )

DEFAULT_POSTMATCH = ROOT / "scripts" / "api_football_postmatch.latest.json"
DEFAULT_BACKTEST = ROOT / "scripts" / "backtest_production_snapshots.json"
GROUPS = ("external_verified", "external_legacy_unverified", "excluded_or_invalid", "missing_snapshot")
OUTCOMES = ("home_win", "draw", "away_win")


def result_keys(match: dict[str, Any]) -> set[str]:
    if match.get("fixture_id") not in (None, ""):
        return {f"api:{match['fixture_id']}"}
    fixture = {
        "local_date": match.get("local_date") or str(match.get("kickoff", ""))[:10],
        "home": match.get("home"),
        "away": match.get("away"),
    }
    return fixture_keys(fixture)


def completed_matches(postmatch_path: Path) -> list[dict[str, Any]]:
    try:
        data = load_json(postmatch_path)
    except (OSError, json.JSONDecodeError):
        return []
    matches = data.get("matches", []) if isinstance(data, dict) else []
    return [
        m for m in matches
        if m.get("home_goals") is not None and m.get("away_goals") is not None and str(m.get("status", "")).upper() in {"FT", "AET", "PEN", "COMPLETED"}
    ]


def outcome(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "home_win"
    if home_goals < away_goals:
        return "away_win"
    return "draw"


def probability_map(prediction: dict[str, Any]) -> dict[str, float] | None:
    for key in ("probabilities_float", "blended_probabilities_float", "calibrated_probabilities_float"):
        probs = prediction.get(key)
        if isinstance(probs, dict) and all(k in probs for k in OUTCOMES):
            return {k: float(probs[k]) for k in OUTCOMES}
    return None


def expected_goals(prediction: dict[str, Any]) -> tuple[float | None, float | None]:
    eg = prediction.get("expected_goals") or {}
    try:
        return float(eg.get("home")), float(eg.get("away"))
    except (TypeError, ValueError):
        return None, None


def top_score(prediction: dict[str, Any]) -> str | None:
    scores = prediction.get("top_scores") or []
    if scores and isinstance(scores[0], dict):
        return scores[0].get("score")
    primary = (prediction.get("score_recommendation") or {}).get("primary_score") or {}
    return primary.get("score")


def classify_record(record: dict[str, Any] | None) -> str:
    if record is None:
        return "missing_snapshot"
    if record["status"] != "valid":
        return "excluded_or_invalid"
    if record["schema_version"] == 2:
        return "external_verified"
    if record["schema_version"] == 1:
        return "external_legacy_unverified"
    return "excluded_or_invalid"


def best_record(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not records:
        return None
    valid = [r for r in records if r["status"] == "valid"]
    if valid:
        for stage in BEST_STAGE_PRIORITY:
            stage_records = [r for r in valid if r.get("stage") == stage]
            if stage_records:
                return max(stage_records, key=lambda r: str(r.get("generated_at") or ""))
    return max(records, key=lambda r: str(r.get("generated_at") or ""))


def snapshot_index(snapshot_root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_path: dict[str, dict[str, Any]] = {}
    for record in load_snapshots(snapshot_root):
        by_path[str(Path(record["path"]).resolve())] = record
        for key in record["keys"] or {record["fixture_id"]}:
            by_key[key].append(record)
    return by_key, by_path


def score_row(match: dict[str, Any], record: dict[str, Any] | None) -> dict[str, Any]:
    group = classify_record(record)
    home_goals = int(match["home_goals"])
    away_goals = int(match["away_goals"])
    actual = outcome(home_goals, away_goals)
    row = {
        "fixture_id": str(match.get("fixture_id") or ""),
        "home_team": match.get("home"),
        "away_team": match.get("away"),
        "actual_score": f"{home_goals}-{away_goals}",
        "actual_outcome": actual,
        "validation_scope": group,
        "snapshot_path": None if record is None else record["path"],
        "stage": None if record is None else record.get("stage"),
        "schema_version": None if record is None else record.get("schema_version"),
    }
    if record is None or group in {"excluded_or_invalid", "missing_snapshot"}:
        return row
    prediction = record["payload"].get("prediction") or {}
    probs = probability_map(prediction)
    home_lambda, away_lambda = expected_goals(prediction)
    if probs:
        predicted = max(probs, key=probs.get)
        row.update({
            "probabilities": probs,
            "predicted_outcome": predicted,
            "correct": predicted == actual,
            "log_loss": -math.log(max(probs[actual], 1e-12)),
            "brier": sum((probs[k] - (1.0 if k == actual else 0.0)) ** 2 for k in OUTCOMES),
        })
    row.update({
        "predicted_home_lambda": home_lambda,
        "predicted_away_lambda": away_lambda,
        "home_lambda_error": None if home_lambda is None else home_lambda - home_goals,
        "away_lambda_error": None if away_lambda is None else away_lambda - away_goals,
        "total_goals_error": None if home_lambda is None or away_lambda is None else home_lambda + away_lambda - home_goals - away_goals,
        "top_score": top_score(prediction),
    })
    return row


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if "probabilities" in r]
    actual_counts = Counter(r["actual_outcome"] for r in rows)
    score_counts = Counter(r["actual_score"] for r in rows)
    top_score_counts = Counter(r.get("top_score") for r in scored if r.get("top_score"))
    return {
        "fixture_count": len(rows),
        "accuracy": mean([1.0 if r.get("correct") else 0.0 for r in scored]),
        "log_loss": mean([r["log_loss"] for r in scored if "log_loss" in r]),
        "brier": mean([r["brier"] for r in scored if "brier" in r]),
        "predicted_probability_mean": {
            k: mean([r["probabilities"][k] for r in scored if "probabilities" in r]) for k in OUTCOMES
        },
        "actual_outcome_rate": {
            k: mean([1.0 if r["actual_outcome"] == k else 0.0 for r in rows]) for k in OUTCOMES
        },
        "total_goals_prediction_bias": mean([r["total_goals_error"] for r in scored if r.get("total_goals_error") is not None]),
        "home_lambda_bias": mean([r["home_lambda_error"] for r in scored if r.get("home_lambda_error") is not None]),
        "away_lambda_bias": mean([r["away_lambda_error"] for r in scored if r.get("away_lambda_error") is not None]),
        "most_common_predicted_scores": dict(top_score_counts.most_common(5)),
        "actual_score_distribution": dict(score_counts.most_common()),
        "actual_outcome_counts": dict(actual_counts),
    }


def build_stage_comparison(matches: list[dict[str, Any]], by_key: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    per_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fixture_count = 0
    for match in matches:
        records = {r["path"]: r for key in result_keys(match) for r in by_key.get(key, [])}.values()
        valid_v2 = [r for r in records if r["schema_version"] == 2 and r["status"] == "valid"]
        stage_records = {}
        for stage in BEST_STAGE_PRIORITY:
            candidates = [r for r in valid_v2 if r.get("stage") == stage]
            if candidates:
                stage_records[stage] = max(candidates, key=lambda r: str(r.get("generated_at") or ""))
        if len(stage_records) < 2:
            continue
        fixture_count += 1
        for stage, record in stage_records.items():
            per_stage[stage].append(score_row(match, record))
    return {
        "fixture_count": fixture_count,
        "stages": {stage: summarize(rows) for stage, rows in sorted(per_stage.items())},
    }


def build_validation_report(snapshot_root: Path, postmatch_path: Path, backtest_path: Path) -> dict[str, Any]:
    matches = completed_matches(postmatch_path)
    by_key, by_path = snapshot_index(snapshot_root)
    grouped: dict[str, list[dict[str, Any]]] = {group: [] for group in GROUPS}
    rows = []
    for match in matches:
        records = {r["path"]: r for key in result_keys(match) for r in by_key.get(key, [])}
        snapshot_path = match.get("snapshot_path")
        if snapshot_path and str(Path(snapshot_path).resolve()) in by_path:
            records.setdefault(by_path[str(Path(snapshot_path).resolve())]["path"], by_path[str(Path(snapshot_path).resolve())])
        record = best_record(list(records.values()))
        row = score_row(match, record)
        grouped[row["validation_scope"]].append(row)
        rows.append(row)
    return {
        "schema_version": "production_validation_v1",
        "generated_at": utc_now(),
        "groups": {group: summarize(grouped[group]) for group in GROUPS},
        "stage_comparison": build_stage_comparison(matches, by_key),
        "fixtures": rows,
        "source_counts": {
            "completed_postmatch_fixtures": len(matches),
            "backtest_file_present": backtest_path.exists(),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    source_counts = report.get("source_counts", {})
    stage_comparison = report.get("stage_comparison", {})
    lines = [
        "# Production Validation Report",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- completed_postmatch_fixtures: {source_counts.get('completed_postmatch_fixtures', 0)}",
        f"- stage_comparison_fixture_count: {stage_comparison.get('fixture_count', 0)}",
        "",
        "| Group | Fixtures | Accuracy | Log Loss | Brier | Total Goal Bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, summary in report["groups"].items():
        lines.append(
            f"| {group} | {summary['fixture_count']} | {summary['accuracy']} | "
            f"{summary['log_loss']} | {summary['brier']} | {summary['total_goals_prediction_bias']} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], report_root: Path, run_id: str, pretty: bool) -> tuple[Path, Path]:
    report_root.mkdir(parents=True, exist_ok=True)
    json_path = report_root / f"production_validation_v1.{run_id}.json"
    md_path = report_root / f"production_validation_v1.{run_id}.md"
    if json_path.exists() or md_path.exists():
        raise FileExistsError(f"run_id already exists: {run_id}")
    report["run_id"] = run_id
    report["git"] = git_metadata()
    indent = 2 if pretty else None
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=indent, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOT_ROOT)
    parser.add_argument("--postmatch", type=Path, default=DEFAULT_POSTMATCH)
    parser.add_argument("--backtest", type=Path, default=DEFAULT_BACKTEST)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id or default_run_id("production_validation")
    report = build_validation_report(args.snapshot_root, args.postmatch, args.backtest)
    report["inputs"] = {
        "snapshot_root": str(args.snapshot_root),
        "postmatch": str(args.postmatch),
        "backtest": str(args.backtest),
        "hashes": input_hashes([args.snapshot_root, args.postmatch, args.backtest]),
    }
    json_path, md_path = write_report(report, args.report_root, run_id, args.pretty)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "groups": report["groups"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
