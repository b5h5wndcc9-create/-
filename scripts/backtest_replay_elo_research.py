#!/usr/bin/env python3
"""Read-only research backtest for replay_elo_v1.

This script reads historical replay JSON records only. It does not import the
production predictor, write snapshots, tune parameters, or update configs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODEL_ELO_ONLY = "replay_elo_v1"
MODEL_EXTRA_CONSERVATIVE = "replay_elo_v1_extra_channel_conservative"
MODEL_EXTRA_STRONG = "replay_elo_v1_extra_channel_strong"

EXTRA_ELO_CHANNELS = {
    MODEL_ELO_ONLY: {"diff_multiplier": 1.0, "production_candidate": False},
    MODEL_EXTRA_CONSERVATIVE: {"diff_multiplier": 1.15, "production_candidate": False},
    MODEL_EXTRA_STRONG: {"diff_multiplier": 1.45, "production_candidate": False},
}

MIN_BOOTSTRAP_SAMPLE = 100
BOOTSTRAP_ROUNDS = 500


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research-only replay Elo backtest.")
    parser.add_argument("--normalized-dir", type=Path, default=Path("data/historical_replay/normalized"))
    parser.add_argument("--reports-output", type=Path, default=Path("data/historical_replay/reports"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args(argv)


def run_research(args: argparse.Namespace) -> dict[str, Any]:
    records, exclusions = load_candidate_records(args.normalized_dir)
    folds = build_walk_forward_folds(records)
    predictions: list[dict[str, Any]] = []
    for fold in folds:
        for model_name, config in EXTRA_ELO_CHANNELS.items():
            probabilities = predict_probabilities(
                fold["record"],
                fold["training_records"],
                diff_multiplier=float(config["diff_multiplier"]),
            )
            actual = actual_outcome(fold["record"])
            predictions.append(
                {
                    "record_id": fold["record"]["record_id"],
                    "kickoff_at": fold["record"]["kickoff_at"],
                    "competition_type": fold["record"].get("competition_type"),
                    "model": model_name,
                    "probabilities": probabilities,
                    "actual_outcome": actual,
                    "log_loss": log_loss(probabilities, actual),
                    "brier": brier_score(probabilities, actual),
                    "hit": predicted_outcome(probabilities) == actual,
                    "training_count": len(fold["training_records"]),
                    "train_max_kickoff_at": fold["train_max_kickoff_at"],
                }
            )

    by_model = {name: summarize_predictions([row for row in predictions if row["model"] == name]) for name in EXTRA_ELO_CHANNELS}
    baseline = by_model[MODEL_ELO_ONLY]
    deltas = {
        name: {
            "log_loss_delta_vs_replay_elo_v1": summary["log_loss"] - baseline["log_loss"],
            "brier_delta_vs_replay_elo_v1": summary["brier"] - baseline["brier"],
            "accuracy_delta_vs_replay_elo_v1": summary["accuracy"] - baseline["accuracy"],
        }
        for name, summary in by_model.items()
        if name != MODEL_ELO_ONLY
    }
    report = {
        "schema_version": 1,
        "created_at": now_iso(),
        "run_id": args.run_id or f"replay_elo_research_{safe_now()}",
        "research_only": True,
        "production_prediction_modified": False,
        "snapshot_modified": False,
        "tuning_performed": False,
        "feature_profile_required": "replay_elo_only",
        "candidate_pool": cohort_summary(records),
        "excluded_records": exclusions,
        "input_file_hashes": input_file_hashes(records),
        "candidate_pool_fingerprint_sha256": fingerprint_records(records),
        "walk_forward": {
            "fold_count": len(folds),
            "strict_train_before_eval": True,
            "first_eval_kickoff_at": folds[0]["record"]["kickoff_at"] if folds else None,
            "last_eval_kickoff_at": folds[-1]["record"]["kickoff_at"] if folds else None,
        },
        "models": EXTRA_ELO_CHANNELS,
        "metrics": {
            "by_model": by_model,
            "delta_vs_replay_elo_v1": deltas,
            "bootstrap": bootstrap_summary(predictions),
        },
        "predictions": predictions,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
    }
    write_report(args.reports_output, report, pretty=args.pretty)
    return report


def load_candidate_records(normalized_dir: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for path in sorted(normalized_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8-sig"))
        reason = exclusion_reason(record)
        if reason:
            exclusions[reason] += 1
            continue
        record["_source_path"] = str(path.resolve())
        record["_source_sha256"] = sha256_file(path)
        records.append(record)
    return sorted(records, key=lambda row: (row["kickoff_at"], row["record_id"])), dict(sorted(exclusions.items()))


def exclusion_reason(record: dict[str, Any]) -> str | None:
    if record.get("feature_profile") != "replay_elo_only":
        return "not_replay_elo_only"
    if record.get("tier") != "tier_a":
        return "not_tier_a"
    if record.get("validation_scope") != "historical":
        return "not_historical_scope"
    if record.get("inclusion_status") != "included_probability":
        return "not_included_probability"
    if record.get("eligible_for_probability_scoring") is not True:
        return "not_probability_scoring_eligible"
    if record.get("eligible_for_probability_training") is not True:
        return "not_probability_training_eligible"
    if record.get("quarantine_reasons"):
        return "quarantined"
    if record.get("current_world_cup") is True:
        return "current_world_cup_excluded"
    if str(record.get("competition") or "").casefold() == "friendly":
        return "friendly_excluded"
    if "elo" not in record.get("pre_match_features", {}):
        return "missing_replay_elo"
    return None


def build_walk_forward_folds(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    folds = []
    for index, record in enumerate(records):
        training = [prior for prior in records[:index] if prior["kickoff_at"] < record["kickoff_at"]]
        if not training:
            continue
        folds.append(
            {
                "record": record,
                "training_records": training,
                "train_max_kickoff_at": max(row["kickoff_at"] for row in training),
            }
        )
    return folds


def predict_probabilities(record: dict[str, Any], training_records: list[dict[str, Any]], *, diff_multiplier: float = 1.0) -> dict[str, float]:
    elo = record["pre_match_features"]["elo"]["value"]
    diff = (float(elo["home_elo_pre_match"]) - float(elo["away_elo_pre_match"])) * diff_multiplier
    home_no_draw = 1.0 / (1.0 + 10 ** (-diff / 400.0))
    draw_rate = prior_draw_rate(training_records)
    home = (1.0 - draw_rate) * home_no_draw
    away = (1.0 - draw_rate) * (1.0 - home_no_draw)
    probs = {"home": home, "draw": draw_rate, "away": away}
    total = sum(probs.values())
    return {key: max(1e-12, value / total) for key, value in probs.items()}


def prior_draw_rate(training_records: list[dict[str, Any]]) -> float:
    if not training_records:
        return 0.27
    draws = sum(1 for row in training_records if actual_outcome(row) == "draw")
    return min(0.45, max(0.15, draws / len(training_records)))


def actual_outcome(record: dict[str, Any]) -> str:
    labels = record.get("postmatch_labels", {})
    home = int(labels["home_goals"])
    away = int(labels["away_goals"])
    if home > away:
        return "home"
    if home < away:
        return "away"
    return "draw"


def predicted_outcome(probabilities: dict[str, float]) -> str:
    return max(probabilities.items(), key=lambda item: item[1])[0]


def log_loss(probabilities: dict[str, float], actual: str) -> float:
    return -math.log(max(1e-12, probabilities[actual]))


def brier_score(probabilities: dict[str, float], actual: str) -> float:
    return sum((probabilities[key] - (1.0 if key == actual else 0.0)) ** 2 for key in ("home", "draw", "away"))


def summarize_predictions(rows: list[dict[str, Any]], *, include_by_competition: bool = True) -> dict[str, Any]:
    if not rows:
        return empty_summary()
    summary = {
        "count": len(rows),
        "log_loss": mean(row["log_loss"] for row in rows),
        "brier": mean(row["brier"] for row in rows),
        "accuracy": mean(1.0 if row["hit"] else 0.0 for row in rows),
        "calibration_buckets": calibration_buckets(rows),
    }
    if include_by_competition:
        summary["by_competition_type"] = {
            key: summarize_predictions(group, include_by_competition=False)
            for key, group in sorted(group_by(rows, "competition_type").items())
        }
    return summary


def empty_summary() -> dict[str, Any]:
    return {"count": 0, "log_loss": None, "brier": None, "accuracy": None, "calibration_buckets": [], "by_competition_type": {}}


def calibration_buckets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        confidence = max(row["probabilities"].values())
        lower = int(confidence * 10) / 10
        key = f"{lower:.1f}-{lower + 0.1:.1f}"
        buckets[key].append(row)
    return [
        {
            "bucket": key,
            "count": len(group),
            "avg_confidence": mean(max(row["probabilities"].values()) for row in group),
            "hit_rate": mean(1.0 if row["hit"] else 0.0 for row in group),
        }
        for key, group in sorted(buckets.items())
    ]


def bootstrap_summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    by_model = group_by(predictions, "model")
    if not by_model or len(next(iter(by_model.values()))) < MIN_BOOTSTRAP_SAMPLE:
        return {"enabled": False, "reason": "sample_below_100"}
    rng = random.Random(20260624)
    output = {"enabled": True, "rounds": BOOTSTRAP_ROUNDS, "seed": 20260624, "by_model": {}}
    for model, rows in sorted(by_model.items()):
        log_losses = []
        briers = []
        for _ in range(BOOTSTRAP_ROUNDS):
            sample = [rows[rng.randrange(len(rows))] for _ in rows]
            log_losses.append(mean(row["log_loss"] for row in sample))
            briers.append(mean(row["brier"] for row in sample))
        output["by_model"][model] = {
            "log_loss_ci95": percentile_interval(log_losses),
            "brier_ci95": percentile_interval(briers),
        }
    return output


def cohort_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(records),
        "competition_type_counts": dict(sorted(Counter(row.get("competition_type") for row in records).items())),
        "source_namespace_counts": dict(sorted(Counter(row.get("source_namespace") for row in records).items())),
        "date_min": min((row["kickoff_at"] for row in records), default=None),
        "date_max": max((row["kickoff_at"] for row in records), default=None),
    }


def input_file_hashes(records: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [{"path": row["_source_path"], "sha256": row["_source_sha256"]} for row in records]


def fingerprint_records(records: list[dict[str, Any]]) -> str:
    payload = [{"record_id": row["record_id"], "sha256": row["_source_sha256"]} for row in records]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8")).hexdigest()


def write_report(reports_output: Path, report: dict[str, Any], *, pretty: bool) -> None:
    reports_output.mkdir(parents=True, exist_ok=True)
    json_path = reports_output / f"replay_elo_research_v1.{report['run_id']}.json"
    md_path = reports_output / f"replay_elo_research_v1.{report['run_id']}.md"
    if json_path.exists() or md_path.exists():
        raise SystemExit(f"Refusing to overwrite existing research report: {json_path}")
    report["report_paths"] = {"json": str(json_path.resolve()), "markdown": str(md_path.resolve())}
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2 if pretty else None, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    baseline = report["metrics"]["by_model"][MODEL_ELO_ONLY]
    lines = [
        "# Replay Elo Research v1",
        "",
        "Research only. Production prediction, frozen snapshots, tuning, and configs were not modified.",
        "",
        f"- Run ID: `{report['run_id']}`",
        f"- Candidate records: {report['candidate_pool']['count']}",
        f"- Walk-forward folds: {report['walk_forward']['fold_count']}",
        f"- Baseline Log Loss: {baseline['log_loss']:.6f}",
        f"- Baseline Brier: {baseline['brier']:.6f}",
        f"- Baseline Accuracy: {baseline['accuracy']:.6f}",
        "",
        "## Competition Types",
    ]
    for key, value in report["candidate_pool"]["competition_type_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Elo Extra Channel Delta"])
    for name, delta in report["metrics"]["delta_vs_replay_elo_v1"].items():
        lines.append(
            f"- {name}: log_loss_delta={delta['log_loss_delta_vs_replay_elo_v1']:.6f}, "
            f"brier_delta={delta['brier_delta_vs_replay_elo_v1']:.6f}, "
            f"accuracy_delta={delta['accuracy_delta_vs_replay_elo_v1']:.6f}"
        )
    return "\n".join(lines) + "\n"


def group_by(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key))].append(row)
    return groups


def mean(values: Any) -> float:
    rows = list(values)
    return sum(rows) / len(rows) if rows else float("nan")


def percentile_interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def git_dirty() -> bool:
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        return True


def main(argv: list[str] | None = None) -> dict[str, Any]:
    result = run_research(parse_args(argv))
    print(json.dumps({k: result[k] for k in ("run_id", "candidate_pool", "walk_forward", "metrics", "report_paths")}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
