"""Historical replay chronological split and audit helpers.

Phase 2 stays research-only: no predictor imports, no tuning, no snapshot IO.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

from historical_replay_contracts import normalize_pre_match_features, quarantine_reason_codes, validate_replay_record


SPLIT_SCHEMA_VERSION = 1
TRAIN_SPLIT = "historical_train"
VALIDATION_SPLIT = "historical_validation"
HOLDOUT_SPLIT = "historical_holdout"
SPLIT_NAMES = (TRAIN_SPLIT, VALIDATION_SPLIT, HOLDOUT_SPLIT)


def build_replay_splits(records: list[dict[str, Any]], config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or {}
    decisions = [_phase2_decision(record) for record in records]
    candidates = [item["record"] for item in decisions if item["included"]]
    sorted_candidates = sorted(candidates, key=_sort_key)
    warnings = _same_team_same_day_warnings(sorted_candidates)

    split_records = {name: [] for name in SPLIT_NAMES}
    reason = None
    if len(_kickoff_groups(sorted_candidates)) < 3:
        reason = "insufficient_sample"
    else:
        groups = _kickoff_groups(sorted_candidates)
        train_end, validation_end = _group_boundaries(len(groups), config)
        for index, group in enumerate(groups):
            split_name = TRAIN_SPLIT if index < train_end else VALIDATION_SPLIT if index < validation_end else HOLDOUT_SPLIT
            split_records[split_name].extend(_manifest_record(row) for row in group)

    return {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "split_policy": {
            "order_by": "kickoff_at_ascending",
            "group_by": "kickoff_at",
            "default_ratios": {"historical_train": 0.70, "historical_validation": 0.15, "historical_holdout": 0.15},
        },
        "status": "ok" if reason is None else reason,
        "exclusion_reason": reason,
        "candidate_pool_count": len(sorted_candidates),
        "excluded_count": len(records) - len(sorted_candidates),
        "splits": split_records,
        "split_counts": {name: len(split_records[name]) for name in SPLIT_NAMES},
        "excluded_records": [
            {
                "record_id": _record_id(item["record"]),
                "fixture_id": _fixture_id(item["record"]),
                "source_namespace": item["record"].get("source_namespace"),
                "kickoff_at": item["record"].get("kickoff_at"),
                "reasons": item["reasons"],
            }
            for item in decisions
            if not item["included"]
        ],
        "warnings": warnings,
        "integrity_errors": [],
    }


def validate_split_integrity(split_manifest: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    known = {_record_id(row): row for row in records}
    seen: dict[str, str] = {}
    split_times: dict[str, list[datetime]] = {name: [] for name in SPLIT_NAMES}
    kickoff_to_split: dict[str, str] = {}

    for split_name in SPLIT_NAMES:
        for item in split_manifest.get("splits", {}).get(split_name, []):
            record_id = item.get("record_id")
            if record_id not in known:
                errors.append(f"{split_name}:{record_id}:missing_record")
                continue
            if record_id in seen:
                errors.append(f"{record_id}:duplicate_in_{seen[record_id]}_and_{split_name}")
            seen[record_id] = split_name
            kickoff_at = item.get("kickoff_at")
            kickoff = _parse_aware_utc(kickoff_at)
            if kickoff is None:
                errors.append(f"{record_id}:kickoff_at_missing_timezone_or_invalid")
            else:
                split_times[split_name].append(kickoff)
                previous = kickoff_to_split.setdefault(kickoff.isoformat(), split_name)
                if previous != split_name:
                    errors.append(f"{kickoff.isoformat()}:same_kickoff_split_across_{previous}_and_{split_name}")

    if _has_time_inversion(split_times[TRAIN_SPLIT], split_times[VALIDATION_SPLIT]):
        errors.append("train_after_validation")
    if _has_time_inversion(split_times[VALIDATION_SPLIT], split_times[HOLDOUT_SPLIT]):
        errors.append("validation_after_holdout")
    return errors


def assign_walk_forward_folds(records: list[dict[str, Any]], config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    del config
    candidates = sorted([row for row in records if _phase2_decision(row)["included"]], key=_sort_key)
    folds: list[dict[str, Any]] = []
    for index, evaluation in enumerate(candidates, start=1):
        evaluation_kickoff = _parse_aware_utc(evaluation.get("kickoff_at"))
        train_records = [
            row
            for row in candidates
            if _record_id(row) != _record_id(evaluation) and _parse_aware_utc(row.get("kickoff_at")) < evaluation_kickoff
        ]
        train_max = max((_parse_aware_utc(row.get("kickoff_at")) for row in train_records), default=None)
        folds.append(
            {
                "fold_id": f"wf_{index:04d}",
                "evaluation_record_id": _record_id(evaluation),
                "evaluation_kickoff_at": evaluation.get("kickoff_at"),
                "train_record_ids": [_record_id(row) for row in train_records],
                "train_max_kickoff_at": train_max.isoformat() if train_max else None,
                "feature_cutoff_at": evaluation.get("kickoff_at"),
                "eligible": bool(train_records),
                "exclusion_reason": None if train_records else "insufficient_history",
            }
        )
    return folds


def build_audit_report(
    records: list[dict[str, Any]],
    split_manifest: dict[str, Any],
    walk_forward_folds: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    walk_forward_folds = walk_forward_folds or []
    decisions = [_phase2_decision(record) for record in records]
    candidates = [item["record"] for item in decisions if item["included"]]
    split_counts = split_manifest.get("split_counts", {name: 0 for name in SPLIT_NAMES})
    validation_unique = _unique_fixture_count(split_manifest.get("splits", {}).get(VALIDATION_SPLIT, []))
    holdout_unique = _unique_fixture_count(split_manifest.get("splits", {}).get(HOLDOUT_SPLIT, []))
    competition_types = sorted({str(row.get("competition_type")) for row in candidates if row.get("competition_type")})
    tier_a_unique = _unique_fixture_count(candidates)
    exclusion_counts = Counter(reason for item in decisions if not item["included"] for reason in item["reasons"])

    return {
        "schema_version": 1,
        "total_records": len(records),
        "candidate_pool_records": len(candidates),
        "excluded_records": len(records) - len(candidates),
        "quarantined_records": sum(1 for row in records if row.get("inclusion_status") == "quarantined" or row.get("quarantine_reasons")),
        "external_records": sum(1 for row in records if str(row.get("replay_classification", "")).startswith("current_world_cup")),
        "split_counts": {name: int(split_counts.get(name, 0)) for name in SPLIT_NAMES},
        "walk_forward_fold_count": len(walk_forward_folds),
        "competition_type_counts": dict(Counter(str(row.get("competition_type") or "unknown") for row in candidates)),
        "source_namespace_counts": dict(Counter(str(row.get("source_namespace") or "unknown") for row in candidates)),
        "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
        "time_range": _time_range(candidates),
        "dataset_gate": {
            "historical_research_eligible": tier_a_unique >= 100,
            "historical_promotion_eligible": (
                tier_a_unique >= 300
                and len(competition_types) >= 3
                and validation_unique >= 60
                and holdout_unique >= 60
            ),
            "tier_a_unique_fixtures": tier_a_unique,
            "competition_types_covered": competition_types,
            "validation_unique_fixtures": validation_unique,
            "holdout_unique_fixtures": holdout_unique,
        },
    }


def _phase2_decision(record: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    kickoff = _parse_aware_utc(record.get("kickoff_at"))
    validation = validate_replay_record(record)

    checks = {
        "tier_not_tier_a": record.get("tier") != "tier_a",
        "inclusion_not_included_probability": record.get("inclusion_status") != "included_probability",
        "validation_scope_not_historical": record.get("validation_scope") != "historical",
        "probability_scoring_not_enabled": record.get("eligible_for_probability_scoring") is not True,
        "probability_training_not_enabled": record.get("eligible_for_probability_training") is not True,
        "kickoff_at_missing_timezone_or_invalid": kickoff is None,
        "has_quarantine_reasons": bool(record.get("quarantine_reasons")),
        "contract_validation_failed": bool(validation.get("quarantine_reasons")),
        "current_world_cup_record": str(record.get("replay_classification", "")).startswith("current_world_cup"),
    }
    reasons.extend(reason for reason, failed in checks.items() if failed)
    if record.get("tier") in {"tier_b", "tier_c", "quarantined"}:
        reasons.append(f"excluded_{record.get('tier')}")
    if record.get("validation_scope") in {"external_verified", "external_legacy_unverified", "research_only", "quarantined"}:
        reasons.append(f"excluded_{record.get('validation_scope')}")
    for field_name, value in normalize_pre_match_features(record).items():
        if value not in (None, "", [], {}):
            field_reasons = [reason for reason in quarantine_reason_codes({**record, "pre_match_features": {field_name: value}}) if field_name in reason]
            reasons.extend(field_reasons)
    reasons = sorted(set(reasons))
    return {"included": not reasons, "record": record, "reasons": reasons or ["candidate_pool_eligible"]}


def _manifest_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "record_id": _record_id(record),
        "fixture_id": _fixture_id(record),
        "kickoff_at": record.get("kickoff_at"),
        "competition_type": record.get("competition_type"),
        "source_namespace": record.get("source_namespace"),
        "eligibility_reasons": ["candidate_pool_eligible"],
    }


def _group_boundaries(group_count: int, config: dict[str, Any]) -> tuple[int, int]:
    train_ratio = float(config.get("train_ratio", 0.70))
    validation_ratio = float(config.get("validation_ratio", 0.15))
    train_end = max(1, int(group_count * train_ratio))
    validation_count = max(1, int(group_count * validation_ratio))
    if train_end + validation_count >= group_count:
        train_end = max(1, group_count - 2)
        validation_count = 1
    return train_end, train_end + validation_count


def _kickoff_groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for record in records:
        if not groups or groups[-1][0].get("kickoff_at") != record.get("kickoff_at"):
            groups.append([])
        groups[-1].append(record)
    return groups


def _same_team_same_day_warnings(records: list[dict[str, Any]]) -> list[str]:
    by_team_day: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in records:
        kickoff = _parse_aware_utc(record.get("kickoff_at"))
        if kickoff is None:
            continue
        day = kickoff.date().isoformat()
        for field in ("home_team", "away_team", "home_code", "away_code"):
            team = record.get(field)
            if team:
                by_team_day[(str(team), day)].append(_record_id(record))
    return [
        f"same_team_same_day:{team}:{day}:{','.join(ids)}"
        for (team, day), ids in sorted(by_team_day.items())
        if len(ids) > 1
    ]


def _sort_key(record: dict[str, Any]) -> tuple[datetime, str]:
    return (_parse_aware_utc(record.get("kickoff_at")) or datetime.max.replace(tzinfo=timezone.utc), _record_id(record))


def _parse_aware_utc(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _has_time_inversion(left: list[datetime], right: list[datetime]) -> bool:
    return bool(left and right and max(left) > min(right))


def _time_range(records: list[dict[str, Any]]) -> dict[str, str | None]:
    times = [_parse_aware_utc(row.get("kickoff_at")) for row in records]
    times = [time for time in times if time is not None]
    return {
        "min_kickoff_at": min(times).isoformat() if times else None,
        "max_kickoff_at": max(times).isoformat() if times else None,
    }


def _unique_fixture_count(records: list[dict[str, Any]]) -> int:
    return len({_fixture_key(row) for row in records})


def _fixture_key(record: dict[str, Any]) -> str:
    fixture_id = _fixture_id(record)
    return str(fixture_id or _record_id(record))


def _fixture_id(record: dict[str, Any]) -> str:
    return str(record.get("fixture_id") or record.get("source_fixture_id") or "")


def _record_id(record: dict[str, Any]) -> str:
    return str(record.get("record_id") or f"{record.get('source_namespace')}:{record.get('source_fixture_id')}")
