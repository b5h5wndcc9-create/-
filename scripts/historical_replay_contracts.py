"""Contracts for local historical replay records.

Phase 1.x is a data-layer scaffold only.  This module deliberately avoids
importing the production predictor, tuner, snapshot writer, or model core.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any


REPLAY_SCHEMA_VERSION = 1

TIER_A = "tier_a"
TIER_B = "tier_b"
TIER_C = "tier_c"
QUARANTINED = "quarantined"
VALID_TIERS = {TIER_A, TIER_B, TIER_C, QUARANTINED}

CURRENT_WORLD_CUP_EXTERNAL = "current_world_cup_external"
CURRENT_WORLD_CUP_REPLAY = "current_world_cup_replay"
RETROSPECTIVE_PRE_MATCH_REPLAY = "retrospective_pre_match_replay"
RESEARCH_ONLY = "research_only"
VALID_REPLAY_CLASSIFICATIONS = {
    CURRENT_WORLD_CUP_EXTERNAL,
    CURRENT_WORLD_CUP_REPLAY,
    RETROSPECTIVE_PRE_MATCH_REPLAY,
    RESEARCH_ONLY,
    QUARANTINED,
}

INCLUDED_PROBABILITY = "included_probability"
EXTERNAL_ONLY = "external_only"
INCLUSION_RESEARCH_ONLY = "research_only"
EXCLUDED = "excluded"
VALID_INCLUSION_STATUSES = {INCLUDED_PROBABILITY, EXTERNAL_ONLY, INCLUSION_RESEARCH_ONLY, QUARANTINED, EXCLUDED}

VALIDATION_HISTORICAL = "historical"
VALIDATION_EXTERNAL_VERIFIED = "external_verified"
VALIDATION_EXTERNAL_LEGACY_UNVERIFIED = "external_legacy_unverified"
VALIDATION_RESEARCH_ONLY = "research_only"
VALIDATION_QUARANTINED = "quarantined"
VALIDATION_SCOPES = {
    VALIDATION_HISTORICAL,
    VALIDATION_EXTERNAL_VERIFIED,
    VALIDATION_EXTERNAL_LEGACY_UNVERIFIED,
    VALIDATION_RESEARCH_ONLY,
    VALIDATION_QUARANTINED,
}

PROVENANCE_FIELDS = {"elo", "odds", "recent_xg", "lineup_projection", "injuries"}
VALID_DERIVATIONS = {"source_snapshot", "deterministic_replay", "manual_verified"}

POSTMATCH_ONLY_PRE_MATCH_FIELDS = {
    "actual_lineups",
    "actual_lineup",
    "starting_lineups",
    "final_lineups",
    "minutes",
    "player_minutes",
    "substitutions",
    "events",
    "match_events",
    "red_cards",
    "yellow_cards",
    "home_xg",
    "away_xg",
    "match_xg",
    "postmatch_xg",
    "final_score",
    "home_goals",
    "away_goals",
}

FINAL_ODDS_FIELD_NAMES = {
    "final_odds",
    "closing_odds",
    "closed_odds",
    "settled_odds",
    "final_market",
    "closing_market",
}


def compute_record_id(source_namespace: str, source_fixture_id: str | int) -> str:
    """Return a readable, stable id scoped by source namespace and fixture id."""

    namespace = str(source_namespace or "").strip()
    fixture_id = str(source_fixture_id or "").strip()
    if not namespace:
        raise ValueError("source_namespace is required")
    if not fixture_id:
        raise ValueError("source_fixture_id is required")
    return f"{namespace}:{fixture_id}"


def compute_record_fingerprint_sha256(source_namespace: str, source_fixture_id: str | int) -> str:
    payload = json.dumps(
        {"source_namespace": str(source_namespace or "").strip(), "source_fixture_id": str(source_fixture_id or "").strip()},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_replay_record(record: dict[str, Any]) -> dict[str, Any]:
    """Validate one replay record and return audit metadata.

    The input record is not mutated.
    """

    normalized_features = normalize_pre_match_features(record)
    working = dict(record)
    working["pre_match_features"] = normalized_features
    reasons = quarantine_reason_codes(working)
    tier = classify_replay_tier(working)
    classification = classify_replay_record(working, tier=tier)
    validation_scope = validation_scope_for_record(working, tier=tier, classification=classification, quarantined=bool(reasons))
    eligibility = eligibility_for_record(
        tier=tier,
        classification=classification,
        validation_scope=validation_scope,
        quarantined=bool(reasons),
        record=working,
    )
    return {
        "valid": not reasons,
        "tier": tier,
        "classification": classification,
        "validation_scope": validation_scope,
        "quarantined": bool(reasons) or tier == QUARANTINED,
        "quarantine_reasons": reasons,
        **eligibility,
    }


def classify_replay_tier(record: dict[str, Any]) -> str:
    """Classify replay record as tier_a/tier_b/tier_c/quarantined."""

    if quarantine_reason_codes(record):
        return QUARANTINED

    pre_match = _clean_mapping(normalize_pre_match_features(record))
    postmatch = _clean_mapping(record.get("postmatch_labels"))

    if pre_match and all(_feature_has_tier_a_proof(feature, _parse_aware_utc(record.get("kickoff_at"))) for feature in pre_match.values()):
        return TIER_A
    if postmatch and not pre_match:
        return TIER_C
    return TIER_B


def is_current_world_cup_record(record: dict[str, Any]) -> bool:
    """Return True for records marked or inferable as current 2026 World Cup."""

    if record.get("current_world_cup") is True:
        return True
    competition = f"{record.get('competition') or ''} {record.get('tournament') or ''}".casefold()
    if "world cup" not in competition and "world_cup" not in competition:
        return False
    kickoff = _parse_aware_utc(record.get("kickoff_at"))
    season = str(record.get("season") or record.get("competition_year") or "")
    return season == "2026" or (kickoff is not None and kickoff.year == 2026)


def quarantine_reason_codes(record: dict[str, Any]) -> list[str]:
    """Return deterministic reason codes that force quarantine."""

    reasons: list[str] = []
    source_namespace = str(record.get("source_namespace") or "").strip()
    source_fixture_id = str(record.get("source_fixture_id") or "").strip()
    if not source_namespace:
        reasons.append("missing_source_namespace")
    if not source_fixture_id:
        reasons.append("missing_source_fixture_id")

    kickoff = _parse_aware_utc(record.get("kickoff_at"))
    if not record.get("kickoff_at"):
        reasons.append("missing_kickoff_at")
    elif kickoff is None:
        reasons.append("kickoff_at_missing_timezone_or_invalid")

    pre_match = _clean_mapping(normalize_pre_match_features(record))
    root_data_as_of_raw = record.get("data_as_of")
    root_data_as_of = _parse_aware_utc(root_data_as_of_raw)
    if pre_match and root_data_as_of_raw and root_data_as_of is None:
        reasons.append("data_as_of_missing_timezone_or_invalid")
    if root_data_as_of is not None and kickoff is not None and root_data_as_of > kickoff:
        reasons.append("data_as_of_after_kickoff")
    if pre_match and not root_data_as_of_raw and record.get("retrieved_at"):
        reasons.append("retrieved_at_cannot_substitute_data_as_of")

    forbidden = _forbidden_pre_match_fields(pre_match)
    if forbidden:
        reasons.append("postmatch_field_in_pre_match_features")
    if _contains_final_odds(pre_match):
        reasons.append("final_odds_in_pre_match_features")

    for field_name, feature in pre_match.items():
        reasons.extend(_feature_quarantine_reasons(str(field_name), feature, kickoff))

    classifications = _classification_values(record)
    if CURRENT_WORLD_CUP_EXTERNAL in classifications and CURRENT_WORLD_CUP_REPLAY in classifications:
        reasons.append("current_world_cup_external_replay_conflict")

    if is_current_world_cup_record(record) and _has_frozen_snapshot(record):
        requested = record.get("replay_classification") or record.get("classification")
        if requested and requested != CURRENT_WORLD_CUP_EXTERNAL:
            reasons.append("frozen_snapshot_requires_external_validation")

    if record.get("eligible_for_parameter_research") is True:
        reasons.append("phase1_parameter_research_disabled")
    if record.get("eligible_for_production_promotion") is True:
        reasons.append("phase1_production_promotion_disabled")

    return sorted(dict.fromkeys(reasons))


def classify_replay_record(record: dict[str, Any], *, tier: str | None = None) -> str:
    """Return Phase 1 replay classification."""

    tier = tier or classify_replay_tier(record)
    if tier == QUARANTINED:
        return QUARANTINED
    if is_current_world_cup_record(record):
        if _has_frozen_snapshot(record):
            return CURRENT_WORLD_CUP_EXTERNAL
        if _can_replay_pre_match(record):
            return CURRENT_WORLD_CUP_REPLAY
    if tier == TIER_C or tier == TIER_B:
        return RESEARCH_ONLY
    return RETROSPECTIVE_PRE_MATCH_REPLAY


def validation_scope_for_record(
    record: dict[str, Any],
    *,
    tier: str | None = None,
    classification: str | None = None,
    quarantined: bool | None = None,
) -> str:
    tier = tier or classify_replay_tier(record)
    classification = classification or classify_replay_record(record, tier=tier)
    if quarantined is None:
        quarantined = bool(quarantine_reason_codes(record)) or tier == QUARANTINED
    if quarantined:
        return VALIDATION_QUARANTINED
    if classification == CURRENT_WORLD_CUP_EXTERNAL:
        return VALIDATION_EXTERNAL_VERIFIED if _snapshot_is_stage_verified(record) else VALIDATION_EXTERNAL_LEGACY_UNVERIFIED
    if tier == TIER_A and classification == RETROSPECTIVE_PRE_MATCH_REPLAY:
        return VALIDATION_HISTORICAL
    return VALIDATION_RESEARCH_ONLY


def eligibility_for_record(
    *,
    tier: str,
    classification: str,
    validation_scope: str,
    quarantined: bool,
    record: dict[str, Any],
) -> dict[str, bool]:
    if quarantined:
        return _eligibility()
    if classification == CURRENT_WORLD_CUP_EXTERNAL:
        return _eligibility(
            eligible_for_probability_scoring=True,
            eligible_for_window_comparison=validation_scope == VALIDATION_EXTERNAL_VERIFIED,
        )
    if classification == CURRENT_WORLD_CUP_REPLAY:
        return _eligibility()
    if tier == TIER_A and validation_scope == VALIDATION_HISTORICAL:
        return _eligibility(
            eligible_for_probability_scoring=True,
            eligible_for_probability_training=True,
        )
    if tier == TIER_C:
        return _eligibility(eligible_for_player_impact_research=bool(_clean_mapping(record.get("postmatch_labels"))))
    return _eligibility()


def normalize_replay_record(record: dict[str, Any], source_namespace: str | None = None) -> dict[str, Any]:
    """Return a normalized Phase 1.1 record without mutating the input."""

    normalized = deepcopy(record)
    if source_namespace:
        normalized["source_namespace"] = source_namespace
    normalized["schema_version"] = REPLAY_SCHEMA_VERSION
    try:
        normalized["record_id"] = compute_record_id(normalized.get("source_namespace"), normalized.get("source_fixture_id"))
        normalized["record_fingerprint_sha256"] = compute_record_fingerprint_sha256(
            normalized.get("source_namespace"),
            normalized.get("source_fixture_id"),
        )
    except ValueError:
        normalized["record_id"] = f"invalid:{sha256_json({'invalid_source_identity': normalized})[:16]}"
        normalized["record_fingerprint_sha256"] = sha256_json({"invalid_source_identity": normalized})
    normalized["pre_match_features"] = normalize_pre_match_features(normalized)
    validation = validate_replay_record(normalized)
    normalized["tier"] = validation["tier"]
    normalized["replay_classification"] = validation["classification"]
    normalized["validation_scope"] = validation["validation_scope"]
    normalized["inclusion_status"] = inclusion_status_for_record(normalized, validation)
    normalized["quarantine_reasons"] = validation["quarantine_reasons"]
    for key, value in validation.items():
        if key.startswith("eligible_for_"):
            normalized[key] = value
    normalized["eligible_for_probability_backtest"] = normalized["eligible_for_probability_scoring"]
    return normalized


def normalize_pre_match_features(record: dict[str, Any]) -> dict[str, Any]:
    pre_match = _clean_mapping(record.get("pre_match_features"))
    normalized: dict[str, Any] = {}
    for field_name, payload in pre_match.items():
        if _is_feature_wrapper(payload):
            feature = dict(payload)
        else:
            feature = {
                "value": payload,
                "source": record.get("source") or record.get("source_namespace") or "unknown",
                "source_url": record.get("source_url"),
                "source_captured_at": record.get("source_captured_at") or record.get("captured_at"),
                "data_as_of": record.get("data_as_of"),
                "derivation": record.get("derivation") or "source_snapshot",
                "derived_from_fixture_ids": record.get("derived_from_fixture_ids") or [],
            }
        for required in ("source_url", "source_captured_at", "data_as_of"):
            feature.setdefault(required, None)
        feature.setdefault("source", record.get("source") or record.get("source_namespace") or "unknown")
        feature.setdefault("derivation", "source_snapshot")
        feature.setdefault("derived_from_fixture_ids", [])
        feature.setdefault("value", None)
        normalized[str(field_name)] = feature
    return normalized


def inclusion_status_for_record(record: dict[str, Any], validation: dict[str, Any] | None = None) -> str:
    validation = validation or validate_replay_record(record)
    if record.get("excluded") is True:
        return EXCLUDED
    if validation["quarantined"]:
        return QUARANTINED
    if validation["classification"] == CURRENT_WORLD_CUP_EXTERNAL:
        return EXTERNAL_ONLY
    if validation["tier"] == TIER_A and validation["validation_scope"] == VALIDATION_HISTORICAL:
        return INCLUDED_PROBABILITY
    if validation["tier"] in {TIER_B, TIER_C} or validation["classification"] == CURRENT_WORLD_CUP_REPLAY:
        return INCLUSION_RESEARCH_ONLY
    return INCLUSION_RESEARCH_ONLY


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _eligibility(
    *,
    eligible_for_probability_scoring: bool = False,
    eligible_for_probability_training: bool = False,
    eligible_for_parameter_research: bool = False,
    eligible_for_production_promotion: bool = False,
    eligible_for_player_impact_research: bool = False,
    eligible_for_window_comparison: bool = False,
) -> dict[str, bool]:
    return {
        "eligible_for_probability_scoring": eligible_for_probability_scoring,
        "eligible_for_probability_training": eligible_for_probability_training,
        "eligible_for_parameter_research": eligible_for_parameter_research,
        "eligible_for_production_promotion": eligible_for_production_promotion,
        "eligible_for_player_impact_research": eligible_for_player_impact_research,
        "eligible_for_window_comparison": eligible_for_window_comparison,
    }


def _feature_quarantine_reasons(field_name: str, feature: Any, kickoff: datetime | None) -> list[str]:
    reasons: list[str] = []
    if not isinstance(feature, dict) or not _is_feature_wrapper(feature):
        return [f"{field_name}_missing_field_level_provenance"]
    derivation = str(feature.get("derivation") or "").strip()
    if derivation not in VALID_DERIVATIONS:
        return [f"{field_name}_invalid_derivation"]

    source_captured_at = _parse_aware_utc(feature.get("source_captured_at"))
    data_as_of = _parse_aware_utc(feature.get("data_as_of"))
    if feature.get("source_captured_at") and source_captured_at is None:
        reasons.append(f"{field_name}_source_captured_at_missing_timezone_or_invalid")
    if feature.get("data_as_of") and data_as_of is None:
        reasons.append(f"{field_name}_data_as_of_missing_timezone_or_invalid")

    if derivation == "source_snapshot":
        if not feature.get("source_captured_at"):
            reasons.append(f"{field_name}_source_captured_at_required")
        elif source_captured_at is not None and kickoff is not None and source_captured_at > kickoff:
            reasons.append(f"{field_name}_source_captured_at_after_kickoff")
    elif derivation == "deterministic_replay":
        if feature.get("initialization") == "default_prior" and not feature.get("derived_from_fixture_ids"):
            pass
        elif not feature.get("data_as_of"):
            reasons.append(f"{field_name}_data_as_of_required")
        elif data_as_of is not None and kickoff is not None and data_as_of > kickoff:
            reasons.append(f"{field_name}_data_as_of_after_kickoff")
        reasons.extend(_derived_fixture_reasons(field_name, feature.get("derived_from_fixture_ids"), kickoff))
    elif derivation == "manual_verified":
        if not feature.get("source_url"):
            reasons.append(f"{field_name}_source_url_required")
        if not feature.get("source_captured_at"):
            reasons.append(f"{field_name}_source_captured_at_required")
        if not feature.get("data_as_of"):
            reasons.append(f"{field_name}_data_as_of_required")
        if source_captured_at is not None and kickoff is not None and source_captured_at > kickoff:
            reasons.append(f"{field_name}_source_captured_at_after_kickoff")
        if data_as_of is not None and kickoff is not None and data_as_of > kickoff:
            reasons.append(f"{field_name}_data_as_of_after_kickoff")
    return reasons


def _derived_fixture_reasons(field_name: str, values: Any, kickoff: datetime | None) -> list[str]:
    if values in (None, ""):
        return []
    if not isinstance(values, list):
        return [f"{field_name}_derived_from_fixture_ids_invalid"]
    reasons: list[str] = []
    for index, item in enumerate(values):
        if not isinstance(item, dict):
            reasons.append(f"{field_name}_derived_fixture_{index}_invalid")
            continue
        item_kickoff = _parse_aware_utc(item.get("kickoff_at"))
        if item_kickoff is None:
            reasons.append(f"{field_name}_derived_fixture_{index}_kickoff_missing_timezone_or_invalid")
        elif kickoff is not None and item_kickoff >= kickoff:
            reasons.append(f"{field_name}_derived_fixture_{index}_not_before_current_kickoff")
        if item.get("uses_future_result") is True:
            reasons.append(f"{field_name}_derived_fixture_{index}_uses_future_result")
    return reasons


def _feature_has_tier_a_proof(feature: Any, kickoff: datetime | None) -> bool:
    return isinstance(feature, dict) and not _feature_quarantine_reasons("feature", feature, kickoff)


def _parse_aware_utc(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _clean_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {str(key): item for key, item in value.items() if item not in (None, "", [], {})}


def _forbidden_pre_match_fields(pre_match: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for key in _walk_keys(pre_match):
        normalized = key.casefold()
        if normalized in POSTMATCH_ONLY_PRE_MATCH_FIELDS:
            found.append(normalized)
    return sorted(set(found))


def _contains_final_odds(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).casefold()
            if normalized in FINAL_ODDS_FIELD_NAMES:
                return True
            if normalized in {"odds_type", "market_type", "snapshot_type"} and str(item).casefold() in {"final", "closing", "closed"}:
                return True
            if _contains_final_odds(item):
                return True
    elif isinstance(value, list):
        return any(_contains_final_odds(item) for item in value)
    return False


def _walk_keys(value: Any) -> list[str]:
    keys: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append(str(key))
            keys.extend(_walk_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.extend(_walk_keys(item))
    return keys


def _classification_values(record: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("classification", "replay_classification"):
        value = record.get(key)
        if isinstance(value, str):
            values.add(value)
        elif isinstance(value, list):
            values.update(str(item) for item in value)
    return values


def _has_frozen_snapshot(record: dict[str, Any]) -> bool:
    if record.get("has_frozen_snapshot") is True:
        return True
    snapshot = record.get("frozen_snapshot")
    return isinstance(snapshot, dict) and bool(snapshot.get("path") or snapshot.get("snapshot_id") or snapshot.get("valid"))


def _snapshot_is_stage_verified(record: dict[str, Any]) -> bool:
    snapshot = record.get("frozen_snapshot") if isinstance(record.get("frozen_snapshot"), dict) else {}
    schema_version = snapshot.get("schema_version", record.get("snapshot_schema_version"))
    stage_validation = snapshot.get("stage_validation", record.get("stage_validation"))
    return schema_version == 2 and isinstance(stage_validation, dict) and stage_validation.get("status") == "valid"


def _can_replay_pre_match(record: dict[str, Any]) -> bool:
    pre_match = _clean_mapping(normalize_pre_match_features(record))
    kickoff = _parse_aware_utc(record.get("kickoff_at"))
    return bool(pre_match and all(_feature_has_tier_a_proof(feature, kickoff) for feature in pre_match.values()))


def _is_feature_wrapper(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    return "value" in value and "derivation" in value
