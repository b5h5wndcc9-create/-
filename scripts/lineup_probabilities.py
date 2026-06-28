"""Build audit-only lineup probability projections from live context evidence."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any

from feature_contracts import (
    AVAILABLE_STATUS_ALIASES,
    CONFIRMED_STARTER_STATUS_ALIASES,
    DOUBTFUL_STATUS_ALIASES,
    OUT_STATUS_ALIASES,
    PROBABLE_STATUS_ALIASES,
    QUESTIONABLE_STATUS_ALIASES,
    START_PROBABILITY_BY_STATUS,
    SUSPENDED_STATUS_ALIASES,
)


@dataclass
class LineupEvidence:
    source: str
    captured_at: str | None
    confidence: float
    valid: bool = True
    invalid_reason: str | None = None


@dataclass
class LineupProjection:
    player_id: str | None
    player_name: str
    team: str
    role: str | None
    availability_probability: float | None
    start_probability: float | None
    expected_minutes: float | None
    status: str
    evidence: list[LineupEvidence]
    source_confidence: float
    freshness_hours: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_status(status: Any) -> str | None:
    value = str(status or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not value:
        return None
    if value in CONFIRMED_STARTER_STATUS_ALIASES:
        return "confirmed_starter"
    if value in AVAILABLE_STATUS_ALIASES:
        return "available"
    if value in PROBABLE_STATUS_ALIASES:
        return "probable"
    if value in QUESTIONABLE_STATUS_ALIASES:
        return "questionable"
    if value in DOUBTFUL_STATUS_ALIASES:
        return "doubtful"
    if value in OUT_STATUS_ALIASES:
        return "out"
    if value in SUSPENDED_STATUS_ALIASES:
        return "suspended"
    return None


def status_probability(status: Any) -> float | None:
    normalized = normalize_status(status)
    if normalized is None:
        return None
    return START_PROBABILITY_BY_STATUS.get(normalized)


def build_lineup_projection(
    *,
    player_id: Any = None,
    player_name: Any,
    team: Any,
    role: Any = None,
    status: Any,
    source: Any = "unknown",
    captured_at: Any = None,
    source_confidence: Any = 0.0,
    expected_minutes: Any = None,
    snapshot_captured_at: Any = None,
    availability_probability: Any = None,
    start_probability: Any = None,
    data_as_of: Any = None,
    kickoff_at: Any = None,
) -> LineupProjection | None:
    name = str(player_name or "").strip()
    team_name = str(team or "").strip()
    if not name or not team_name:
        return None

    normalized_status = normalize_status(status)
    mapped_probability = status_probability(normalized_status)
    raw_availability_provided = availability_probability not in (None, "")
    raw_start_provided = start_probability not in (None, "")
    availability = _bounded_float(availability_probability, 0.0, 1.0)
    start = _bounded_float(start_probability, 0.0, 1.0)
    if normalized_status in {"confirmed_starter", "out", "suspended"}:
        availability = mapped_probability
        start = mapped_probability
    elif mapped_probability is not None and not raw_availability_provided and not raw_start_provided:
        availability = mapped_probability
        start = mapped_probability
    elif not raw_availability_provided and start is not None:
        availability = start
    elif not raw_start_provided and availability is not None:
        start = availability
    source_conf = _bounded_float(source_confidence, 0.0, 1.0)
    expected = _bounded_float(expected_minutes, 0.0, 90.0)
    raw_captured = captured_at if captured_at not in (None, "") else snapshot_captured_at
    captured = _iso_or_none(raw_captured)
    snapshot_time = _parse_dt(snapshot_captured_at)
    source_time = _parse_dt(captured)
    data_as_of_time = _parse_dt(data_as_of)
    kickoff_time = _parse_dt(kickoff_at)
    valid = True
    invalid_reason = None
    validation_reasons: list[str] = []
    if source_conf is None:
        validation_reasons.append("source_confidence_out_of_range")
    if expected_minutes not in (None, "") and expected is None:
        validation_reasons.append("expected_minutes_out_of_range")
    if raw_availability_provided and _bounded_float(availability_probability, 0.0, 1.0) is None:
        validation_reasons.append("availability_probability_out_of_range")
    if raw_start_provided and _bounded_float(start_probability, 0.0, 1.0) is None:
        validation_reasons.append("start_probability_out_of_range")
    if availability is not None and start is not None and start > availability:
        start = None
        validation_reasons.append("start_probability_exceeds_availability_probability")
    if raw_captured not in (None, "") and source_time is None:
        valid = False
        invalid_reason = "invalid_evidence_captured_at"
    if snapshot_captured_at and snapshot_time is None:
        valid = False
        invalid_reason = invalid_reason or "invalid_snapshot_captured_at"
    if source_time is not None and snapshot_time is not None and source_time > snapshot_time:
        valid = False
        invalid_reason = "source_after_snapshot"
    if data_as_of not in (None, "") and data_as_of_time is None:
        valid = False
        invalid_reason = invalid_reason or "invalid_data_as_of"
    if data_as_of_time is not None and snapshot_time is not None and data_as_of_time > snapshot_time:
        valid = False
        invalid_reason = invalid_reason or "data_as_of_after_captured_at"
    if kickoff_at not in (None, "") and kickoff_time is None:
        valid = False
        invalid_reason = invalid_reason or "invalid_kickoff_at"
    if kickoff_time is not None and snapshot_time is not None and kickoff_time <= snapshot_time:
        valid = False
        invalid_reason = invalid_reason or "kickoff_not_after_captured_at"

    evidence = [
        LineupEvidence(
            source=str(source or "unknown"),
            captured_at=captured,
            confidence=source_conf if source_conf is not None else 0.0,
            valid=valid,
            invalid_reason=invalid_reason,
        )
    ]
    for reason in validation_reasons:
        evidence.append(
            LineupEvidence(
                source="schema_validation",
                captured_at=None,
                confidence=0.0,
                valid=False,
                invalid_reason=reason,
            )
        )
    freshness_hours = None
    if source_time is not None and snapshot_time is not None:
        raw_freshness = (snapshot_time - source_time).total_seconds() / 3600.0
        if raw_freshness >= 0:
            freshness_hours = round(raw_freshness, 3)

    return LineupProjection(
        player_id=str(player_id) if player_id not in (None, "") else None,
        player_name=name,
        team=team_name,
        role=str(role).strip() if role not in (None, "") else None,
        availability_probability=availability,
        start_probability=start,
        expected_minutes=expected,
        status=normalized_status or str(status or "unknown"),
        evidence=evidence,
        source_confidence=source_conf if source_conf is not None else 0.0,
        freshness_hours=freshness_hours,
    )


def build_lineup_projection_inputs(
    *,
    api_context: dict | None,
    fixture: dict,
    captured_at: str,
) -> dict:
    context = api_context or {}
    teams = {"home": str(fixture.get("home") or ""), "away": str(fixture.get("away") or "")}
    projections = {"home": [], "away": []}
    source = context.get("source") or "live_context"

    for lineup in context.get("lineups") or []:
        team_name = str(lineup.get("team") or "")
        side = _fixture_side(team_name, teams)
        if side is None:
            continue
        for player in _lineup_players(lineup):
            projection = build_lineup_projection(
                player_id=player.get("player_id"),
                player_name=player.get("player_name"),
                team=team_name,
                role=player.get("role"),
                status="confirmed_starter",
                source=source,
                captured_at=lineup.get("captured_at") or context.get("captured_at"),
                source_confidence=1.0,
                snapshot_captured_at=captured_at,
                data_as_of=context.get("data_as_of"),
                kickoff_at=(context.get("fixture") or {}).get("date"),
            )
            if projection:
                projections[side].append(projection.to_dict())

    for injury in context.get("injuries") or []:
        team_name = str(injury.get("team") or "")
        side = _fixture_side(team_name, teams)
        if side is None:
            continue
        raw_status = injury.get("status") or injury.get("type") or injury.get("reason") or "unknown"
        projection = build_lineup_projection(
            player_id=injury.get("player_id"),
            player_name=injury.get("player") or injury.get("player_name"),
            team=team_name,
            role=injury.get("role") or injury.get("position"),
            status=raw_status,
            source=source,
            captured_at=injury.get("captured_at") or context.get("captured_at"),
            source_confidence=0.8,
            snapshot_captured_at=captured_at,
            data_as_of=context.get("data_as_of"),
            kickoff_at=(context.get("fixture") or {}).get("date"),
        )
        if projection:
            projections[side].append(projection.to_dict())

    return projections


def _lineup_players(lineup: dict) -> list[dict]:
    players: list[dict] = []
    for name in lineup.get("starters") or []:
        if isinstance(name, str):
            players.append({"player_name": name})
        elif isinstance(name, dict):
            players.append(_player_payload(name))
    for row in lineup.get("startXI") or lineup.get("start_xi") or []:
        if isinstance(row, dict):
            payload = row.get("player") if isinstance(row.get("player"), dict) else row
            players.append(_player_payload(payload))
    return [row for row in players if row.get("player_name")]


def _player_payload(player: dict) -> dict:
    return {
        "player_id": player.get("id") or player.get("player_id"),
        "player_name": player.get("name") or player.get("player_name"),
        "role": player.get("pos") or player.get("position") or player.get("role"),
    }


def _fixture_side(team_name: str, teams: dict[str, str]) -> str | None:
    for side, expected in teams.items():
        if _names_match(expected, team_name):
            return side
    return None


def _names_match(expected: str, candidate: str) -> bool:
    left = "".join(ch for ch in expected.casefold() if ch.isalnum())
    right = "".join(ch for ch in candidate.casefold() if ch.isalnum())
    return bool(left and right and (left in right or right in left))


def _safe_float(value: Any, default: float | None) -> float | None:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _bounded_float(value: Any, minimum: float, maximum: float) -> float | None:
    parsed = _safe_float(value, None)
    if parsed is None or not minimum <= parsed <= maximum:
        return None
    return parsed


def _iso_or_none(value: Any) -> str | None:
    parsed = _parse_dt(value)
    return parsed.isoformat() if parsed is not None else None


def _parse_dt(value: Any) -> datetime | None:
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
