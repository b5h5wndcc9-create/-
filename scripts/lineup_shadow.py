"""Audit-only lineup shadow summaries for immutable prediction snapshots."""

from __future__ import annotations

from feature_contracts import LINEUP_SHADOW_KEY, LINEUP_SHADOW_READINESS


def lineup_projection_coverage(lineup_projection: dict | None) -> dict:
    projection = lineup_projection or {}
    return {
        "home": _side_coverage(projection.get("home") or []),
        "away": _side_coverage(projection.get("away") or []),
    }


def projected_lineup_summary(lineup_projection: dict | None) -> dict:
    projection = lineup_projection or {}
    return {
        "home": _side_summary(projection.get("home") or []),
        "away": _side_summary(projection.get("away") or []),
    }


def build_lineup_shadow_prediction(base_prediction: dict, lineup_projection: dict | None) -> dict:
    coverage = lineup_projection_coverage(lineup_projection)
    return {
        "enabled": True,
        "feature_coverage": coverage,
        "projected_lineup_summary": projected_lineup_summary(lineup_projection),
        "readiness": LINEUP_SHADOW_READINESS,
        "change_reason": [],
        "applied_to_model": False,
        "model_weight": 0.0,
    }


def build_shadow_predictions(base_prediction: dict, lineup_projection: dict | None) -> dict:
    return {LINEUP_SHADOW_KEY: build_lineup_shadow_prediction(base_prediction, lineup_projection)}


def _side_coverage(players: list[dict]) -> dict:
    player_count = len(players)
    start_available = sum(1 for row in players if row.get("start_probability") is not None)
    invalid_count = sum(
        1
        for row in players
        for evidence in row.get("evidence") or []
        if evidence.get("valid") is False
    )
    captured_values = [
        evidence.get("captured_at")
        for row in players
        for evidence in row.get("evidence") or []
        if evidence.get("captured_at")
    ]
    if player_count == 0:
        status = "missing"
    elif invalid_count >= player_count:
        status = "invalid"
    elif start_available < player_count:
        status = "partial"
    else:
        status = "available"
    return {
        "status": status,
        "player_count": player_count,
        "start_probability_available_count": start_available,
        "invalid_evidence_count": invalid_count,
        "captured_at": max(captured_values) if captured_values else None,
    }


def _side_summary(players: list[dict]) -> dict:
    likely_starters = [
        row
        for row in players
        if row.get("start_probability") is not None and float(row.get("start_probability")) >= 0.75
    ]
    unavailable = [
        row
        for row in players
        if row.get("start_probability") == 0.0 or row.get("availability_probability") == 0.0
    ]
    return {
        "player_count": len(players),
        "likely_starter_count": len(likely_starters),
        "unavailable_count": len(unavailable),
    }
