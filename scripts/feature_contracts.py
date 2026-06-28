"""Shared contracts for pre-match feature snapshots and shadow features."""

from __future__ import annotations

SNAPSHOT_SCHEMA_VERSION = 2
LEGACY_SNAPSHOT_SCHEMA_VERSION = 1

VALID_SNAPSHOT_STAGES = {"t_minus_1", "t_minus_75", "t_minus_15"}
SNAPSHOT_STAGE_WINDOWS_MINUTES = {
    "t_minus_1": (720, 2160),
    "t_minus_75": (51, 180),
    "t_minus_15": (5, 50),
}
SNAPSHOT_STAGE_VALIDATION_STATUSES = {"valid", "outside_window", "after_kickoff", "unverifiable"}
EXCLUSION_STAGE_OUTSIDE_WINDOW = "stage_outside_allowed_window"
EXCLUSION_AFTER_KICKOFF = "snapshot_after_kickoff"
EXCLUSION_UNVERIFIABLE = "kickoff_or_capture_time_unverifiable"
EXCLUSION_REASON_COUNTS = {
    EXCLUSION_STAGE_OUTSIDE_WINDOW: 0,
    EXCLUSION_AFTER_KICKOFF: 0,
    EXCLUSION_UNVERIFIABLE: 0,
}

LINEUP_PROJECTION_SCHEMA_VERSION = 1
LINEUP_SHADOW_KEY = "lineup_shadow_v1"
LINEUP_SHADOW_READINESS = "collecting_only"

START_PROBABILITY_BY_STATUS = {
    "confirmed_starter": 1.0,
    "available": 0.9,
    "probable": 0.75,
    "questionable": 0.5,
    "doubtful": 0.4,
    "out": 0.0,
    "suspended": 0.0,
}

OUT_STATUS_ALIASES = {"out", "ruled_out", "unavailable", "injured", "injury"}
SUSPENDED_STATUS_ALIASES = {"suspended", "suspension"}
PROBABLE_STATUS_ALIASES = {"probable", "likely"}
QUESTIONABLE_STATUS_ALIASES = {"questionable", "uncertain"}
DOUBTFUL_STATUS_ALIASES = {"doubtful", "doubt"}
AVAILABLE_STATUS_ALIASES = {"available", "fit"}
CONFIRMED_STARTER_STATUS_ALIASES = {"confirmed_starter", "starter", "starting", "start_xi"}
