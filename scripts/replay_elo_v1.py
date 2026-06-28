"""Internal chronological Elo for historical replay baselines."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any


RATING_SYSTEM = "replay_elo_v1"
DEFAULT_INITIAL_ELO = 1500.0
DEFAULT_K_FACTOR = 20.0
DEFAULT_HOME_ADVANTAGE = 0.0


def attach_replay_elo(
    fixtures: list[dict[str, Any]],
    *,
    initial_elo: float = DEFAULT_INITIAL_ELO,
    k_factor: float = DEFAULT_K_FACTOR,
    home_advantage_points: float = DEFAULT_HOME_ADVANTAGE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ratings: dict[str, float] = defaultdict(lambda: float(initial_elo))
    prior_fixture_ids: list[dict[str, str]] = []
    prior_max_kickoff: str | None = None
    initialized: set[str] = set()
    seen_teams: set[str] = set()
    output: list[dict[str, Any]] = []

    for batch in _kickoff_batches(sorted(fixtures, key=_sort_key)):
        pending_updates: list[tuple[str, str, float, float, float, float]] = []
        for fixture in batch:
            home = str(fixture["home_team"])
            away = str(fixture["away_team"])
            home_pre = float(ratings[home])
            away_pre = float(ratings[away])
            newly_initialized = [team for team in (home, away) if team not in seen_teams]
            initialized.update(newly_initialized)
            seen_teams.update((home, away))
            enriched = dict(fixture)
            enriched.setdefault("pre_match_features", {})
            initialization = "default_prior" if not prior_fixture_ids else "prior_fixture_history"
            enriched["pre_match_features"]["elo"] = {
                "value": {
                    "home_elo_pre_match": home_pre,
                    "away_elo_pre_match": away_pre,
                    "rating_system": RATING_SYSTEM,
                    "k_factor": float(k_factor),
                    "home_advantage_points": float(home_advantage_points),
                    "initialized_teams": newly_initialized,
                },
                "source": "internal_replay_elo_v1",
                "source_url": None,
                "source_captured_at": None,
                "data_as_of": prior_max_kickoff,
                "derivation": "deterministic_replay",
                "derived_from_fixture_ids": list(prior_fixture_ids),
                "initialization": initialization,
            }
            output.append(enriched)
            pending_updates.append((home, away, home_pre, away_pre, float(fixture["home_goals"]), float(fixture["away_goals"])))

        for home, away, home_pre, away_pre, home_goals, away_goals in pending_updates:
            expected_home = _expected(home_pre + home_advantage_points, away_pre)
            actual_home = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
            delta = k_factor * (actual_home - expected_home)
            ratings[home] = home_pre + delta
            ratings[away] = away_pre - delta

        for fixture in batch:
            prior_fixture_ids.append({"fixture_id": str(fixture["source_fixture_id"]), "kickoff_at": fixture["kickoff_at"]})
        prior_max_kickoff = batch[0]["kickoff_at"]

    return output, {
        "rating_system": RATING_SYSTEM,
        "initial_elo": float(initial_elo),
        "k_factor": float(k_factor),
        "home_advantage_points": float(home_advantage_points),
        "initialized_teams": sorted(initialized),
        "processed_fixture_count": len(output),
    }


def _expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def _kickoff_batches(fixtures: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    for fixture in fixtures:
        if not batches or batches[-1][0]["kickoff_at"] != fixture["kickoff_at"]:
            batches.append([])
        batches[-1].append(fixture)
    return batches


def _sort_key(fixture: dict[str, Any]) -> tuple[datetime, str]:
    return (_parse_aware_utc(fixture["kickoff_at"]), str(fixture["source_fixture_id"]))


def _parse_aware_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("kickoff_at must be timezone-aware")
    return parsed.astimezone(timezone.utc)
