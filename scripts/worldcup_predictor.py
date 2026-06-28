#!/usr/bin/env python3
"""Lightweight national-team score predictor for content experiments.

This is intentionally offline and transparent: it uses Elo-style strength,
optional recent goals-for/goals-against inputs, and a Poisson score matrix.
Use current team ratings when accuracy matters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
import unicodedata
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

from http_cache import (
    FOTMOB_HEADERS,
    PREDICTOR_HEADERS,
    api_football_headers,
    fetch_cached_json,
    fetch_cached_text,
    request_json,
)

from football_model_core import (  # noqa: E402
    TeamInput,
    MatchContext,
    ModelParams,
    poisson,
    logistic,
    safe_float,
    safe_optional_float,
    safe_optional_int,
    clamp,
    expected_goals,
    dixon_coles_tau,
    score_probability,
    favorite_confidence,
    shrink_probs,
    calibrate_probabilities,
    calibrate_outcome_probs,
    implied_probs_from_odds,
    blend_market_probs,
)

from football_context_signals import (  # noqa: E402
    ALLOWED_PLAYSTYLES,
    normalize_team_key,
    team_matches_context,
    impact_from_absences,
    player_value_to_impact,
    impact_from_player_status,
    competition_table_adjustment,
    market_value_elo_delta,
    tournament_context_adjustment,
    motivation_value,
    team_motivation_adjustment,
    group_stage_context_adjustment,
    motivation_elo_adjustment,
    fatigue_adjustment,
    playstyle_evidence_present,
    playstyle_signal,
    tactical_matchup_adjustment,
    climate_adaptation_adjustment,
    underdog_control_adjustment,
    recent_xg_matchup,
    recent_xg_blend_weight,
    blend_recent_xg,
)


# Seed values are practical placeholders, not a live ratings feed.
# Override them with --home-elo / --away-elo for current runs.
TEAM_ELO = {
    "germany": 1900,
    "deutschland": 1900,
    "德国": 1900,
    "curacao": 1525,
    "curaçao": 1525,
    "库拉索": 1525,
}

ELO_BASE_URL = "https://www.eloratings.net"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "worldcup_predictor"
API_FOOTBALL_BASE_URL = "https://v3.football.api-sports.io"
API_FOOTBALL_MIN_INTERVAL_SECONDS = 6.5
API_FOOTBALL_RETRIES = 3
API_FOOTBALL_BACKOFF_BASE_SECONDS = 2.0
API_FOOTBALL_THROTTLE_STATE = DEFAULT_CACHE_DIR / ".api_football_last_request"
_API_FOOTBALL_THROTTLE_LOCK = threading.Lock()
THROTTLE_STATE_REPLACE_RETRIES = 3
FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"
FOTMOB_BASE_URL = "https://www.fotmob.com/api"
THE_ODDS_API_WORLD_CUP_URL = "https://api.the-odds-api.com/v4/sports/soccer_fifa_world_cup/odds/?apiKey={api_key}&regions=eu&markets=h2h"
TEAM_ALIASES = {
    "德国": "DE",
    "germany": "DE",
    "deutschland": "DE",
    "库拉索": "CW",
    "curacao": "CW",
    "curaçao": "CW",
}
TEAM_METADATA_PATH = Path(__file__).resolve().parent / "worldcup_team_metadata.json"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PARAMS_PATH = PROJECT_ROOT / "configs" / "model_params_default.json"
ALLOWED_PLAYSTYLE_CONFIDENCE = {"low", "medium", "high"}
ALLOWED_MOTIVATIONS = {
    "normal",
    "must_win",
    "need_win",
    "draw_enough",
    "avoid_loss",
    "already_qualified",
    "qualified",
    "rotation",
    "rest",
    "heavy_rotation",
    "eliminated",
    "low_motivation",
}



def model_params_from_dict(data: dict) -> ModelParams:
    if isinstance(data.get("best_params"), dict):
        data = data["best_params"]
    defaults = ModelParams()
    return ModelParams(
        base_total_goals=safe_float(data.get("base_total_goals"), defaults.base_total_goals),
        home_advantage_elo=safe_float(data.get("home_advantage_elo"), defaults.home_advantage_elo),
        mismatch_boost_cap=safe_float(data.get("mismatch_boost_cap"), defaults.mismatch_boost_cap),
        mismatch_boost_divisor=max(1.0, safe_float(data.get("mismatch_boost_divisor"), defaults.mismatch_boost_divisor)),
        draw_multiplier=safe_float(data.get("draw_multiplier"), defaults.draw_multiplier),
        dixon_coles_rho=safe_float(data.get("dixon_coles_rho"), defaults.dixon_coles_rho),
        recent_xg_max_weight=clamp(
            safe_float(data.get("recent_xg_max_weight"), defaults.recent_xg_max_weight),
            0.0,
            1.0,
        ),
        recent_xg_full_sample=max(1, safe_optional_int(data.get("recent_xg_full_sample")) or defaults.recent_xg_full_sample),
        favorite_late_goal_elo_threshold=max(
            0.0,
            safe_float(data.get("favorite_late_goal_elo_threshold"), defaults.favorite_late_goal_elo_threshold),
        ),
        favorite_late_goal_xg=clamp(
            safe_float(data.get("favorite_late_goal_xg"), defaults.favorite_late_goal_xg),
            0.0,
            0.35,
        ),
        underdog_consolation_xg=clamp(
            safe_float(data.get("underdog_consolation_xg"), defaults.underdog_consolation_xg),
            0.0,
            0.20,
        ),
    )


def load_model_params_with_metadata(path: str | None = None) -> tuple[ModelParams, str, str, str | None]:
    params_path = Path(path) if path else DEFAULT_MODEL_PARAMS_PATH
    if not params_path.exists():
        if path:
            raise FileNotFoundError(f"Model params file not found: {params_path}")
        return ModelParams(), "default", "builtin:ModelParams", None
    raw = params_path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Model params file must contain a JSON object: {params_path}")
    return (
        model_params_from_dict(data),
        "loaded",
        str(params_path.resolve()),
        hashlib.sha256(raw).hexdigest(),
    )


def load_model_params(path: str | None = None) -> ModelParams:
    return load_model_params_with_metadata(path)[0]


def read_env_var(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            registry_value, _ = winreg.QueryValueEx(key, name)
        return str(registry_value) if registry_value else None
    except Exception:
        return None



def default_elo(name: str) -> float:
    key = name.strip().lower()
    if key in TEAM_ELO:
        return float(TEAM_ELO[key])
    return 1600.0


def load_team_metadata() -> dict:
    if not TEAM_METADATA_PATH.exists():
        return {"teams": []}
    return json.loads(TEAM_METADATA_PATH.read_text(encoding="utf-8"))


def metadata_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for row in load_team_metadata().get("teams", []):
        code = row.get("code")
        if not code:
            continue
        values = [
            code,
            row.get("english_name"),
            row.get("chinese_name"),
            row.get("news_search_name"),
            *(row.get("aliases") or []),
        ]
        for value in values:
            if value:
                aliases[str(value).strip().lower()] = code
    return aliases


def team_metadata_by_code() -> dict[str, dict]:
    return {
        row["code"]: row
        for row in load_team_metadata().get("teams", [])
        if row.get("code")
    }


def fetch_fotmob_json(endpoint: str, params: dict[str, str], cache_hours: float = 0.25) -> dict:
    query = urlencode({key: value for key, value in params.items() if value is not None})
    url = f"{FOTMOB_BASE_URL}/{endpoint}?{query}"
    cache_name = "fotmob_" + endpoint.replace("/", "_") + "_" + safe_cache_token(query) + ".json"
    return fetch_cached_json(
        url,
        DEFAULT_CACHE_DIR / cache_name,
        max_age_seconds=cache_hours * 3600,
        headers=FOTMOB_HEADERS,
        timeout=25,
        stale_if_error=True,
    )


def names_match(expected: str, candidate: str) -> bool:
    def normalized(value: str) -> str:
        decomposed = unicodedata.normalize("NFKD", value.casefold())
        return "".join(ch for ch in decomposed if not unicodedata.combining(ch) and ch.isalnum())

    expected_key = normalized(expected)
    candidate_key = normalized(candidate)
    if not expected_key or not candidate_key:
        return False
    if expected_key in candidate_key or candidate_key in expected_key:
        return True

    aliases: dict[str, str] = {}
    for row in load_team_metadata().get("teams", []):
        code = str(row.get("code") or "").upper()
        for value in [row.get("code"), row.get("english_name"), row.get("chinese_name"), row.get("news_search_name"), *(row.get("aliases") or [])]:
            if value:
                aliases[normalized(str(value))] = code
    return bool(aliases.get(expected_key) and aliases.get(expected_key) == aliases.get(candidate_key))


def fotmob_date(value: str | None = None) -> str:
    if value:
        compact = value.replace("-", "")[:8]
        if len(compact) == 8 and compact.isdigit():
            return compact
    return date.today().strftime("%Y%m%d")


def fotmob_find_match_id(
    home_team: str,
    away_team: str,
    match_date: str | None = None,
    cache_hours: float = 0.25,
) -> int | None:
    try:
        payload = fetch_fotmob_json("matches", {"date": fotmob_date(match_date)}, cache_hours)
        for league in payload.get("leagues") or []:
            for match in league.get("matches") or []:
                match_home = str((match.get("home") or {}).get("name", ""))
                match_away = str((match.get("away") or {}).get("name", ""))
                direct_match = names_match(home_team, match_home) and names_match(away_team, match_away)
                reverse_match = names_match(home_team, match_away) and names_match(away_team, match_home)
                if direct_match or reverse_match:
                    match_id = match.get("id")
                    return int(match_id) if match_id is not None else None
        print(f"Warning: FotMob match not found for {home_team} vs {away_team}", file=sys.stderr)
        return None
    except Exception as exc:
        print(f"Warning: FotMob match lookup failed for {home_team} vs {away_team}. Reason: {exc}", file=sys.stderr)
        return None


def fotmob_context(match_id: int | None, cache_hours: float = 0.25) -> dict:
    if not match_id:
        return {}
    try:
        payload = fetch_fotmob_json("matchDetails", {"matchId": str(match_id)}, cache_hours)
    except Exception as exc:
        print(f"Warning: FotMob match details lookup failed for matchId={match_id}. Reason: {exc}", file=sys.stderr)
        return {}

    content = payload.get("content") or {}
    lineup_data = content.get("lineup") or {}
    context: dict = {
        "source": "FotMob",
        "fixture_id": match_id,
        "fotmob_match_id": match_id,
        "lineups": [],
        "injuries": [],
    }

    has_actual_lineup = bool(lineup_data.get("hasActualLineup", False))
    for team in lineup_data.get("lineup") or []:
        starters = []
        for row in team.get("players") or []:
            for player in row or []:
                name = player.get("name")
                if isinstance(name, dict):
                    starters.append(name.get("fullName") or name.get("name"))
                elif name:
                    starters.append(name)
        starters = [name for name in starters if name]
        context["lineups"].append(
            {
                "team": team.get("teamName"),
                "formation": team.get("formation"),
                "start_xi_count": len(starters),
                "substitute_count": 0,
                "starters": starters,
                "has_actual_lineup": has_actual_lineup,
                "lineup_type": "confirmed" if has_actual_lineup else "predicted",
            }
        )

    for team_injuries in lineup_data.get("injuries") or []:
        team_name = team_injuries.get("teamName")
        for player in team_injuries.get("players") or []:
            context["injuries"].append(
                {
                    "team": team_name,
                    "player": player.get("name"),
                    "type": player.get("type"),
                    "reason": player.get("reason"),
                    "expected_return": player.get("expectedReturn"),
                }
            )
    return context


def fetch_the_odds_api(api_key: str, home_team: str, away_team: str) -> dict:
    """Return available odds or an explicit `_meta.status` failure result."""
    if not api_key:
        return {"_meta": {"source": "The Odds API", "status": "missing_key"}}
    try:
        url = THE_ODDS_API_WORLD_CUP_URL.format(api_key=api_key)
        events = request_json(url, headers=PREDICTOR_HEADERS, timeout=25)

        matched_event = False
        for event in events:
            event_home = str(event.get("home_team", ""))
            event_away = str(event.get("away_team", ""))
            direct_match = names_match(home_team, event_home) and names_match(away_team, event_away)
            reverse_match = names_match(home_team, event_away) and names_match(away_team, event_home)
            if not (direct_match or reverse_match):
                continue
            matched_event = True

            rows = []
            for bookmaker in event.get("bookmakers") or []:
                h2h_market = next((market for market in bookmaker.get("markets") or [] if market.get("key") == "h2h"), None)
                if not h2h_market:
                    continue
                odds = {"home_win": None, "draw": None, "away_win": None}
                for outcome in h2h_market.get("outcomes") or []:
                    name = str(outcome.get("name", ""))
                    price = safe_float(outcome.get("price"), 0.0)
                    if price <= 1.0:
                        continue
                    if name.strip().lower() in {"draw", "tie"}:
                        odds["draw"] = price
                    elif names_match(home_team, name):
                        odds["home_win"] = price
                    elif names_match(away_team, name):
                        odds["away_win"] = price
                if not all(value is not None for value in odds.values()):
                    continue
                raw_implied = {key: 1.0 / float(value) for key, value in odds.items()}
                overround = sum(raw_implied.values())
                if not 0.97 <= overround <= 1.30:
                    continue
                rows.append(
                    {
                        "bookmaker": bookmaker.get("key") or bookmaker.get("title"),
                        "probabilities": {key: value / overround for key, value in raw_implied.items()},
                    }
                )

            if not rows:
                continue
            labels = ("home_win", "draw", "away_win")
            medians = {label: statistics.median(row["probabilities"][label] for row in rows) for label in labels}
            mads = {
                label: statistics.median(abs(row["probabilities"][label] - medians[label]) for row in rows)
                for label in labels
            }
            filtered = [
                row
                for row in rows
                if all(
                    abs(row["probabilities"][label] - medians[label]) <= max(0.035, 4.0 * mads[label])
                    for label in labels
                )
            ]
            if len(filtered) < min(3, len(rows)):
                filtered = rows
            consensus = {label: statistics.median(row["probabilities"][label] for row in filtered) for label in labels}
            total = sum(consensus.values())
            consensus = {label: value / total for label, value in consensus.items()}
            return {
                **{label: 1.0 / consensus[label] for label in labels},
                "_meta": {
                    "source": "The Odds API",
                    "status": "available",
                    "aggregation": "median_normalized_implied_probability",
                    "bookmakers_total": len(rows),
                    "bookmakers_used": len(filtered),
                    "bookmakers_filtered": len(rows) - len(filtered),
                    "bookmaker_keys": [row["bookmaker"] for row in filtered],
                },
            }

        status = "no_valid_bookmakers" if matched_event else "event_not_found"
        print(f"Warning: The-Odds-API {status} for {home_team} vs {away_team}", file=sys.stderr)
        return {"_meta": {"source": "The Odds API", "status": status}}
    except Exception as exc:
        print(f"Warning: The-Odds-API lookup failed for {home_team} vs {away_team}. Reason: {exc}", file=sys.stderr)
        return {
            "_meta": {
                "source": "The Odds API",
                "status": "request_failed",
                "error_type": type(exc).__name__,
            }
        }


def load_elo_data(cache_hours: float = 12.0) -> dict:
    def fetch_elo_file(name: str) -> str:
        return fetch_cached_text(
            f"{ELO_BASE_URL}/{name}",
            DEFAULT_CACHE_DIR / name,
            max_age_seconds=cache_hours * 3600,
            headers=PREDICTOR_HEADERS,
            timeout=20,
            stale_if_error=True,
        )

    teams_tsv = fetch_elo_file("en.teams.tsv")
    world_tsv = fetch_elo_file("World.tsv")
    fixtures_tsv = fetch_elo_file("fixtures.tsv")

    teams = parse_team_names(teams_tsv)
    ratings = parse_world_ratings(world_tsv, teams)
    fixtures = parse_fixtures(fixtures_tsv, teams)
    aliases = build_aliases(teams)
    return {"teams": teams, "ratings": ratings, "fixtures": fixtures, "aliases": aliases}


def parse_team_names(tsv: str) -> dict[str, list[str]]:
    teams: dict[str, list[str]] = {}
    for raw in tsv.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        code = parts[0]
        if code.endswith("_loc"):
            continue
        teams[code] = [p for p in parts[1:] if p]
    return teams


def parse_world_ratings(tsv: str, teams: dict[str, list[str]]) -> dict[str, dict]:
    ratings: dict[str, dict] = {}
    for raw in tsv.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        if len(parts) < 4:
            continue
        try:
            rank = int(parts[0])
            code = parts[2]
            rating = float(parts[3])
        except ValueError:
            continue
        ratings[code] = {
            "rank": rank,
            "code": code,
            "name": teams.get(code, [code])[0],
            "elo": rating,
        }
    return ratings


def parse_fixtures(tsv: str, teams: dict[str, list[str]]) -> list[dict]:
    fixtures: list[dict] = []
    for raw in tsv.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        if len(parts) < 11:
            continue
        try:
            home_code = parts[3]
            away_code = parts[4]
            fixtures.append(
                {
                    "date": f"{parts[0]}-{parts[1]}-{parts[2]}",
                    "home_code": home_code,
                    "away_code": away_code,
                    "home": teams.get(home_code, [home_code])[0],
                    "away": teams.get(away_code, [away_code])[0],
                    "tournament": parts[5],
                    "venue": parts[6],
                    "home_rank": int(parts[7]),
                    "away_rank": int(parts[8]),
                    "home_elo": float(parts[9]),
                    "away_elo": float(parts[10]),
                }
            )
        except ValueError:
            continue
    return fixtures


def build_aliases(teams: dict[str, list[str]]) -> dict[str, str]:
    aliases = dict(TEAM_ALIASES)
    aliases.update(metadata_aliases())
    for code, names in teams.items():
        aliases[code.lower()] = code
        for name in names:
            aliases[name.strip().lower()] = code
    return aliases


def resolve_team_code(name: str, aliases: dict[str, str]) -> str | None:
    return aliases.get(name.strip().lower())


def find_fixture(home_code: str, away_code: str, fixtures: list[dict]) -> dict | None:
    for fixture in fixtures:
        if fixture["home_code"] == home_code and fixture["away_code"] == away_code:
            return fixture
        if fixture["home_code"] == away_code and fixture["away_code"] == home_code:
            return fixture
    return None


def resolve_from_world_elo(
    home_name: str,
    away_name: str,
    use_world_elo: bool,
    cache_hours: float,
) -> tuple[TeamInput | None, TeamInput | None, dict | None]:
    if not use_world_elo:
        return None, None, None

    data = load_elo_data(cache_hours)
    home_code = resolve_team_code(home_name, data["aliases"])
    away_code = resolve_team_code(away_name, data["aliases"])
    if not home_code or not away_code:
        home_rating = data["ratings"].get(home_code) if home_code else None
        away_rating = data["ratings"].get(away_code) if away_code else None
        source = {
            "source": "World Football Elo World.tsv partial",
            "home_code": home_code,
            "away_code": away_code,
            "home_rank": home_rating.get("rank") if home_rating else None,
            "away_rank": away_rating.get("rank") if away_rating else None,
            "missing": [name for name, code in ((home_name, home_code), (away_name, away_code)) if not code],
        }
        return (
            TeamInput(data["teams"].get(home_code, [home_name])[0], home_rating["elo"], code=home_code) if home_rating else None,
            TeamInput(data["teams"].get(away_code, [away_name])[0], away_rating["elo"], code=away_code) if away_rating else None,
            source,
        )

    fixture = find_fixture(home_code, away_code, data["fixtures"])
    if fixture:
        home_is_listed_home = fixture["home_code"] == home_code
        home_elo = fixture["home_elo"] if home_is_listed_home else fixture["away_elo"]
        away_elo = fixture["away_elo"] if home_is_listed_home else fixture["home_elo"]
        source = {
            "source": "World Football Elo fixtures.tsv",
            "date": fixture["date"],
            "tournament": fixture["tournament"],
            "venue": fixture["venue"],
            "home_code": home_code,
            "away_code": away_code,
            "home_rank": fixture["home_rank"] if home_is_listed_home else fixture["away_rank"],
            "away_rank": fixture["away_rank"] if home_is_listed_home else fixture["home_rank"],
        }
    else:
        home_rating = data["ratings"].get(home_code)
        away_rating = data["ratings"].get(away_code)
        if not home_rating or not away_rating:
            raise ValueError("Resolved team code, but rating was not found in World.tsv")
        home_elo = home_rating["elo"]
        away_elo = away_rating["elo"]
        source = {
            "source": "World Football Elo World.tsv",
            "home_code": home_code,
            "away_code": away_code,
            "home_rank": home_rating["rank"],
            "away_rank": away_rating["rank"],
        }

    home_display = data["teams"].get(home_code, [home_name])[0]
    away_display = data["teams"].get(away_code, [away_name])[0]
    return (
        TeamInput(home_display, home_elo, code=home_code),
        TeamInput(away_display, away_elo, code=away_code),
        source,
    )


def probability_percentages(probabilities: dict[str, float]) -> dict[str, str]:
    return {key: pct(probabilities.get(key, 0.0)) for key in ("home_win", "draw", "away_win")}


def preblend_input_quality(context: MatchContext | None, elo_status: str | None, params_status: str) -> dict:
    """Classify model-input completeness without depending on blended output."""
    summary = context.summary if context and context.summary else {}
    recent = summary.get("recent_xg_context") or summary.get("recent_true_xg_context") or {}
    api_context = summary.get("api_context") or {}
    lineups = api_context.get("lineups") or []
    complete_lineups = [row for row in lineups if safe_float(row.get("start_xi_count"), 0.0) >= 11]
    confirmed_lineups = [row for row in complete_lineups if str(row.get("lineup_type", "")).lower() == "confirmed"]
    signals = {
        "elo_resolved": (elo_status or "resolved") not in {"default_blocked", "missing"},
        "recent_xg_complete": safe_float(recent.get("home_weight"), 0.0) > 0 and safe_float(recent.get("away_weight"), 0.0) > 0,
        "lineups_confirmed": len(confirmed_lineups) >= 2,
        "params_loaded": params_status == "loaded",
    }
    missing = [name for name, available in signals.items() if not available]
    if not signals["elo_resolved"]:
        tier = "very_low"
    elif not missing:
        tier = "high"
    elif len(missing) <= 2:
        tier = "medium"
    else:
        tier = "low"
    return {"tier": tier, "signals": signals, "missing_signals": missing}


def dynamic_market_weight_shadow(
    model_probs: dict[str, float],
    market_probs: dict | None,
    context: MatchContext | None,
    baseline_market_weight: float,
    elo_status: str | None,
    params_status: str,
) -> dict:
    quality = preblend_input_quality(context, elo_status, params_status)
    proposed_weights = {"high": 0.20, "medium": 0.30, "low": 0.40, "very_low": 0.50}
    proposed_weight = proposed_weights[quality["tier"]]
    candidate = blend_market_probs(model_probs, market_probs, proposed_weight) if market_probs else None
    return {
        "mode": "shadow",
        "status": "candidate_available" if candidate else "market_unavailable",
        "applied_to_production": False,
        "baseline_market_weight": round(clamp(baseline_market_weight, 0.0, 0.50), 3),
        "proposed_market_weight": proposed_weight,
        "preblend_input_quality": quality,
        "candidate_probabilities_float": (
            {key: round(float(candidate[key]), 6) for key in ("home_win", "draw", "away_win")} if candidate else None
        ),
        "candidate_probabilities": probability_percentages(candidate) if candidate else None,
    }


def build_lineup_shadow_prediction(base_prediction: dict, lineup_projection: dict) -> dict:
    from lineup_shadow import build_lineup_shadow_prediction as _build_lineup_shadow_prediction

    return _build_lineup_shadow_prediction(base_prediction, lineup_projection)


def context_news_status(context: MatchContext | None) -> str:
    if not context or not context.summary:
        return "missing"
    manual = context.summary.get("manual_context") or {}
    mode = str((manual.get("match") or {}).get("news_impact_mode", "")).strip().lower()
    if mode == "review-only":
        return "review_only"
    if mode == "conservative":
        return "conservative"
    return "missing"


def probability_winner(probabilities: dict[str, float] | None) -> str | None:
    if not probabilities:
        return None
    return max(("home_win", "draw", "away_win"), key=lambda key: safe_float(probabilities.get(key), 0.0))


def data_quality_report(
    context: MatchContext | None,
    live_odds: dict | None,
    model_probabilities: dict[str, float],
    market_probabilities: dict | None,
    favorite_gap: float,
    elo_status: str | None = None,
    params_status: str = "default",
    probability_status: str = "raw",
) -> dict:
    summary = context.summary if context and context.summary else {}
    api_context = summary.get("api_context") or {}
    manual_context = summary.get("manual_context") or {}
    recent_context = summary.get("recent_xg_context") or summary.get("recent_true_xg_context") or {}
    home_weight = safe_float(recent_context.get("home_weight"), 0.0)
    away_weight = safe_float(recent_context.get("away_weight"), 0.0)
    if home_weight > 0 and away_weight > 0:
        recent_xg_status = "available"
    elif home_weight > 0 or away_weight > 0:
        recent_xg_status = "partial"
    else:
        recent_xg_status = "missing"

    lineups = api_context.get("lineups") or []
    complete_lineups = [row for row in lineups if safe_float(row.get("start_xi_count"), 0.0) >= 11]
    confirmed_lineups = [row for row in complete_lineups if str(row.get("lineup_type", "")).lower() == "confirmed"]
    lineup_confirmed = len(confirmed_lineups) >= 2
    predicted_lineup = len(complete_lineups) >= 2 and not lineup_confirmed
    if lineup_confirmed:
        lineup_status = "confirmed"
    elif predicted_lineup:
        lineup_status = "predicted"
    elif lineups:
        lineup_status = "partial"
    else:
        lineup_status = "not_confirmed"

    manual_home = manual_context.get("home") or {}
    manual_away = manual_context.get("away") or {}
    has_manual_injury = bool(
        manual_home.get("absences")
        or manual_away.get("absences")
        or manual_home.get("player_status")
        or manual_away.get("player_status")
        or manual_home.get("players")
        or manual_away.get("players")
    )
    has_api_injury = bool(api_context.get("injuries"))
    if has_api_injury or has_manual_injury:
        injury_status = "available"
    elif context_news_status(context) != "missing":
        injury_status = "partial"
    else:
        injury_status = "missing"

    odds_meta = (live_odds or {}).get("_meta") if isinstance(live_odds, dict) else None
    odds_status = "available" if market_probabilities else str((odds_meta or {}).get("status") or "missing")
    news_status = context_news_status(context)
    resolved_elo_status = elo_status or "resolved"
    model_direction = probability_winner(model_probabilities)
    market_direction = probability_winner(market_probabilities)
    market_aligned = bool(not market_direction or model_direction == market_direction)

    has_calibrated = probability_status == "calibrated"
    if resolved_elo_status in {"default_blocked", "missing"}:
        grade = "D"
    elif recent_xg_status == "missing" and params_status == "default":
        grade = "D"
    elif recent_xg_status == "available" and params_status == "loaded" and has_calibrated and favorite_gap >= 0.18:
        grade = "A"
    elif recent_xg_status in {"available", "partial"} and has_calibrated and favorite_gap >= 0.10:
        grade = "B"
    else:
        grade = "C"

    # A strong model signal is still review-grade evidence when the market's
    # most likely outcome points in a different direction.
    if not market_aligned and grade in {"A", "B"}:
        grade = "C"

    return {
        "elo_status": resolved_elo_status,
        "recent_xg_status": recent_xg_status,
        "lineup_status": lineup_status,
        "lineup_confirmed": lineup_confirmed,
        "lineup_team_count": len(lineups),
        "lineup_complete_team_count": len(complete_lineups),
        "injury_status": injury_status,
        "odds_status": odds_status,
        "news_status": news_status,
        "params_status": params_status,
        "probability_status": probability_status,
        "confidence_grade": grade,
        "model_market_direction_aligned": market_aligned,
    }


def publication_decision(data_quality: dict | None, api_status: str | None = None) -> dict:
    quality = data_quality or {}
    grade = str(quality.get("confidence_grade") or "D").upper()
    recent_xg_status = str(quality.get("recent_xg_status") or "missing")
    lineup_status = str(quality.get("lineup_status") or "not_confirmed")
    odds_status = str(quality.get("odds_status") or "missing")
    market_aligned = quality.get("model_market_direction_aligned") is not False
    normalized_api_status = str(api_status or "missing").lower()
    reasons: list[str] = []

    if grade == "D":
        reasons.append("confidence_grade_d")
    if lineup_status != "confirmed" and (
        "missing_key" in normalized_api_status or "not_found" in normalized_api_status
    ):
        reasons.append("confirmed_lineup_unavailable")
    if recent_xg_status == "missing" and lineup_status != "confirmed" and odds_status != "available":
        reasons.append("three_live_layers_missing")

    if reasons:
        status = "draft_only"
    elif grade == "C" or not market_aligned:
        status = "review_required"
        if grade == "C":
            reasons.append("confidence_grade_c")
        if not market_aligned:
            reasons.append("model_market_direction_conflict")
    else:
        status = "publishable"

    return {"status": status, "reasons": reasons}


def score_recommendation(result: dict) -> dict:
    top_scores = [row for row in (result.get("top_scores") or []) if isinstance(row, dict) and row.get("score")]
    primary = dict(top_scores[0]) if top_scores else None
    alternatives = [dict(row) for row in top_scores[1:4]]
    probs = result.get("probabilities_float") or result.get("blended_probabilities_float") or {}
    labels = {"home_win": "主队方向", "draw": "平局方向", "away_win": "客队方向"}
    outcome = max(labels, key=lambda key: safe_float(probs.get(key), 0.0)) if probs else None
    draw_probability = safe_float(probs.get("draw"), 0.0)
    favorite_probability = max((safe_float(probs.get(key), 0.0) for key in labels), default=0.0)
    quality = result.get("data_quality") or {}
    attention: list[str] = []
    level = "常规"
    draw_risk_flag = False

    primary_score = str((primary or {}).get("score") or "")
    try:
        primary_home, primary_away = (int(value) for value in primary_score.split("-", 1))
    except (TypeError, ValueError):
        primary_home = primary_away = -1

    if primary_home == primary_away and outcome and outcome != "draw":
        attention.append(f"重点防平：胜负方向偏{labels[outcome]}，但最高单一比分是{primary_score}。")
        level = "重点"
        draw_risk_flag = True
    elif draw_probability >= 0.28:
        attention.append(f"重点防平：平局概率为{draw_probability * 100:.1f}%。")
        level = "重点"
        draw_risk_flag = True

    wide_scores = []
    for row in top_scores[:4]:
        try:
            home_goals, away_goals = (int(value) for value in str(row.get("score")).split("-", 1))
        except (TypeError, ValueError):
            continue
        if abs(home_goals - away_goals) >= 3:
            wide_scores.append(str(row.get("score")))
    if favorite_probability >= 0.70 and wide_scores:
        attention.append(f"注意比分扩大路径：{' / '.join(wide_scores)}。")
        if level == "常规":
            level = "注意"

    missing_layers = []
    if quality.get("lineup_status") != "confirmed":
        missing_layers.append("首发未确认")
    if quality.get("recent_xg_status") == "missing":
        missing_layers.append("近期xG缺失")
    if quality.get("odds_status") != "available":
        missing_layers.append("赔率缺失")
    if missing_layers:
        attention.append(f"数据注意：{'、'.join(missing_layers)}。")
        if level == "常规":
            level = "注意"

    return {
        "primary_score": primary,
        "alternative_scores": alternatives,
        "attention_level": level,
        "special_attention": attention,
        "draw_risk_flag": draw_risk_flag,
        "direction_confidence": "reduced" if draw_risk_flag else "normal",
    }


def apply_recommendation_publication_gate(result: dict) -> None:
    """Make draw-risk actionable without changing any model probability."""
    recommendation = result.get("score_recommendation") or {}
    if not recommendation.get("draw_risk_flag"):
        return
    quality = result.setdefault("data_quality", {})
    if quality.get("publication_status") == "publishable":
        quality["publication_status"] = "review_required"
    reasons = quality.setdefault("publication_reasons", [])
    if "draw_risk_flag" not in reasons:
        reasons.append("draw_risk_flag")


def build_market_value_analysis(live_odds: dict | None, home_win: float, draw: float, away_win: float) -> dict | None:
    if not live_odds:
        return None

    probabilities = {
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
    }
    favorite_market = max(probabilities.items(), key=lambda item: item[1])[0]
    favorite_probability = probabilities[favorite_market]
    strong_favorite = favorite_probability >= 0.70
    ev = {}
    value_options = []
    risk_options = []
    for key, probability in probabilities.items():
        odds = safe_float(live_odds.get(key), 0.0)
        option_ev = probability * odds - 1.0 if odds > 0 else None
        ev[key] = round(option_ev, 4) if option_ev is not None else None
        if option_ev is not None and option_ev > 0.03:
            option = {
                "market": key,
                "probability": pct(probability),
                "odds": odds,
                "ev": round(option_ev, 4),
            }
            if strong_favorite and key != favorite_market:
                option["value_bet"] = False
                option["risk_alert"] = True
                option["note"] = "Strong favorite filter: treat non-favorite +EV as upset-risk signal only."
                risk_options.append(option)
            else:
                option["value_bet"] = True
                option["risk_alert"] = False
                value_options.append(option)

    return {
        "live_odds": {
            "home_win": safe_float(live_odds.get("home_win"), 0.0),
            "draw": safe_float(live_odds.get("draw"), 0.0),
            "away_win": safe_float(live_odds.get("away_win"), 0.0),
        },
        "ev": ev,
        "value_bet": bool(value_options),
        "value_options": value_options,
        "risk_alert": bool(risk_options),
        "risk_options": risk_options,
        "favorite_market": favorite_market,
        "favorite_probability": pct(favorite_probability),
        "strong_favorite_filter_applied": strong_favorite,
        "formula": "EV=(model_probability*decimal_odds)-1.0",
        "threshold": 0.03,
    }


def predict(
    home: TeamInput,
    away: TeamInput,
    neutral: bool,
    max_goals: int = 10,
    context: MatchContext | None = None,
    poisson_model: str = "blend",
    dixon_coles_rho: float | None = None,
    draw_multiplier: float | None = None,
    live_odds: dict | None = None,
    market_weight: float = 0.20,
    params: ModelParams | None = None,
    model_params: ModelParams | None = None,
    elo_status: str | None = None,
    params_status: str = "default",
) -> dict:
    context = context or MatchContext()
    model_params = params or model_params or ModelParams()
    home_xg, away_xg = expected_goals(
        home,
        away,
        neutral=neutral,
        params=model_params,
        context=context,
    )

    home_xg = blend_recent_xg(home_xg, context.home_recent_xg, context.home_recent_xg_weight)
    away_xg = blend_recent_xg(away_xg, context.away_recent_xg, context.away_recent_xg_weight)

    rho = context.dixon_coles_rho + model_params.dixon_coles_rho if dixon_coles_rho is None else dixon_coles_rho
    draw_boost = context.draw_probability_multiplier * model_params.draw_multiplier if draw_multiplier is None else draw_multiplier
    rho = clamp(rho, -0.18, 0.18)
    draw_boost = clamp(draw_boost, 0.70, 1.45)

    raw_scores: list[tuple[int, int, float]] = []

    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p = score_probability(h, a, home_xg, away_xg, poisson_model, rho)
            if h == a:
                p *= draw_boost
            raw_scores.append((h, a, p))

    mass_before_normalization = sum(p for _, _, p in raw_scores)
    scores = [(h, a, p / mass_before_normalization) for h, a, p in raw_scores if mass_before_normalization > 0]
    matrix: list[list[float]] = [[0.0 for _ in range(max_goals + 1)] for _ in range(max_goals + 1)]
    home_win = draw = away_win = over_25 = btts = 0.0
    for h, a, p in scores:
        matrix[h][a] = p
        if h > a:
            home_win += p
        elif h == a:
            draw += p
        else:
            away_win += p
        if h + a > 2.5:
            over_25 += p
        if h > 0 and a > 0:
            btts += p

    top_scores = sorted(scores, key=lambda item: item[2], reverse=True)[:5]
    raw_probabilities = {
        "home_win": home_win,
        "draw": draw,
        "away_win": away_win,
    }
    calibrated_probabilities = calibrate_outcome_probs(raw_probabilities)
    market_implied_probabilities = implied_probs_from_odds(live_odds)
    blended_probabilities = blend_market_probs(calibrated_probabilities, market_implied_probabilities, market_weight)
    market_weight_shadow = dynamic_market_weight_shadow(
        calibrated_probabilities,
        market_implied_probabilities,
        context,
        market_weight,
        elo_status,
        params_status,
    )
    output_probabilities = blended_probabilities if market_implied_probabilities else calibrated_probabilities
    probability_status = "calibrated" if calibrated_probabilities else "raw"
    favorite_probability = max(output_probabilities.values())
    second_probability = sorted(output_probabilities.values(), reverse=True)[1]
    favorite_gap = favorite_probability - second_probability
    top_score_probability = top_scores[0][2] if top_scores else 0.0
    result = {
        "match": f"{home.name} vs {away.name}",
        "inputs": {
            "home_elo": home.elo,
            "away_elo": away.elo,
            "home_code": home.code,
            "away_code": away.code,
            "neutral": neutral,
        },
        "context_adjustments": context.summary if context and context.summary else None,
        "news_status": context_news_status(context),
        "expected_goals": {
            "home": round(home_xg, 3),
            "away": round(away_xg, 3),
        },
        "probabilities": probability_percentages(output_probabilities),
        "probabilities_float": {
            key: round(float(output_probabilities.get(key, 0.0)), 6)
            for key in ("home_win", "draw", "away_win")
        },
        "model_probabilities": probability_percentages(calibrated_probabilities),
        "raw_probabilities": probability_percentages(raw_probabilities),
        "calibrated_probabilities": probability_percentages(calibrated_probabilities),
        "calibrated_probabilities_float": {
            key: round(float(calibrated_probabilities.get(key, 0.0)), 6)
            for key in ("home_win", "draw", "away_win")
        },
        "market_implied_probabilities": (
            probability_percentages(market_implied_probabilities) if market_implied_probabilities else None
        ),
        "market_data": (live_odds or {}).get("_meta") if isinstance(live_odds, dict) else None,
        "dynamic_market_weight_shadow": market_weight_shadow,
        "blended_probabilities": probability_percentages(blended_probabilities),
        "blended_probabilities_float": {
            key: round(float(blended_probabilities.get(key, 0.0)), 6)
            for key in ("home_win", "draw", "away_win")
        },
        "over_under_2_5": {
            "over": pct(over_25),
            "under": pct(1.0 - over_25),
        },
        "btts": {
            "yes": pct(btts),
            "no": pct(1.0 - btts),
        },
        "top_scores": [
            {"score": f"{h}-{a}", "probability": pct(p)}
            for h, a, p in top_scores
        ],
        "multi_factor_view": {
            "favorite_probability": pct(favorite_probability),
            "favorite_gap_vs_second": pct(favorite_gap),
            "top_score_probability": pct(top_score_probability),
            "confidence": favorite_confidence(
                output_probabilities["home_win"],
                output_probabilities["draw"],
                output_probabilities["away_win"],
                top_score_probability,
            ),
            "low_score_draws": {
                "0-0": pct(matrix[0][0]),
                "1-1": pct(matrix[1][1]),
            },
            "upset_or_resistance_paths": [
                {"score": f"{h}-{a}", "probability": pct(p)}
                for h, a, p in sorted(
                    [
                        item
                        for item in scores
                        if (item[0] <= item[1] if home_win >= away_win else item[1] <= item[0])
                    ],
                    key=lambda item: item[2],
                    reverse=True,
                )[:5]
            ],
        },
        "model_details": {
            "poisson_model": poisson_model,
            "dixon_coles_rho": round(rho, 3),
            "draw_probability_multiplier": round(draw_boost, 3),
            "market_weight": round(clamp(market_weight, 0.0, 0.50), 3),
            "score_mass_before_normalization": round(mass_before_normalization, 6),
            "params": {
                "base_total_goals": model_params.base_total_goals,
                "home_advantage_elo": model_params.home_advantage_elo,
                "mismatch_boost_cap": model_params.mismatch_boost_cap,
                "mismatch_boost_divisor": model_params.mismatch_boost_divisor,
                "draw_multiplier": model_params.draw_multiplier,
                "dixon_coles_rho": model_params.dixon_coles_rho,
                "recent_xg_max_weight": model_params.recent_xg_max_weight,
                "recent_xg_full_sample": model_params.recent_xg_full_sample,
                "favorite_late_goal_elo_threshold": model_params.favorite_late_goal_elo_threshold,
                "favorite_late_goal_xg": model_params.favorite_late_goal_xg,
                "underdog_consolation_xg": model_params.underdog_consolation_xg,
            },
            "formulas": {
                "poisson": "P(k;lambda)=exp(-lambda)*lambda^k/k!",
                "independent_score": "P(H=h,A=a)=Poisson(h,home_xG)*Poisson(a,away_xG)",
                "dixon_coles_low_score": "P_dc=P_independent*tau(h,a,home_xG,away_xG,rho), then renormalize",
            },
        },
        "xhs_copy": build_xhs_copy(
            home.name,
            away.name,
            home_xg,
            away_xg,
            top_scores,
            output_probabilities["home_win"],
            output_probabilities["draw"],
            output_probabilities["away_win"],
        ),
    }
    market_value_analysis = build_market_value_analysis(
        live_odds if market_implied_probabilities else None,
        calibrated_probabilities["home_win"],
        calibrated_probabilities["draw"],
        calibrated_probabilities["away_win"],
    )
    if market_value_analysis:
        result["market_value_analysis"] = market_value_analysis
    result["data_quality"] = data_quality_report(
        context,
        live_odds,
        calibrated_probabilities,
        market_implied_probabilities,
        favorite_gap,
        elo_status=elo_status,
        params_status=params_status,
        probability_status=probability_status,
    )
    return result


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def load_context_file(path: str | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require_numeric(value: object, field_path: str, errors: list[str]) -> None:
    if safe_optional_float(value) is None:
        errors.append(f"{field_path} must be numeric")


def require_positive_int(value: object, field_path: str, errors: list[str]) -> None:
    parsed = safe_optional_float(value)
    if parsed is None or int(parsed) != parsed or int(parsed) <= 0:
        errors.append(f"{field_path} must be a positive integer")


def validate_team_context(team_data: dict, side: str, errors: list[str]) -> None:
    if not isinstance(team_data, dict):
        errors.append(f"{side} must be an object")
        return

    if "rest_days" in team_data:
        require_numeric(team_data.get("rest_days"), f"{side}.rest_days", errors)

    if "playstyle" in team_data:
        playstyle = str(team_data.get("playstyle", "")).strip().lower()
        if playstyle not in ALLOWED_PLAYSTYLES:
            errors.append(f"{side}.playstyle must be one of {sorted(ALLOWED_PLAYSTYLES)}")
    if "playstyle_confidence" in team_data:
        confidence = str(team_data.get("playstyle_confidence", "")).strip().lower()
        if confidence not in ALLOWED_PLAYSTYLE_CONFIDENCE:
            errors.append(f"{side}.playstyle_confidence must be one of {sorted(ALLOWED_PLAYSTYLE_CONFIDENCE)}")
    if "playstyle_evidence" in team_data and not isinstance(team_data.get("playstyle_evidence"), (str, list, dict)):
        errors.append(f"{side}.playstyle_evidence must be a string, list, or object")

    for field in ("recent_xg_for", "recent_xg_against", "recent_true_xg"):
        if field in team_data:
            require_numeric(team_data.get(field), f"{side}.{field}", errors)

    if "recent_xg_matches" in team_data:
        require_positive_int(team_data.get("recent_xg_matches"), f"{side}.recent_xg_matches", errors)

    for field in ("market_value_eur", "squad_market_value_eur", "team_market_value_eur"):
        if field in team_data:
            require_numeric(team_data.get(field), f"{side}.{field}", errors)

    standings = team_data.get("standings")
    if standings is not None:
        if not isinstance(standings, dict):
            errors.append(f"{side}.standings must be an object")
        else:
            for field in ("position", "rank", "played", "points", "goal_difference", "goals_for", "goals_against"):
                if field in standings:
                    require_numeric(standings.get(field), f"{side}.standings.{field}", errors)

    for list_field in ("shooters", "scorers", "assists", "assistants"):
        rows = team_data.get(list_field)
        if rows is None:
            continue
        if not isinstance(rows, list):
            errors.append(f"{side}.{list_field} must be a list")
            continue
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                errors.append(f"{side}.{list_field}[{index}] must be an object")
                continue
            for field in ("rank", "goals", "assists", "minutes", "starts"):
                if field in row:
                    require_numeric(row.get(field), f"{side}.{list_field}[{index}].{field}", errors)

    for field in ("motivation", "motivation_status"):
        if field in team_data:
            motivation = motivation_value(str(team_data.get(field, "")))
            if motivation not in ALLOWED_MOTIVATIONS:
                errors.append(f"{side}.{field} must be one of {sorted(ALLOWED_MOTIVATIONS)}")

    players = team_data.get("player_status") or team_data.get("players") or []
    if players and not isinstance(players, list):
        errors.append(f"{side}.player_status must be a list")
        return
    for index, player in enumerate(players):
        if not isinstance(player, dict):
            errors.append(f"{side}.player_status[{index}] must be an object")
            continue
        for field in ("market_value_eur", "value_eur", "market_value"):
            if field in player:
                require_numeric(player.get(field), f"{side}.player_status[{index}].{field}", errors)


def validate_context(context_data: dict) -> None:
    if not context_data:
        return
    if not isinstance(context_data, dict):
        raise ValueError("Context must be a JSON object")
    errors: list[str] = []
    for side in ("home", "away"):
        if side in context_data:
            validate_team_context(context_data.get(side) or {}, side, errors)
    if errors:
        raise ValueError("Invalid context:\n- " + "\n- ".join(errors))


def safe_cache_token(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def wait_for_api_football_slot(
    min_interval_seconds: float = API_FOOTBALL_MIN_INTERVAL_SECONDS,
    state_path: Path = API_FOOTBALL_THROTTLE_STATE,
) -> None:
    """Keep live API-Football requests spaced across sequential batch subprocesses."""
    if min_interval_seconds <= 0:
        return

    with _API_FOOTBALL_THROTTLE_LOCK:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        last_request = 0.0
        try:
            last_request = float(state_path.read_text(encoding="utf-8").strip())
        except (FileNotFoundError, ValueError, OSError):
            pass

        now = time.time()
        elapsed = max(0.0, now - last_request)
        delay = max(0.0, min_interval_seconds - elapsed)
        if delay:
            time.sleep(delay)

        request_started = time.time()
        temporary_path = state_path.with_name(f"{state_path.name}.{os.getpid()}.tmp")
        try:
            temporary_path.write_text(f"{request_started:.6f}", encoding="utf-8")
            replace_throttle_state(temporary_path, state_path)
        finally:
            temporary_path.unlink(missing_ok=True)


def replace_throttle_state(source: Path, target: Path) -> None:
    for attempt in range(THROTTLE_STATE_REPLACE_RETRIES):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == THROTTLE_STATE_REPLACE_RETRIES - 1:
                raise
            # ponytail: Windows can briefly lock this shared state file; retry before failing the whole batch.
            time.sleep(0.1 * (attempt + 1))


def api_football_get(endpoint: str, api_key: str, params: dict[str, str], cache_hours: float) -> dict:
    query = urlencode({key: value for key, value in params.items() if value is not None})
    url = f"{API_FOOTBALL_BASE_URL}/{endpoint}?{query}"
    cache_name = "api_football_" + endpoint.replace("/", "_") + "_" + safe_cache_token(query) + ".json"
    return fetch_cached_json(
        url,
        DEFAULT_CACHE_DIR / cache_name,
        max_age_seconds=cache_hours * 3600,
        headers=api_football_headers(api_key),
        timeout=25,
        stale_if_error=True,
        retries=API_FOOTBALL_RETRIES,
        retry_http_statuses=(429,),
        backoff_base_seconds=API_FOOTBALL_BACKOFF_BASE_SECONDS,
        before_request=wait_for_api_football_slot,
    )


def api_football_find_fixture(
    api_key: str | None,
    home_team: str,
    away_team: str,
    match_date: str | None = None,
    timezone: str = "Asia/Shanghai",
    cache_hours: float = 0.25,
) -> int | None:
    if not api_key:
        return None

    candidate_dates = []
    if match_date:
        target_day = date.fromisoformat(match_date[:10])
        # Prefer the requested local date. Only use adjacent dates as fallbacks
        # for provider/time-zone boundary mismatches.
        candidate_dates.extend(
            [
                target_day.isoformat(),
                (target_day - timedelta(days=1)).isoformat(),
                (target_day + timedelta(days=1)).isoformat(),
            ]
        )
    else:
        today = date.today()
        candidate_dates.extend([today.isoformat(), (today + timedelta(days=1)).isoformat()])

    try:
        for candidate_date in candidate_dates:
            payload = api_football_get(
                "fixtures",
                api_key,
                {"date": candidate_date, "timezone": timezone},
                cache_hours,
            )
            for item in payload.get("response") or []:
                fixture_home = str(item.get("teams", {}).get("home", {}).get("name", ""))
                fixture_away = str(item.get("teams", {}).get("away", {}).get("name", ""))
                direct_match = names_match(home_team, fixture_home) and names_match(away_team, fixture_away)
                reverse_match = names_match(home_team, fixture_away) and names_match(away_team, fixture_home)
                if direct_match or reverse_match:
                    fixture_id = item.get("fixture", {}).get("id")
                    return int(fixture_id) if fixture_id is not None else None
        print(f"Warning: API-Football fixture not found for {home_team} vs {away_team}", file=sys.stderr)
        return None
    except Exception as exc:
        print(f"Warning: API-Football fixture lookup failed for {home_team} vs {away_team}. Reason: {exc}", file=sys.stderr)
        return None


def api_football_context(api_key: str | None, fixture_id: int | None, cache_hours: float) -> dict:
    if not api_key or not fixture_id:
        return {}

    context: dict = {"source": "API-Football", "fixture_id": fixture_id}
    fixture = api_football_get("fixtures", api_key, {"id": str(fixture_id)}, cache_hours)
    injuries = api_football_get("injuries", api_key, {"fixture": str(fixture_id)}, cache_hours)
    lineups = api_football_get("fixtures/lineups", api_key, {"fixture": str(fixture_id)}, cache_hours)

    if fixture.get("response"):
        item = fixture["response"][0]
        context["fixture"] = {
            "date": item.get("fixture", {}).get("date"),
            "status": item.get("fixture", {}).get("status", {}),
            "venue": item.get("fixture", {}).get("venue", {}),
            "league": item.get("league", {}),
            "teams": item.get("teams", {}),
        }

    injury_rows = injuries.get("response") or []
    context["injuries"] = [
        {
            "team": row.get("team", {}).get("name"),
            "player": row.get("player", {}).get("name"),
            "type": row.get("player", {}).get("type"),
            "reason": row.get("player", {}).get("reason"),
        }
        for row in injury_rows
    ]

    lineup_rows = lineups.get("response") or []
    context["lineups"] = [
        {
            "team": row.get("team", {}).get("name"),
            "formation": row.get("formation"),
            "start_xi_count": len(row.get("startXI") or []),
            "substitute_count": len(row.get("substitutes") or []),
            "starters": [
                {
                    "player_id": (player_row.get("player") or {}).get("id"),
                    "player_name": (player_row.get("player") or {}).get("name"),
                    "role": (player_row.get("player") or {}).get("pos"),
                }
                for player_row in row.get("startXI") or []
                if isinstance(player_row, dict) and isinstance(player_row.get("player"), dict)
            ],
            "substitutes": [
                {
                    "player_id": (player_row.get("player") or {}).get("id"),
                    "player_name": (player_row.get("player") or {}).get("name"),
                    "role": (player_row.get("player") or {}).get("pos"),
                }
                for player_row in row.get("substitutes") or []
                if isinstance(player_row, dict) and isinstance(player_row.get("player"), dict)
            ],
            "lineup_type": "confirmed",
        }
        for row in lineup_rows
    ]
    return context


def football_data_get(endpoint: str, api_key: str, params: dict[str, str], cache_hours: float) -> dict:
    query = urlencode({key: value for key, value in params.items() if value is not None})
    url = f"{FOOTBALL_DATA_BASE_URL}/{endpoint.lstrip('/')}" + (f"?{query}" if query else "")
    cache_name = "football_data_" + endpoint.replace("/", "_") + "_" + safe_cache_token(query or "all") + ".json"
    return fetch_cached_json(
        url,
        DEFAULT_CACHE_DIR / cache_name,
        max_age_seconds=cache_hours * 3600,
        headers={**PREDICTOR_HEADERS, "X-Auth-Token": api_key},
        timeout=25,
        stale_if_error=True,
    )


def football_data_find_match(
    api_key: str | None,
    home_team: str,
    away_team: str,
    match_date: str | None,
    cache_hours: float = 0.25,
) -> int | None:
    if not api_key or not match_date:
        return None
    day = date.fromisoformat(match_date[:10])
    candidate_days = [(day + timedelta(days=offset)).isoformat() for offset in (-1, 0, 1)]
    try:
        for candidate_day in candidate_days:
            payload = football_data_get("competitions/WC/matches", api_key, {"dateFrom": candidate_day, "dateTo": candidate_day}, cache_hours)
            for item in payload.get("matches") or []:
                fixture_home = str((item.get("homeTeam") or {}).get("name") or (item.get("homeTeam") or {}).get("shortName") or "")
                fixture_away = str((item.get("awayTeam") or {}).get("name") or (item.get("awayTeam") or {}).get("shortName") or "")
                direct = names_match(home_team, fixture_home) and names_match(away_team, fixture_away)
                reverse = names_match(home_team, fixture_away) and names_match(away_team, fixture_home)
                if direct or reverse:
                    match_id = item.get("id")
                    return int(match_id) if match_id is not None else None
        print(f"Warning: football-data.org match not found for {home_team} vs {away_team}", file=sys.stderr)
    except Exception as exc:
        print(f"Warning: football-data.org lookup failed for {home_team} vs {away_team}. Reason: {exc}", file=sys.stderr)
    return None


def football_data_context(api_key: str | None, match_id: int | None, cache_hours: float = 0.25) -> dict:
    if not api_key or not match_id:
        return {}
    try:
        item = football_data_get(f"matches/{match_id}", api_key, {}, cache_hours)
    except Exception as exc:
        print(f"Warning: football-data.org match lookup failed for id={match_id}. Reason: {exc}", file=sys.stderr)
        return {}
    if not isinstance(item, dict) or not item.get("id"):
        return {}

    context: dict = {
        "source": "football-data.org",
        "fixture_id": None,
        "football_data_match_id": int(item["id"]),
        "fixture": {
            "date": item.get("utcDate"),
            "status": item.get("status"),
            "venue": item.get("venue"),
            "competition": item.get("competition"),
            "home_team": item.get("homeTeam"),
            "away_team": item.get("awayTeam"),
        },
        "lineups": [],
        "injuries": [],
        "injury_coverage": "not_provided",
    }
    for team_key in ("homeTeam", "awayTeam"):
        team = item.get(team_key) or {}
        lineup = team.get("lineup") or []
        bench = team.get("bench") or []
        if lineup:
            context["lineups"].append(
                {
                    "team": team.get("name") or team.get("shortName"),
                    "formation": team.get("formation"),
                    "start_xi_count": len(lineup),
                    "substitute_count": len(bench),
                    "starters": [row.get("name") for row in lineup if isinstance(row, dict) and row.get("name")],
                    "has_actual_lineup": True,
                    "lineup_type": "confirmed",
                }
            )
    return context


def merge_live_context(primary: dict, fallback: dict) -> dict:
    if not primary:
        return dict(fallback)
    if not fallback:
        return dict(primary)
    merged = dict(primary)
    for field in ("lineups", "injuries"):
        if not merged.get(field) and fallback.get(field):
            merged[field] = fallback[field]
    sources = [value for value in (primary.get("source"), fallback.get("source")) if value]
    merged["source"] = "+".join(dict.fromkeys(sources))
    if fallback.get("fotmob_match_id"):
        merged["fotmob_match_id"] = fallback["fotmob_match_id"]
    return merged


def named_team_context(context_file_data: dict, team: TeamInput) -> dict:
    teams = context_file_data.get("teams")
    if not isinstance(teams, dict):
        return {}

    candidates = [team.name, team.code]
    for candidate in candidates:
        if not candidate:
            continue
        for key, value in teams.items():
            if str(key).strip().lower() == str(candidate).strip().lower() and isinstance(value, dict):
                return value

    for key, value in teams.items():
        if isinstance(value, dict) and names_match(team.name, str(key)):
            return value
    return {}


def build_match_context(
    home: TeamInput,
    away: TeamInput,
    context_file_data: dict,
    api_data: dict,
    model_params: ModelParams | None = None,
    apply_fatigue: bool = False,
) -> MatchContext:
    model_params = model_params or ModelParams()
    home_data = dict(context_file_data.get("home") or named_team_context(context_file_data, home) or {})
    away_data = dict(context_file_data.get("away") or named_team_context(context_file_data, away) or {})
    match_data = dict(context_file_data.get("match") or {})
    fotmob_shadow = match_data.get("fotmob_xg_shadow")
    if fotmob_shadow is not None:
        if not isinstance(fotmob_shadow, dict):
            raise ValueError("fotmob_xg_shadow must be an audit-only object")
        if (
            fotmob_shadow.get("mode") != "shadow"
            or fotmob_shadow.get("applied_to_model") is not False
            or safe_float(fotmob_shadow.get("model_weight"), -1.0) != 0.0
        ):
            raise ValueError("fotmob_xg_shadow must remain unapplied with model_weight=0.0")
    home_motivation = str(home_data.get("motivation_status", "normal"))
    away_motivation = str(away_data.get("motivation_status", "normal"))
    home_mot_elo, away_mot_elo, mot_reasons = motivation_elo_adjustment(home_motivation, away_motivation)
    home_rest_days = safe_optional_int(home_data.get("rest_days"))
    away_rest_days = safe_optional_int(away_data.get("rest_days"))
    candidate_home_fatigue_elo, candidate_away_fatigue_elo, fatigue_reasons = fatigue_adjustment(
        home_rest_days,
        away_rest_days,
    )
    home_fatigue_elo = candidate_home_fatigue_elo if apply_fatigue else 0.0
    away_fatigue_elo = candidate_away_fatigue_elo if apply_fatigue else 0.0
    home_playstyle_signal = playstyle_signal(home_data, "home")
    away_playstyle_signal = playstyle_signal(away_data, "away")
    tactical_adjustment = tactical_matchup_adjustment(
        str(home_playstyle_signal.get("effective_playstyle", "balanced")),
        str(away_playstyle_signal.get("effective_playstyle", "balanced")),
        safe_float(home_playstyle_signal.get("playstyle_strength"), 0.0),
        safe_float(away_playstyle_signal.get("playstyle_strength"), 0.0),
    )
    tactical_adjustment["home_signal"] = home_playstyle_signal
    tactical_adjustment["away_signal"] = away_playstyle_signal
    climate_adjustment = climate_adaptation_adjustment(home_data, away_data, match_data)
    underdog_control_context = underdog_control_adjustment(home, away, home_data, away_data)
    matchup_home_recent_xg, matchup_away_recent_xg, recent_xg_details = recent_xg_matchup(home_data, away_data)
    home_recent_xg_weight, home_recent_xg_weight_details = recent_xg_blend_weight(home_data, model_params)
    away_recent_xg_weight, away_recent_xg_weight_details = recent_xg_blend_weight(away_data, model_params)

    # Resolve xG values: canonical matchup first, then legacy recent_true_xg fallback.
    home_recent_xg = matchup_home_recent_xg
    away_recent_xg = matchup_away_recent_xg
    legacy_home_recent_xg = safe_optional_float(home_data.get("recent_true_xg"))
    legacy_away_recent_xg = safe_optional_float(away_data.get("recent_true_xg"))
    home_legacy_present = legacy_home_recent_xg is not None
    away_legacy_present = legacy_away_recent_xg is not None

    if home_recent_xg is None and home_legacy_present:
        home_recent_xg = legacy_home_recent_xg
        home_recent_xg_weight = min(model_params.recent_xg_max_weight, 0.25)
        home_recent_xg_weight_details["status"] = "legacy_recent_true_xg"
        home_recent_xg_weight_details["weight"] = round(home_recent_xg_weight, 4)
    if away_recent_xg is None and away_legacy_present:
        away_recent_xg = legacy_away_recent_xg
        away_recent_xg_weight = min(model_params.recent_xg_max_weight, 0.25)
        away_recent_xg_weight_details["status"] = "legacy_recent_true_xg"
        away_recent_xg_weight_details["weight"] = round(away_recent_xg_weight, 4)

    # Now that canonical and legacy candidate weights are resolved, apply a
    # single pair-min effective weight so one-sided input never leaks through.
    home_candidate_weight = home_recent_xg_weight
    away_candidate_weight = away_recent_xg_weight
    home_raw_recent_xg_weight = home_candidate_weight
    away_raw_recent_xg_weight = away_candidate_weight
    pair_recent_xg_weight = min(home_candidate_weight, away_candidate_weight)
    home_recent_xg_weight = pair_recent_xg_weight
    away_recent_xg_weight = pair_recent_xg_weight

    for details, candidate in (
        (home_recent_xg_weight_details, home_candidate_weight),
        (away_recent_xg_weight_details, away_candidate_weight),
    ):
        details["raw_weight"] = round(candidate, 4)
        details["effective_weight"] = round(pair_recent_xg_weight, 4)
        details["weight_policy"] = "pair_min"
        if candidate > 0 and pair_recent_xg_weight <= 0:
            details["status"] = "disabled_pair_coverage"

    api_injuries = api_data.get("injuries") or []
    home_api_absences = [row for row in api_injuries if team_matches_context(home, row.get("team"))]
    away_api_absences = [row for row in api_injuries if team_matches_context(away, row.get("team"))]
    api_lineups = [row for row in (api_data.get("lineups") or []) if isinstance(row, dict)]

    def formation_row(team: TeamInput) -> dict | None:
        for row in api_lineups:
            if team_matches_context(team, row.get("team")):
                return {
                    "team": row.get("team"),
                    "formation": row.get("formation"),
                    "start_xi_count": safe_optional_int(row.get("start_xi_count")),
                    "lineup_type": row.get("lineup_type") or "reported",
                }
        return None

    home_formation = formation_row(home)
    away_formation = formation_row(away)
    formation_count = sum(bool(row and row.get("formation")) for row in (home_formation, away_formation))
    formation_context = {
        "status": "complete" if formation_count == 2 else "partial" if formation_count == 1 else "missing",
        "source": api_data.get("source"),
        "fixture_id": api_data.get("fixture_id"),
        "home": home_formation,
        "away": away_formation,
        "applied_to_model": False,
        "model_weight": 0.0,
        "note": "Formation is retained for audit/backtesting only; it does not change Elo, xG, or probabilities.",
    }

    home_manual_absences = list(home_data.get("absences") or [])
    away_manual_absences = list(away_data.get("absences") or [])
    home_abs_elo, home_abs_xg = impact_from_absences(home_manual_absences)
    away_abs_elo, away_abs_xg = impact_from_absences(away_manual_absences)
    home_player_elo, home_player_xg, home_player_details = impact_from_player_status(
        list(home_data.get("player_status") or home_data.get("players") or [])
    )
    away_player_elo, away_player_xg, away_player_details = impact_from_player_status(
        list(away_data.get("player_status") or away_data.get("players") or [])
    )
    home_value_elo, away_value_elo, market_value_details = market_value_elo_delta(home_data, away_data)
    tournament_adjustment = tournament_context_adjustment(home, away, match_data)
    group_adjustment = group_stage_context_adjustment(home_data, away_data, match_data)
    home_competition_adjustment = competition_table_adjustment(home_data, "home")
    away_competition_adjustment = competition_table_adjustment(away_data, "away")

    # API injury feeds rarely know player importance; keep this conservative.
    home_api_elo = max(-45.0, -3.0 * len(home_api_absences))
    away_api_elo = max(-45.0, -3.0 * len(away_api_absences))
    home_api_xg = max(-0.20, -0.015 * len(home_api_absences))
    away_api_xg = max(-0.20, -0.015 * len(away_api_absences))

    home_elo_delta = (
        safe_float(home_data.get("elo_delta"), 0.0)
        + home_abs_elo
        + home_api_elo
        + home_player_elo
        + home_value_elo
        + safe_float(group_adjustment.get("home", {}).get("elo_delta"), 0.0)
        + home_mot_elo
        + home_fatigue_elo
        + safe_float(home_competition_adjustment.get("elo_delta"), 0.0)
        + safe_float(climate_adjustment.get("home", {}).get("elo_delta"), 0.0)
    )
    away_elo_delta = (
        safe_float(away_data.get("elo_delta"), 0.0)
        + away_abs_elo
        + away_api_elo
        + away_player_elo
        + away_value_elo
        + safe_float(group_adjustment.get("away", {}).get("elo_delta"), 0.0)
        + away_mot_elo
        + away_fatigue_elo
        + safe_float(away_competition_adjustment.get("elo_delta"), 0.0)
        + safe_float(climate_adjustment.get("away", {}).get("elo_delta"), 0.0)
    )
    home_xg_delta = (
        safe_float(home_data.get("xg_delta"), 0.0)
        + home_abs_xg
        + home_api_xg
        + home_player_xg
        + safe_float(group_adjustment.get("home", {}).get("xg_delta"), 0.0)
        + safe_float(home_competition_adjustment.get("xg_delta"), 0.0)
    )
    away_xg_delta = (
        safe_float(away_data.get("xg_delta"), 0.0)
        + away_abs_xg
        + away_api_xg
        + away_player_xg
        + safe_float(group_adjustment.get("away", {}).get("xg_delta"), 0.0)
        + safe_float(away_competition_adjustment.get("xg_delta"), 0.0)
    )
    total_goals_multiplier = safe_float(match_data.get("total_goals_multiplier"), 1.0) * safe_float(
        tournament_adjustment.get("total_goals_multiplier"),
        1.0,
    ) * safe_float(
        group_adjustment.get("total_goals_multiplier"),
        1.0,
    ) * safe_float(
        climate_adjustment.get("total_goals_multiplier"),
        1.0,
    ) * safe_float(
        underdog_control_context.get("total_goals_multiplier"),
        1.0,
    ) * safe_float(
        tactical_adjustment.get("total_goals_multiplier"),
        1.0,
    ) * safe_float(
        home_competition_adjustment.get("total_goals_multiplier"),
        1.0,
    ) * safe_float(
        away_competition_adjustment.get("total_goals_multiplier"),
        1.0,
    )
    draw_probability_multiplier = safe_float(match_data.get("draw_probability_multiplier"), 1.0) * safe_float(
        tournament_adjustment.get("draw_probability_multiplier"),
        1.0,
    ) * safe_float(
        group_adjustment.get("draw_probability_multiplier"),
        1.0,
    ) * safe_float(
        climate_adjustment.get("draw_probability_multiplier"),
        1.0,
    ) * safe_float(
        underdog_control_context.get("draw_probability_multiplier"),
        1.0,
    ) * safe_float(
        home_competition_adjustment.get("draw_probability_multiplier"),
        1.0,
    ) * safe_float(
        away_competition_adjustment.get("draw_probability_multiplier"),
        1.0,
    )
    dixon_coles_rho = safe_float(match_data.get("dixon_coles_rho"), 0.0) + safe_float(
        tournament_adjustment.get("dixon_coles_rho"),
        0.0,
    ) + safe_float(
        group_adjustment.get("dixon_coles_rho"),
        0.0,
    ) + safe_float(
        tactical_adjustment.get("dixon_coles_rho"),
        0.0,
    ) + safe_float(
        underdog_control_context.get("dixon_coles_rho"),
        0.0,
    )
    home_xg_multiplier = safe_float(home_data.get("xg_multiplier"), 1.0) * safe_float(
        group_adjustment.get("home", {}).get("xg_multiplier"),
        1.0,
    ) * safe_float(
        climate_adjustment.get("home", {}).get("xg_multiplier"),
        1.0,
    ) * safe_float(
        underdog_control_context.get("home_xg_multiplier"),
        1.0,
    ) * safe_float(
        home_competition_adjustment.get("xg_multiplier"),
        1.0,
    )
    away_xg_multiplier = safe_float(away_data.get("xg_multiplier"), 1.0) * safe_float(
        group_adjustment.get("away", {}).get("xg_multiplier"),
        1.0,
    ) * safe_float(
        climate_adjustment.get("away", {}).get("xg_multiplier"),
        1.0,
    ) * safe_float(
        underdog_control_context.get("away_xg_multiplier"),
        1.0,
    ) * safe_float(
        away_competition_adjustment.get("xg_multiplier"),
        1.0,
    )

    summary = {
        "manual_context": context_file_data or None,
        "api_context": api_data or None,
        "formation_context": formation_context,
        "market_value_context": market_value_details,
        "tournament_context": tournament_adjustment,
        "group_stage_context": group_adjustment,
        "competition_table_context": {
            "home": home_competition_adjustment,
            "away": away_competition_adjustment,
        },
        "fatigue_context": {
            "mode": "production" if apply_fatigue else "shadow",
            "applied_to_model": bool(apply_fatigue and fatigue_reasons),
            "model_weight": 1.0 if apply_fatigue else 0.0,
            "home_rest_days": home_rest_days,
            "away_rest_days": away_rest_days,
            "home_elo_delta": round(home_fatigue_elo, 2),
            "away_elo_delta": round(away_fatigue_elo, 2),
            "candidate_home_elo_delta": round(candidate_home_fatigue_elo, 2),
            "candidate_away_elo_delta": round(candidate_away_fatigue_elo, 2),
            "reasons": fatigue_reasons,
        },
        "tactical_context": tactical_adjustment,
        "climate_context": climate_adjustment,
        "underdog_control_context": underdog_control_context,
        "recent_xg_context": {
            "home_recent_xg": home_recent_xg,
            "away_recent_xg": away_recent_xg,
            "home_weight": round(home_recent_xg_weight, 4),
            "away_weight": round(away_recent_xg_weight, 4),
            "home_raw_weight": round(home_raw_recent_xg_weight, 4),
            "away_raw_weight": round(away_raw_recent_xg_weight, 4),
            "effective_pair_weight": round(pair_recent_xg_weight, 4),
            "weight_policy": "pair_min",
            "home_weight_details": home_recent_xg_weight_details,
            "away_weight_details": away_recent_xg_weight_details,
            "matchup": recent_xg_details,
            "legacy_recent_true_xg": {
                "home": legacy_home_recent_xg,
                "away": legacy_away_recent_xg,
            },
        },
        "motivation_context": {
            "home_motivation_status": motivation_value(home_motivation),
            "away_motivation_status": motivation_value(away_motivation),
            "home_elo_delta": round(home_mot_elo, 2),
            "away_elo_delta": round(away_mot_elo, 2),
            "reasons": mot_reasons,
        },
        "mot_reasons": mot_reasons,
        "player_status_context": {
            "home": home_player_details,
            "away": away_player_details,
        },
        "computed": {
            "home_elo_delta": round(home_elo_delta, 2),
            "away_elo_delta": round(away_elo_delta, 2),
            "home_xg_delta": round(home_xg_delta, 3),
            "away_xg_delta": round(away_xg_delta, 3),
            "home_xg_multiplier": round(home_xg_multiplier, 4),
            "away_xg_multiplier": round(away_xg_multiplier, 4),
            "home_fatigue_elo_delta": round(home_fatigue_elo, 2),
            "away_fatigue_elo_delta": round(away_fatigue_elo, 2),
            "home_api_absences": len(home_api_absences),
            "away_api_absences": len(away_api_absences),
            "total_goals_multiplier": round(total_goals_multiplier, 4),
            "draw_probability_multiplier": round(draw_probability_multiplier, 4),
            "dixon_coles_rho": round(dixon_coles_rho, 4),
        },
    }
    summary["recent_true_xg_context"] = summary["recent_xg_context"]

    return MatchContext(
        home_elo_delta=home_elo_delta,
        away_elo_delta=away_elo_delta,
        home_xg_delta=home_xg_delta,
        away_xg_delta=away_xg_delta,
        home_xg_multiplier=home_xg_multiplier,
        away_xg_multiplier=away_xg_multiplier,
        total_goals_multiplier=total_goals_multiplier,
        draw_probability_multiplier=draw_probability_multiplier,
        dixon_coles_rho=dixon_coles_rho,
        home_recent_xg=home_recent_xg,
        away_recent_xg=away_recent_xg,
        home_recent_xg_for=safe_optional_float(home_data.get("recent_xg_for")),
        home_recent_xg_against=safe_optional_float(home_data.get("recent_xg_against")),
        home_recent_xg_matches=safe_optional_int(home_data.get("recent_xg_matches")),
        away_recent_xg_for=safe_optional_float(away_data.get("recent_xg_for")),
        away_recent_xg_against=safe_optional_float(away_data.get("recent_xg_against")),
        away_recent_xg_matches=safe_optional_int(away_data.get("recent_xg_matches")),
        home_recent_xg_weight=home_recent_xg_weight,
        away_recent_xg_weight=away_recent_xg_weight,
        summary=summary,
    )


def build_xhs_copy(
    home_name: str,
    away_name: str,
    home_xg: float,
    away_xg: float,
    top_scores: list[tuple[int, int, float]],
    home_win: float,
    draw: float,
    away_win: float,
) -> dict:
    likely_score = f"{top_scores[0][0]}-{top_scores[0][1]}" if top_scores else "待定"
    if home_win >= draw and home_win >= away_win:
        lean = f"{home_name}方向"
        win_prob = home_win
    elif away_win >= home_win and away_win >= draw:
        lean = f"{away_name}方向"
        win_prob = away_win
    else:
        lean = "平局方向"
        win_prob = draw

    title = f"{home_name} vs {away_name}：模型倾向与比分区间"
    body = (
        f"{home_name} vs {away_name}\n\n"
        f"模型倾向：{lean}（{pct(win_prob)}）\n"
        f"预期进球：{home_name} {home_xg:.2f} - {away_xg:.2f} {away_name}\n"
        f"比分区间：{likely_score}\n\n"
        "赔率与模型存在分歧时，只做风险观察。\n"
        "仅做赛前数据复盘，不构成任何建议。"
    )
    return {"title": title, "body": body}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict national-team match scores with an Elo + Poisson model.")
    parser.add_argument("home", help="Home or listed-first team name")
    parser.add_argument("away", help="Away or listed-second team name")
    parser.add_argument("--home-elo", type=float, default=None, help="Current Elo-like rating for home team")
    parser.add_argument("--away-elo", type=float, default=None, help="Current Elo-like rating for away team")
    parser.add_argument("--home-gf", type=float, default=None, help="Recent goals for per match")
    parser.add_argument("--home-ga", type=float, default=None, help="Recent goals against per match")
    parser.add_argument("--away-gf", type=float, default=None, help="Recent goals for per match")
    parser.add_argument("--away-ga", type=float, default=None, help="Recent goals against per match")
    parser.add_argument("--neutral", action="store_true", help="Use neutral-site assumption")
    parser.add_argument("--no-world-elo", action="store_true", help="Do not fetch World Football Elo ratings")
    parser.add_argument("--allow-default-elo", action="store_true", help="Allow unresolved teams to use local/default Elo values")
    parser.add_argument("--cache-hours", type=float, default=12.0, help="World Football Elo cache lifetime")
    parser.add_argument("--params-file", help="JSON model parameter file. Defaults to configs/model_params_default.json")
    parser.add_argument("--context-file", help="JSON file with latest lineup, injury, weather, rest, or tactical context")
    parser.add_argument("--api-football-key", default=os.getenv("API_FOOTBALL_KEY"), help="API-Football key, or set API_FOOTBALL_KEY")
    parser.add_argument("--api-football-fixture", type=int, help="API-Football fixture ID for live fixture/injury/lineup fetch")
    parser.add_argument("--api-football-date", help="Match date YYYY-MM-DD used to auto-find API-Football fixture")
    parser.add_argument("--api-football-timezone", default="Asia/Shanghai", help="Timezone used for API-Football fixture lookup")
    parser.add_argument("--no-api-football-auto-fixture", action="store_true", help="Do not auto-find API-Football fixture when key is available")
    parser.add_argument("--football-data-key", default=read_env_var("FOOTBALL_DATA_API_KEY"), help="football-data.org key, or set FOOTBALL_DATA_API_KEY")
    parser.add_argument("--football-data-match-id", type=int, help="football-data.org match ID")
    parser.add_argument("--no-fotmob", action="store_true", help="Disable free FotMob fallback for lineups/injuries")
    parser.add_argument("--the-odds-api-key", default=read_env_var("THE_ODDS_API_KEY"), help="The-Odds-API key, or set THE_ODDS_API_KEY")
    parser.add_argument("--live-cache-hours", type=float, default=0.25, help="Live context cache lifetime")
    parser.add_argument(
        "--poisson-model",
        choices=("independent", "dixon-coles", "blend"),
        default="blend",
        help="Score probability model. blend combines independent Poisson with Dixon-Coles low-score correction.",
    )
    parser.add_argument("--dc-rho", type=float, help="Override Dixon-Coles rho; negative values boost 0-0/1-1 paths")
    parser.add_argument("--draw-multiplier", type=float, help="Override draw probability multiplier before normalization")
    parser.add_argument("--market-weight", type=float, default=0.20, help="Weight used to blend calibrated model probabilities with market implied probabilities")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    model_params, params_status, params_source, params_sha256 = load_model_params_with_metadata(args.params_file)
    source = None
    warning = None
    try:
        resolved_home, resolved_away, source = resolve_from_world_elo(
            args.home,
            args.away,
            use_world_elo=not args.no_world_elo,
            cache_hours=args.cache_hours,
        )
    except Exception as exc:
        resolved_home = resolved_away = None
        warning = f"World Football Elo lookup failed. Reason: {exc}"

    if resolved_home:
        home = resolved_home
    elif args.home_elo is not None:
        home = TeamInput(args.home, args.home_elo)
    elif args.allow_default_elo:
        home = TeamInput(args.home, default_elo(args.home))
        warning = f"{warning or 'World Football Elo did not resolve one or more teams.'} Using default Elo because --allow-default-elo was set."
    else:
        raise SystemExit(
            f"Could not resolve Elo for home team '{args.home}'. "
            "Use --home-elo to provide a manual rating or pass --allow-default-elo to use the default."
        )

    if resolved_away:
        away = resolved_away
    elif args.away_elo is not None:
        away = TeamInput(args.away, args.away_elo)
    elif args.allow_default_elo:
        away = TeamInput(args.away, default_elo(args.away))
        warning = f"{warning or 'World Football Elo did not resolve one or more teams.'} Using default Elo because --allow-default-elo was set."
    else:
        raise SystemExit(
            f"Could not resolve Elo for away team '{args.away}'. "
            "Use --away-elo to provide a manual rating or pass --allow-default-elo to use the default."
        )

    if resolved_home and has_cjk(args.home):
        home = TeamInput(args.home, home.elo, home.gf, home.ga, home.code)
    if resolved_away and has_cjk(args.away):
        away = TeamInput(args.away, away.elo, away.gf, away.ga, away.code)
    if args.home_elo is not None:
        home = TeamInput(home.name, args.home_elo, home.gf, home.ga, home.code)
    if args.away_elo is not None:
        away = TeamInput(away.name, args.away_elo, away.gf, away.ga, away.code)
    home = TeamInput(home.name, home.elo, args.home_gf, args.home_ga, home.code)
    away = TeamInput(away.name, away.elo, args.away_gf, args.away_ga, away.code)
    default_elo_used = bool(
        args.allow_default_elo
        and ((resolved_home is None and args.home_elo is None) or (resolved_away is None and args.away_elo is None))
    )
    manual_elo_used = bool(args.home_elo is not None or args.away_elo is not None)
    elo_status = "default_blocked" if default_elo_used else "manual" if manual_elo_used else "resolved"
    context_data = load_context_file(args.context_file)
    validate_context(context_data)
    if source:
        context_data.setdefault("match", {})
        context_data["match"].setdefault("fixture_tournament", source.get("tournament"))
        context_data["match"].setdefault("fixture_date", source.get("date"))
        context_data["match"].setdefault("fixture_venue", source.get("venue"))
    api_football_fixture = args.api_football_fixture
    fallback_date = args.api_football_date or (source or {}).get("date")
    if args.api_football_key and not api_football_fixture and not args.no_api_football_auto_fixture:
        api_football_fixture = api_football_find_fixture(
            args.api_football_key,
            home.name,
            away.name,
            fallback_date,
            args.api_football_timezone,
            args.live_cache_hours,
        )
    provider_status = {
        "api_football": "missing_key" if not args.api_football_key else "fixture_not_found",
        "football_data": "missing_key" if not args.football_data_key else "match_not_found",
        "fotmob": "disabled" if args.no_fotmob else "match_not_found",
    }
    api_data = api_football_context(args.api_football_key, api_football_fixture, args.live_cache_hours)
    if args.api_football_key:
        provider_status["api_football"] = "match" if api_football_fixture else "fixture_not_found"
        api_data.setdefault("lookup_status", "available" if api_football_fixture else "fixture_not_found")
        api_data.setdefault("fixture_id", api_football_fixture)
    else:
        api_data = {"lookup_status": "missing_key"}

    football_data_match_id = args.football_data_match_id
    if api_data.get("lookup_status") in {"missing_key", "fixture_not_found"} and args.football_data_key:
        football_data_match_id = football_data_match_id or football_data_find_match(
            args.football_data_key,
            home.name,
            away.name,
            fallback_date,
            args.live_cache_hours,
        )
        provider_status["football_data"] = "match" if football_data_match_id else "match_not_found"
        football_data = football_data_context(args.football_data_key, football_data_match_id, args.live_cache_hours)
        if football_data:
            api_data = football_data
            api_data["lookup_status"] = "football_data_match"

    if not args.no_fotmob and (not api_data.get("lineups") or not api_data.get("injuries")):
        fotmob_id = fotmob_find_match_id(home.name, away.name, fallback_date, args.live_cache_hours)
        fotmob_data = fotmob_context(fotmob_id, args.live_cache_hours)
        provider_status["fotmob"] = "match" if fotmob_id else "match_not_found"
        if fotmob_data:
            had_primary = bool(api_data.get("source"))
            api_data = merge_live_context(api_data if had_primary else {}, fotmob_data)
            api_data["lookup_status"] = f"{api_data.get('lookup_status')}_fotmob_match" if had_primary else "fotmob_match"
            api_data.setdefault("fixture_id", api_football_fixture)
        elif not api_data.get("source"):
            api_data["lookup_status"] = (
                "missing_key_fotmob_not_found" if not args.api_football_key else "fixture_not_found_fotmob_not_found"
            )
        else:
            api_data["lookup_status"] = f"{api_data.get('lookup_status')}_fotmob_not_found"
    api_data["provider_status"] = provider_status
    api_data.setdefault("football_data_match_id", football_data_match_id)
    context = build_match_context(home, away, context_data, api_data, model_params=model_params)
    live_odds = fetch_the_odds_api(args.the_odds_api_key, home.name, away.name)
    result = predict(
        home,
        away,
        neutral=args.neutral,
        context=context,
        poisson_model=args.poisson_model,
        dixon_coles_rho=args.dc_rho,
        draw_multiplier=args.draw_multiplier,
        live_odds=live_odds,
        market_weight=args.market_weight,
        model_params=model_params,
        elo_status=elo_status,
        params_status=params_status,
    )
    result["parameter_audit"] = {
        "status": params_status,
        "source": params_source,
        "sha256": params_sha256,
    }
    publication = publication_decision(result.get("data_quality"), api_data.get("lookup_status"))
    result["data_quality"]["publication_status"] = publication["status"]
    result["data_quality"]["publication_reasons"] = publication["reasons"]
    result["score_recommendation"] = score_recommendation(result)
    apply_recommendation_publication_gate(result)
    if source:
        result["data_source"] = source
    if warning:
        result["warning"] = warning
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
