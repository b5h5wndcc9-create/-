#!/usr/bin/env python3
"""One-click football prediction workflow for national-team content."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import football_news_context as news
import football_team_profile_context as profiles
import scrape_recent_xg as scrapling_xg
import scrape_worldcup_team_data as worldcup_team_data
import worldcup_predictor as predictor
import xhs_player_data
from prediction_contract import preferred_probabilities
from xhs_publish_safety import (
    DISCLAIMER_LINES,
    assert_safe_publication_text,
    publication_copy,
    publish_level,
    sanitize_publication_text,
)


@dataclass(frozen=True)
class ResolvedTeams:
    home: predictor.TeamInput
    away: predictor.TeamInput
    source: dict | None
    warning: str | None
    elo_status: str


HOST_TEAM_CODES_2026 = {"US", "CA", "MX"}


DEFAULT_WORLDCUP_TEAM_DATA_FILE = Path(__file__).resolve().parent / "worldcup_team_data.latest.json"
DEFAULT_FOTMOB_XG_FILE = Path(__file__).resolve().parent / "fotmob_worldcup_xg.latest.json"
DEFAULT_XHS_RANK_FILE = Path(__file__).resolve().parent / "xhs_shooters.latest.json"
DEFAULT_XHS_PLAYER_PROFILES_FILE = Path(__file__).resolve().parent / "xhs_worldcup_players.latest.json"
DEFAULT_POSTMATCH_LEDGER_FILE = Path(__file__).resolve().parent / "api_football_postmatch.latest.json"
DEFAULT_API_FOOTBALL_CACHE_DIR = Path.home() / ".cache" / "worldcup_predictor"


def safe_slug(value: str, fallback: str = "match") -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", value.strip(), flags=re.UNICODE)
    slug = re.sub(r"_+", "_", slug).strip("_")
    return slug or fallback


def ascii_search_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    stripped = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return stripped or value


def canonical_search_name(value: str) -> str:
    key = value.strip().lower()
    for row in predictor.load_team_metadata().get("teams", []):
        values = [
            row.get("code"),
            row.get("english_name"),
            row.get("chinese_name"),
            row.get("news_search_name"),
            *(row.get("aliases") or []),
        ]
        if any(str(item).strip().lower() == key for item in values if item):
            return row.get("news_search_name") or ascii_search_name(row.get("english_name") or value)
    return ascii_search_name(value)


def metadata_team_code(value: str) -> str | None:
    key = normalize_lookup(value)
    for row in predictor.load_team_metadata().get("teams", []):
        values = [
            row.get("code"),
            row.get("english_name"),
            row.get("chinese_name"),
            row.get("news_search_name"),
            *(row.get("aliases") or []),
        ]
        if key in {normalize_lookup(item) for item in values if item}:
            return str(row.get("code") or "").strip().upper() or None
    return None


def pct_to_float(value: str) -> float:
    try:
        return float(str(value).rstrip("%"))
    except Exception:
        return 0.0


def resolve_teams(args: argparse.Namespace) -> ResolvedTeams:
    source = None
    warning = None
    try:
        resolved_home, resolved_away, source = predictor.resolve_from_world_elo(
            args.home,
            args.away,
            use_world_elo=not args.no_world_elo,
            cache_hours=args.elo_cache_hours,
        )
    except Exception as exc:
        resolved_home = resolved_away = None
        warning = f"World Football Elo lookup failed. Reason: {exc}"

    if resolved_home:
        home = resolved_home
    elif args.home_elo is not None:
        home = predictor.TeamInput(args.home, args.home_elo, code=metadata_team_code(args.home))
    elif args.allow_default_elo:
        home = predictor.TeamInput(args.home, predictor.default_elo(args.home))
        warning = f"{warning or 'World Football Elo did not resolve one or more teams.'} Using default Elo because --allow-default-elo was set."
    else:
        raise SystemExit(
            f"Could not resolve Elo for home team '{args.home}'. "
            "Use --home-elo to provide a manual rating or pass --allow-default-elo to use the default."
        )

    if resolved_away:
        away = resolved_away
    elif args.away_elo is not None:
        away = predictor.TeamInput(args.away, args.away_elo, code=metadata_team_code(args.away))
    elif args.allow_default_elo:
        away = predictor.TeamInput(args.away, predictor.default_elo(args.away))
        warning = f"{warning or 'World Football Elo did not resolve one or more teams.'} Using default Elo because --allow-default-elo was set."
    else:
        raise SystemExit(
            f"Could not resolve Elo for away team '{args.away}'. "
            "Use --away-elo to provide a manual rating or pass --allow-default-elo to use the default."
        )

    if resolved_home and predictor.has_cjk(args.home):
        home = predictor.TeamInput(args.home, home.elo, home.gf, home.ga, home.code)
    if resolved_away and predictor.has_cjk(args.away):
        away = predictor.TeamInput(args.away, away.elo, away.gf, away.ga, away.code)
    if args.home_elo is not None:
        home = predictor.TeamInput(home.name, args.home_elo, home.gf, home.ga, home.code)
    if args.away_elo is not None:
        away = predictor.TeamInput(away.name, args.away_elo, away.gf, away.ga, away.code)

    home = predictor.TeamInput(home.name, home.elo, args.home_gf, args.home_ga, home.code)
    away = predictor.TeamInput(away.name, away.elo, args.away_gf, args.away_ga, away.code)
    default_elo_used = bool(
        args.allow_default_elo
        and ((resolved_home is None and args.home_elo is None) or (resolved_away is None and args.away_elo is None))
    )
    manual_elo_used = bool(args.home_elo is not None or args.away_elo is not None)
    elo_status = "default_blocked" if default_elo_used else "manual" if manual_elo_used else "resolved"
    return ResolvedTeams(home=home, away=away, source=source, warning=warning, elo_status=elo_status)


def resolve_venue_assumption(args: argparse.Namespace, teams: ResolvedTeams) -> dict:
    mode = str(getattr(args, "venue_mode", "auto") or "auto").strip().lower()
    explicit_venue = str(getattr(args, "venue_country", "") or "").strip().upper()
    source_venue = str((teams.source or {}).get("venue") or "").strip().upper()
    venue_country = explicit_venue or source_venue or None
    home_code = str(teams.home.code or "").strip().upper()

    if mode == "neutral":
        neutral, source = True, "explicit_neutral"
    elif mode == "home":
        neutral, source = False, "explicit_home_advantage"
    elif venue_country:
        neutral = venue_country != home_code
        source = "venue_country_matches_home" if not neutral else "venue_country_differs_from_home"
    else:
        neutral, source = True, "venue_unknown_default_neutral"

    return {
        "requested_mode": mode,
        "neutral": neutral,
        "venue_country": venue_country,
        "home_team_code": home_code or None,
        "home_is_2026_host": home_code in HOST_TEAM_CODES_2026,
        "source": source,
        "status": "resolved" if source != "venue_unknown_default_neutral" else "unknown",
        "home_advantage_applied": not neutral,
    }


def resolve_news_names(args: argparse.Namespace, teams: ResolvedTeams) -> tuple[str, str]:
    if args.news_home_name or args.news_away_name:
        return (
            args.news_home_name or canonical_search_name(teams.home.name),
            args.news_away_name or canonical_search_name(teams.away.name),
        )
    if args.no_world_elo or teams.warning:
        return canonical_search_name(args.home), canonical_search_name(args.away)
    return canonical_search_name(teams.home.name), canonical_search_name(teams.away.name)


def collect_news_context(args: argparse.Namespace, home: str, away: str) -> tuple[dict, list, object]:
    if args.news_engine == "legacy":
        articles = news.collect_articles(home, away, args.cache_minutes, args.max_articles)
        return news.build_context(home, away, articles), articles, news

    try:
        import football_news_context_v3_async as news_v3

        context, articles = news_v3.collect_context(
            home,
            away,
            args.cache_minutes,
            args.max_articles,
            use_llm=args.news_engine == "async-llm",
            gemini_api_key=args.gemini_api_key,
            gemini_model=args.gemini_model,
        )
        return context, articles, news_v3
    except Exception as exc:
        print(f"Async news engine failed; falling back to legacy RSS collector. Reason: {exc}", file=sys.stderr)
        articles = news.collect_articles(home, away, args.cache_minutes, args.max_articles)
        context = news.build_context(home, away, articles)
        context.setdefault("match", {})["async_warning"] = str(exc)
        return context, articles, news


def apply_news_impact_mode(context: dict, mode: str) -> dict:
    context.setdefault("match", {})
    context["match"]["news_impact_mode"] = mode
    context["match"]["news_impact_note"] = (
        "RSS/Gemini evidence is audit-only. Trusted numerical candidates are "
        "shadow-only and never affect production Elo/xG."
    )
    context["match"]["news_impact_effective_mode"] = "shadow-only"
    context["match"]["legacy_conservative_requested"] = mode == "conservative"

    for side in ("home", "away"):
        data = context.get(side, {})
        data["auto_elo_delta_from_rss"] = data.get("elo_delta", 0)
        data["auto_xg_delta_from_rss"] = data.get("xg_delta", 0)
        data["auto_absences_from_rss"] = data.get("absences", [])
        data["auto_motivation_status_from_rss"] = data.get("motivation_status")
        data["auto_playstyle_from_rss"] = data.get("playstyle")
        data["elo_delta"] = 0
        data["xg_delta"] = 0
        data["xg_multiplier"] = 1.0
        data["absences"] = []
        data["motivation_status"] = "normal"
        data["playstyle"] = "balanced"
        data["playstyle_confidence"] = "low"
    return context


def apply_trusted_news_publication_gate(result: dict, context: dict) -> dict:
    """Apply trusted-news publication metadata without touching model outputs."""
    audit = context.get("match", {}).get("trusted_news")
    if not isinstance(audit, dict):
        audit = {
            "status": "unavailable",
            "applied_to_model": False,
            "model_weight": 0.0,
            "counts": {},
        }
    result["trusted_news"] = audit
    result["news_impact_shadow"] = {
        "home": (audit.get("home") or {}).get("numeric_shadow") or {},
        "away": (audit.get("away") or {}).get("numeric_shadow") or {},
        "applied_to_model": False,
        "model_weight": 0.0,
    }

    counts = audit.get("counts") or {}
    confirmed = int(counts.get("confirmed_high_impact") or 0)
    probable = int(counts.get("probable_high_impact") or 0)
    reason = (
        "confirmed_trusted_news_event" if confirmed
        else "probable_trusted_news_event" if probable
        else None
    )
    if reason is None:
        return result

    data_quality = result.setdefault("data_quality", {})
    reasons = list(data_quality.get("publication_reasons") or result.get("publication_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    status = data_quality.get("publication_status") or result.get("publication_status") or "review_required"
    if status == "publishable":
        status = "review_required"
    data_quality["publication_status"] = status
    data_quality["publication_reasons"] = reasons
    result["publication_status"] = status
    result["publication_reasons"] = reasons
    return result


def deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_manual_context(path: str | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


STAT_FIELD_MAP = {
    "possession": "Ball Possession",
    "corners": "Corner Kicks",
    "total_shots": "Total Shots",
    "shots_on_goal": "Shots on Goal",
    "offsides": "Offsides",
    "fouls": "Fouls",
    "yellow_cards": "Yellow Cards",
    "red_cards": "Red Cards",
    "penalties": "Penalty",
    "pass_success": "Passes %",
    "expected_goals": "expected_goals",
}


def _safe_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _date_key(value: object) -> str | None:
    text = str(value or "").strip()
    return text[:10] if len(text) >= 10 else None


def _api_stats_for_team(payload: dict, team: str) -> dict:
    for row in payload.get("response") or []:
        source_team = str((row.get("team") or {}).get("name") or "")
        if predictor.names_match(team, source_team):
            values = {str(item.get("type")): item.get("value") for item in row.get("statistics") or []}
            return {field: values.get(api_name) for field, api_name in STAT_FIELD_MAP.items() if values.get(api_name) is not None}
    return {}


def _team_side(row: dict, team: str) -> str | None:
    if predictor.names_match(team, str(row.get("home") or "")):
        return "home"
    if predictor.names_match(team, str(row.get("away") or "")):
        return "away"
    return None


def load_pre_match_team_stats(
    home: str,
    away: str,
    target_date: str | None,
    ledger_path: Path = DEFAULT_POSTMATCH_LEDGER_FILE,
    cache_dir: Path = DEFAULT_API_FOOTBALL_CACHE_DIR,
) -> dict:
    ledger = _safe_json(ledger_path)
    cutoff = _date_key(target_date)
    if not cutoff:
        return {"match": {"pre_match_team_stats": {"status": "missing_prediction_date", "applied": False}}}

    def latest_for(team: str) -> dict | None:
        candidates = []
        for row in ledger.get("matches") or []:
            row_date = _date_key(row.get("local_date") or row.get("kickoff"))
            if not row_date or row_date >= cutoff:
                continue
            side = _team_side(row, team)
            if not side:
                continue
            fixture_id = row.get("fixture_id")
            stats = _api_stats_for_team(_safe_json(cache_dir / f"api_football_fixtures_statistics_fixture_{fixture_id}.json"), team)
            if not stats:
                continue
            other = "away" if side == "home" else "home"
            candidates.append(
                {
                    "fixture_id": fixture_id,
                    "date": row.get("local_date"),
                    "opponent": row.get(other),
                    "side": side,
                    "score_for": row.get(f"{side}_goals"),
                    "score_against": row.get(f"{other}_goals"),
                    "stats": stats,
                    "source": "API-Football fixtures/statistics cache",
                }
            )
        return max(candidates, key=lambda item: str(item.get("date") or "")) if candidates else None

    home_stats = latest_for(home)
    away_stats = latest_for(away)
    return {
        "match": {
            "pre_match_team_stats": {
                "status": "loaded" if home_stats or away_stats else "missing",
                "applied": bool(home_stats or away_stats),
                "leakage_guard": "only completed matches with local_date earlier than prediction date are included",
                "cutoff_date": cutoff,
                "source_file": str(ledger_path.resolve()),
                "home": home_stats,
                "away": away_stats,
            }
        }
    }


def load_prediction_params(
    path: str | None,
) -> tuple[predictor.ModelParams, str, str, str | None, str | None]:
    try:
        params, status, source, sha256 = predictor.load_model_params_with_metadata(path)
        return params, status, source, sha256, None
    except Exception as exc:
        source = str(Path(path).resolve()) if path else str(predictor.DEFAULT_MODEL_PARAMS_PATH.resolve())
        return predictor.ModelParams(), "default", "builtin:ModelParams", None, f"Model params load failed for {source}: {exc}"


RECENT_XG_FIELDS = ("recent_xg_for", "recent_xg_against", "recent_xg_matches", "recent_xg_source")


def filter_recent_xg_fields(data: dict | None) -> dict:
    if not isinstance(data, dict):
        return {}
    filtered = {field: data[field] for field in RECENT_XG_FIELDS if field in data and data[field] is not None}
    try:
        matches = int(filtered.get("recent_xg_matches", 0))
        float(filtered.get("recent_xg_for"))
        float(filtered.get("recent_xg_against"))
    except (TypeError, ValueError):
        return {}
    return filtered if matches > 0 else {}


def normalize_lookup(value: object) -> str:
    return ascii_search_name(str(value or "")).strip().lower()


def team_lookup_values(team: predictor.TeamInput, input_name: str) -> set[str]:
    values: set[str] = set()
    raw_values = [input_name, team.name, team.code, canonical_search_name(input_name), canonical_search_name(team.name)]
    for row in predictor.load_team_metadata().get("teams", []):
        row_values = [
            row.get("code"),
            row.get("english_name"),
            row.get("chinese_name"),
            row.get("news_search_name"),
            *(row.get("aliases") or []),
        ]
        normalized_row = {normalize_lookup(item) for item in row_values if item}
        if normalized_row.intersection({normalize_lookup(item) for item in raw_values if item}):
            raw_values.extend([item for item in row_values if item])
    return {normalize_lookup(item) for item in raw_values if item}


def recent_xg_row_lookup_values(key: object, value: object) -> set[str]:
    values = [key]
    if isinstance(value, dict):
        aliases = value.get("aliases") if isinstance(value.get("aliases"), list) else []
        values.extend(
            [
                value.get("code"),
                value.get("team_code"),
                value.get("english_name"),
                value.get("chinese_name"),
                value.get("team"),
                value.get("name"),
                *aliases,
            ]
        )
    return {normalize_lookup(item) for item in values if item}


def pick_recent_xg_team_match(payload: dict, team: predictor.TeamInput, input_name: str) -> tuple[dict, dict]:
    teams = payload.get("teams") if isinstance(payload.get("teams"), dict) else payload
    candidates = team_lookup_values(team, input_name)
    debug = {
        "query_keys": sorted(candidates),
        "matched_key": None,
        "recent_xg_found": False,
        "rows_available": len(teams) if isinstance(teams, dict) else 0,
        "reason": None,
    }
    if not isinstance(teams, dict):
        debug["reason"] = "teams_block_missing"
        return {}, debug

    for key, value in teams.items():
        if candidates.intersection(recent_xg_row_lookup_values(key, value)):
            data = filter_recent_xg_fields(value)
            debug["matched_key"] = str(key)
            debug["recent_xg_found"] = bool(data)
            debug["reason"] = None if data else "matched_but_fields_invalid_or_missing"
            return data, debug

    for key, value in teams.items():
        if predictor.names_match(input_name, str(key)) or predictor.names_match(team.name, str(key)):
            data = filter_recent_xg_fields(value)
            debug["matched_key"] = str(key)
            debug["recent_xg_found"] = bool(data)
            debug["reason"] = None if data else "matched_but_fields_invalid_or_missing"
            return data, debug
    debug["reason"] = "team_not_present_in_snapshot"
    return {}, debug


def pick_recent_xg_team_data(payload: dict, team: predictor.TeamInput, input_name: str) -> dict:
    data, _ = pick_recent_xg_team_match(payload, team, input_name)
    return data


def load_recent_xg_context(path: str | None, teams: ResolvedTeams, args: argparse.Namespace) -> dict:
    if not path:
        return {}
    debug = {
        "home_query_keys": sorted(team_lookup_values(teams.home, args.home)),
        "away_query_keys": sorted(team_lookup_values(teams.away, args.away)),
        "home_matched_key": None,
        "away_matched_key": None,
        "home_recent_xg_found": False,
        "away_recent_xg_found": False,
    }
    try:
        recent_xg_path = Path(path)
        if not recent_xg_path.exists():
            raise FileNotFoundError(f"recent xG file not found: {path}")
        payload = json.loads(recent_xg_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("--recent-xg-file must contain a JSON object")
    except Exception as exc:
        return {"match": {"recent_xg_input_status": "file_error", "recent_xg_error": str(exc), "recent_xg_debug": debug}}

    if isinstance(payload.get("home"), dict) or isinstance(payload.get("away"), dict):
        home_data = filter_recent_xg_fields(payload.get("home"))
        away_data = filter_recent_xg_fields(payload.get("away"))
        debug["home_matched_key"] = "home" if home_data else None
        debug["away_matched_key"] = "away" if away_data else None
        debug["home_recent_xg_found"] = bool(home_data)
        debug["away_recent_xg_found"] = bool(away_data)
    else:
        home_data, home_debug = pick_recent_xg_team_match(payload, teams.home, args.home)
        away_data, away_debug = pick_recent_xg_team_match(payload, teams.away, args.away)
        debug["home_query_keys"] = home_debug["query_keys"]
        debug["away_query_keys"] = away_debug["query_keys"]
        debug["home_matched_key"] = home_debug["matched_key"]
        debug["away_matched_key"] = away_debug["matched_key"]
        debug["home_recent_xg_found"] = home_debug["recent_xg_found"]
        debug["away_recent_xg_found"] = away_debug["recent_xg_found"]
        debug["home_reason"] = home_debug["reason"]
        debug["away_reason"] = away_debug["reason"]

    context: dict = {"match": {"recent_xg_input_status": "loaded", "recent_xg_debug": debug}}
    if home_data:
        context["home"] = home_data
    if away_data:
        context["away"] = away_data
    return context


def load_fotmob_xg_shadow(path: str | None, teams: ResolvedTeams) -> dict:
    """Load tournament xG/xGA for audit output without changing model inputs."""
    result = {
        "mode": "shadow",
        "applied_to_model": False,
        "model_weight": 0.0,
        "status": "missing_file" if not path else "missing",
        "source_file": str(Path(path).resolve()) if path else None,
        "home": None,
        "away": None,
    }
    if not path:
        return result
    source_path = Path(path)
    if not source_path.exists():
        return result
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        result.update({"status": "invalid_file", "error": str(exc)})
        return result

    rows = payload.get("teams") if isinstance(payload, dict) else None
    if not isinstance(rows, dict):
        result["status"] = "invalid_schema"
        return result
    home_code = (teams.home.code or metadata_team_code(teams.home.name) or "").upper()
    away_code = (teams.away.code or metadata_team_code(teams.away.name) or "").upper()
    allowed_team_fields = {
        "code",
        "fotmob_id",
        "fotmob_name",
        "matches",
        "tournament_xg_for_total",
        "tournament_xg_against_total",
        "tournament_xg_for_per_match",
        "tournament_xg_against_per_match",
        "goals",
        "rank_xg",
        "rank_xga",
        "status",
    }

    def audit_row(value: object) -> dict | None:
        if not isinstance(value, dict):
            return None
        return {key: value[key] for key in allowed_team_fields if key in value}

    home_row = audit_row(rows.get(home_code))
    away_row = audit_row(rows.get(away_code))
    result.update(
        {
            "status": "available" if home_row and away_row else "partial" if home_row or away_row else "team_mapping_failed",
            "source": payload.get("source"),
            "source_type": payload.get("source_type"),
            "fetched_at": payload.get("fetched_at"),
            "league_id": payload.get("league_id"),
            "season_id": payload.get("season_id"),
            "home_code": home_code or None,
            "away_code": away_code or None,
            "home": home_row,
            "away": away_row,
        }
    )
    return result


def prepare_scrapling_recent_xg(args: argparse.Namespace, run_dir: Path) -> tuple[str | None, dict]:
    fallback = args.recent_xg_file
    if not args.scrapling_xg_config:
        return fallback, {"status": "not_requested"}

    output_path = run_dir / "recent_xg.scrapling.json"
    try:
        payload = scrapling_xg.collect(
            Path(args.scrapling_xg_config),
            output_path,
            html_file=Path(args.scrapling_xg_html_file) if args.scrapling_xg_html_file else None,
        )
    except Exception as exc:
        return fallback, {
            "status": "error_fallback" if fallback else "error",
            "error": str(exc),
            "fallback_file": str(Path(fallback).resolve()) if fallback else None,
        }
    return str(output_path), {
        "status": "loaded",
        "output": str(output_path.resolve()),
        "source": payload.get("source"),
        "source_url": payload.get("source_url"),
        "generated_at": payload.get("generated_at"),
        "teams_loaded": len(payload.get("teams") or {}),
        "audit": payload.get("audit"),
    }


def worldcup_standings_row(payload: dict, team: predictor.TeamInput, input_name: str) -> dict:
    rows = payload.get("teams") if isinstance(payload.get("teams"), list) else []
    candidates = team_lookup_values(team, input_name)
    for row in rows:
        if not isinstance(row, dict):
            continue
        values = [row.get("code"), row.get("team"), row.get("source_team_name"), row.get("chinese_name")]
        if candidates.intersection({normalize_lookup(value) for value in values if value}):
            return row
    for row in rows:
        if isinstance(row, dict) and (
            predictor.names_match(input_name, str(row.get("team") or ""))
            or predictor.names_match(team.name, str(row.get("team") or ""))
        ):
            return row
    return {}


def worldcup_row_context(row: dict) -> dict:
    if not row:
        return {}
    return {
        "standings": {
            "group": row.get("group"),
            "position": row.get("position"),
            "played": row.get("played"),
            "won": row.get("won"),
            "drawn": row.get("drawn"),
            "lost": row.get("lost"),
            "points": row.get("points"),
            "goal_difference": row.get("goal_difference"),
            "goals_for": row.get("goals_for"),
            "goals_against": row.get("goals_against"),
        },
        "standings_source": "scrapling_worldcup_team_data",
    }


def _int_or_none(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _group_rows(payload: dict, group: object) -> list[dict]:
    if not group:
        return []
    rows = payload.get("teams") if isinstance(payload.get("teams"), list) else []
    return [row for row in rows if isinstance(row, dict) and row.get("group") == group]


def infer_group_motivation(row: dict, group_rows: list[dict]) -> dict:
    """Infer objective group-stage incentive from the current table only."""
    if not row or not group_rows:
        return {}

    position = _int_or_none(row.get("position"))
    played = _int_or_none(row.get("played"))
    points = _int_or_none(row.get("points"))
    goal_difference = _int_or_none(row.get("goal_difference")) or 0
    if position is None or played is None or points is None or played < 2:
        return {}

    by_position = sorted(group_rows, key=lambda item: _int_or_none(item.get("position")) or 99)
    second = by_position[1] if len(by_position) > 1 else {}
    third = by_position[2] if len(by_position) > 2 else {}
    third_points = _int_or_none(third.get("points")) or 0
    third_gd = _int_or_none(third.get("goal_difference")) or 0

    result: dict = {
        "auto_motivation_source": "worldcup_group_table",
        "auto_motivation_rule_version": 1,
    }
    if points >= 6:
        result.update(
            {
                "motivation": "already_qualified",
                "motivation_status": "already_qualified",
                "already_qualified": True,
            }
        )
    elif position <= 2 and points > third_points:
        result.update({"motivation": "draw_enough", "motivation_status": "draw_enough", "draw_enough": True})
    elif position == 2 and points == third_points and goal_difference >= third_gd:
        result.update({"motivation": "avoid_loss", "motivation_status": "avoid_loss", "draw_enough": True})
    elif position >= 3:
        result.update({"motivation": "must_win", "motivation_status": "must_win", "must_win": True})
    else:
        return {}

    if result.get("already_qualified") or result.get("draw_enough"):
        result["path_control_shadow"] = {
            "applied_to_model": False,
            "model_weight": 0.0,
            "signal": "score_control_or_path_management_possible",
            "reason": "Team table incentive allows lower urgency; opponent-avoidance is audit-only until backtested.",
        }
    return result


def team_player_context_summary(context: dict) -> dict:
    match = context.get("match") or {}

    def side_summary(side: str) -> dict:
        data = context.get(side) or {}
        return {
            "standings": data.get("standings"),
            "shooters": data.get("shooters") or [],
            "assists": data.get("assists") or [],
            "xhs_player_profiles": data.get("xhs_player_profiles") or [],
        }

    return {
        "worldcup_team_data": match.get("worldcup_team_data"),
        "xhs_player_data_status": match.get("xhs_player_data_status"),
        "pre_match_team_stats": match.get("pre_match_team_stats"),
        "home": side_summary("home"),
        "away": side_summary("away"),
    }


def load_worldcup_team_drilldown(args: argparse.Namespace, teams: ResolvedTeams) -> dict:
    if args.no_worldcup_team_data:
        return {"match": {"worldcup_team_data": {"status": "disabled"}}}

    path = Path(args.worldcup_team_data_file)
    max_age_seconds = max(0.0, float(args.worldcup_team_data_cache_hours)) * 3600
    age_seconds = None
    if path.exists():
        age_seconds = max(0.0, datetime.now().timestamp() - path.stat().st_mtime)
    should_refresh = age_seconds is None or age_seconds > max_age_seconds
    refresh_status = "cache_hit"
    refresh_error = None

    if should_refresh:
        try:
            payload = worldcup_team_data.collect(worldcup_team_data.SOURCE_URL, predictor.TEAM_METADATA_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            worldcup_team_data.write_csv(path.with_suffix(".csv"), payload["teams"])
            worldcup_team_data.write_markdown(path.with_suffix(".md"), payload)
            refresh_status = "refreshed"
            age_seconds = 0.0
        except Exception as exc:
            refresh_error = str(exc)
            if not path.exists():
                return {
                    "match": {
                        "worldcup_team_data": {
                            "status": "refresh_error",
                            "error": refresh_error,
                            "path": str(path.resolve()),
                        }
                    }
                }
            refresh_status = "stale_fallback"

    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return {
            "match": {
                "worldcup_team_data": {
                    "status": "file_error",
                    "error": str(exc),
                    "path": str(path.resolve()),
                }
            }
        }

    home_row = worldcup_standings_row(payload, teams.home, args.home)
    away_row = worldcup_standings_row(payload, teams.away, args.away)
    home_group_rows = _group_rows(payload, home_row.get("group") if home_row else None)
    away_group_rows = _group_rows(payload, away_row.get("group") if away_row else None)
    found = int(bool(home_row)) + int(bool(away_row))
    status = refresh_status if found == 2 else f"{refresh_status}_partial" if found == 1 else f"{refresh_status}_no_match"
    audit = {
        "status": status,
        "path": str(path.resolve()),
        "source": payload.get("source"),
        "generated_at": payload.get("generated_at"),
        "age_hours": round((age_seconds or 0.0) / 3600, 3),
        "cache_hours": float(args.worldcup_team_data_cache_hours),
        "home_found": bool(home_row),
        "away_found": bool(away_row),
        "refresh_error": refresh_error,
        "xg_status": "not_used; standings source does not provide xG",
        "home": home_row or None,
        "away": away_row or None,
    }
    context: dict = {"match": {"worldcup_team_data": audit}}
    home_context = worldcup_row_context(home_row)
    away_context = worldcup_row_context(away_row)
    if home_context:
        home_context.update(infer_group_motivation(home_row, home_group_rows))
        context["home"] = home_context
    if away_context:
        away_context.update(infer_group_motivation(away_row, away_group_rows))
        context["away"] = away_context
    return context


def cli_recent_xg_context(args: argparse.Namespace) -> dict:
    mapping = {
        "home": {
            "recent_xg_for": args.home_recent_xg_for,
            "recent_xg_against": args.home_recent_xg_against,
            "recent_xg_matches": args.home_recent_xg_matches,
            "recent_xg_source": args.home_recent_xg_source,
        },
        "away": {
            "recent_xg_for": args.away_recent_xg_for,
            "recent_xg_against": args.away_recent_xg_against,
            "recent_xg_matches": args.away_recent_xg_matches,
            "recent_xg_source": args.away_recent_xg_source,
        },
    }
    context: dict = {"match": {"recent_xg_input_status": "cli"}}
    for side, values in mapping.items():
        side_data = {key: value for key, value in values.items() if value is not None}
        if side_data and not side_data.get("recent_xg_source"):
            side_data["recent_xg_source"] = "cli"
        if side_data:
            context[side] = side_data
    return context if "home" in context or "away" in context else {}


def resolve_api_football_data(args: argparse.Namespace, teams: ResolvedTeams) -> dict:
    fallback_date = args.api_football_date or (teams.source or {}).get("date")
    football_data_key = getattr(args, "football_data_key", None)
    football_data_match_id = getattr(args, "football_data_match_id", None)
    provider_status = {
        "api_football": "missing_key" if not args.api_football_key else "fixture_not_found",
        "football_data": "missing_key" if not football_data_key else "match_not_found",
        "fotmob": "disabled" if args.no_fotmob else "match_not_found",
    }
    api_data: dict = {}
    fixture_id = args.api_football_fixture
    lookup_status = "missing_key"
    if args.api_football_key and fixture_id:
        lookup_status = "explicit_fixture"
    if args.api_football_key and not fixture_id and not args.no_api_football_auto_fixture:
        fixture_id = predictor.api_football_find_fixture(
            args.api_football_key,
            teams.home.name,
            teams.away.name,
            fallback_date,
            args.api_football_timezone,
            args.live_cache_hours,
        )
        lookup_status = "auto_fixture" if fixture_id else "fixture_not_found"
    if args.api_football_key:
        provider_status["api_football"] = "match" if fixture_id else "fixture_not_found"
        api_data = predictor.api_football_context(args.api_football_key, fixture_id, args.live_cache_hours)

    if not api_data and football_data_key:
        if not football_data_match_id:
            football_data_match_id = predictor.football_data_find_match(
                football_data_key,
                teams.home.name,
                teams.away.name,
                fallback_date,
                args.live_cache_hours,
            )
        provider_status["football_data"] = "match" if football_data_match_id else "match_not_found"
        api_data = predictor.football_data_context(football_data_key, football_data_match_id, args.live_cache_hours)
        lookup_status = "football_data_match" if football_data_match_id else "football_data_match_not_found"

    if not args.no_fotmob and (not api_data.get("lineups") or not api_data.get("injuries")):
        fotmob_id = predictor.fotmob_find_match_id(
            teams.home.name,
            teams.away.name,
            fallback_date,
            args.live_cache_hours,
        )
        provider_status["fotmob"] = "match" if fotmob_id else "match_not_found"
        fotmob_data = predictor.fotmob_context(fotmob_id, args.live_cache_hours)
        if fotmob_data:
            api_data = predictor.merge_live_context(api_data, fotmob_data)
            lookup_status = "fotmob_match" if not api_data.get("football_data_match_id") and not fixture_id else f"{lookup_status}_fotmob_match"
        elif not api_data:
            lookup_status = "missing_key_fotmob_not_found" if not args.api_football_key else f"{lookup_status}_fotmob_not_found"
        else:
            lookup_status = f"{lookup_status}_fotmob_not_found"
    api_data.setdefault("lookup_status", lookup_status)
    api_data.setdefault("fixture_id", fixture_id)
    api_data.setdefault("football_data_match_id", football_data_match_id)
    api_data["provider_status"] = provider_status
    return api_data


def resolve_prediction(args: argparse.Namespace, teams: ResolvedTeams, context_path: Path) -> dict:
    model_params, params_status, params_source, params_sha256, params_warning = load_prediction_params(args.params_file)
    context_data = predictor.load_context_file(str(context_path))
    predictor.validate_context(context_data)
    api_data = resolve_api_football_data(args, teams)
    match_context = predictor.build_match_context(teams.home, teams.away, context_data, api_data, model_params=model_params)
    live_odds = predictor.fetch_the_odds_api(args.the_odds_api_key, teams.home.name, teams.away.name)
    result = predictor.predict(
        teams.home,
        teams.away,
        neutral=args.neutral,
        context=match_context,
        poisson_model=args.poisson_model,
        dixon_coles_rho=args.dc_rho,
        draw_multiplier=args.draw_multiplier,
        live_odds=live_odds,
        market_weight=args.market_weight,
        params=model_params,
        elo_status=teams.elo_status,
        params_status=params_status,
    )
    if teams.source:
        result["data_source"] = teams.source
    if teams.warning:
        result["warning"] = teams.warning
    if params_warning:
        result["params_warning"] = params_warning
    if context_data.get("match", {}).get("recent_xg_debug"):
        result["recent_xg_debug"] = context_data["match"]["recent_xg_debug"]
    result["workflow"] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "context_file": str(context_path.resolve()),
        "api_football_status": api_data.get("lookup_status"),
        "api_football_fixture": api_data.get("fixture_id"),
        "live_data_source": api_data.get("source"),
        "live_data_provider_status": api_data.get("provider_status"),
        "football_data_match_id": api_data.get("football_data_match_id"),
        "recent_xg_input_status": context_data.get("match", {}).get("recent_xg_input_status", "missing"),
        "recent_xg_debug": context_data.get("match", {}).get("recent_xg_debug"),
        "params_status": params_status,
        "params_source": params_source,
        "params_sha256": params_sha256,
    }
    result["parameter_audit"] = {
        "status": params_status,
        "source": params_source,
        "sha256": params_sha256,
    }
    publication = predictor.publication_decision(result.get("data_quality"), api_data.get("lookup_status"))
    result["data_quality"]["publication_status"] = publication["status"]
    result["data_quality"]["publication_reasons"] = publication["reasons"]
    result["score_recommendation"] = predictor.score_recommendation(result)
    predictor.apply_recommendation_publication_gate(result)
    return result


def prediction_lean(result: dict) -> tuple[str, str]:
    probs = preferred_probabilities(result)
    candidates = [
        ("主队方向", pct_to_float(probs.get("home_win", "0%"))),
        ("平局方向", pct_to_float(probs.get("draw", "0%"))),
        ("客队方向", pct_to_float(probs.get("away_win", "0%"))),
    ]
    label, value = max(candidates, key=lambda item: item[1])
    return label, f"{value:.1f}%"


def market_value_hint(result: dict) -> str:
    if not result.get("market_implied_probabilities"):
        return ""
    return "\n⚠️ 赔率分歧提示：模型概率与市场隐含概率存在差异，仅作为风险路径观察，不构成任何建议。"


def compact_context_line(context: dict) -> str:
    mode = context.get("match", {}).get("news_impact_mode", "review-only")
    home = context.get("home", {})
    away = context.get("away", {})
    return (
        f"新闻模式：{mode}；"
        f"{home.get('team', '主队')} Elo修正 {home.get('elo_delta', 0)}, xG修正 {home.get('xg_delta', 0)}；"
        f"{away.get('team', '客队')} Elo修正 {away.get('elo_delta', 0)}, xG修正 {away.get('xg_delta', 0)}。"
    )


def reliability_notes(result: dict, context: dict, article_count: int) -> list[str]:
    probs = preferred_probabilities(result)
    values = [
        pct_to_float(probs.get("home_win", "0%")),
        pct_to_float(probs.get("draw", "0%")),
        pct_to_float(probs.get("away_win", "0%")),
    ]
    favorite = max(values)
    second = sorted(values, reverse=True)[1]
    mode = context.get("match", {}).get("news_impact_mode", "review-only")
    notes = [
        f"胜平负最强方向领先第二方向 {favorite - second:.1f} 个百分点。",
        f"新闻样本 {article_count} 条；新闻模式：{mode}。",
    ]
    if mode == "review-only":
        notes.append("新闻/Gemini 默认只做证据审查，不直接改 Elo/xG。")
    else:
        notes.append("conservative 参数仅为兼容保留；数值候选已转入 shadow，不直接改 Elo/xG。")
    if article_count < 8:
        notes.append("新闻样本偏少，结论主要依赖 Elo 和模型参数。")
    notes.append("比分概率天然分散，最高比分不是确定结论。")
    return notes


def profile_line(team_profile: dict, bucket: str, label: str) -> str:
    rows = team_profile.get(f"{bucket}_evidence") or []
    team = team_profile.get("team", "球队")
    if not rows:
        return f"{team} {label}：暂无可直接引用证据，发布前需要人工补充。"
    title = rows[0].get("title") or ""
    source = rows[0].get("source") or "source"
    return f"{team} {label}：线索来自 {source}，{title}"


def build_profile_section(team_profiles: dict | None) -> str:
    if not team_profiles:
        return "本次未生成球队画像。"
    home_profile = team_profiles.get("home", {})
    away_profile = team_profiles.get("away", {})
    return "\n".join(
        [
            profile_line(home_profile, "player", "关键球员/首发"),
            profile_line(home_profile, "tactical", "战术"),
            profile_line(home_profile, "strength", "优点"),
            profile_line(home_profile, "weakness", "隐患"),
            profile_line(away_profile, "player", "关键球员/首发"),
            profile_line(away_profile, "tactical", "战术"),
            profile_line(away_profile, "strength", "优点"),
            profile_line(away_profile, "weakness", "隐患"),
        ]
    )


def build_controlled_xhs_note(
    home: str,
    away: str,
    result: dict,
    context: dict,
    report_path: Path,
    profile_report_path: Path | None,
    lean: str,
    lean_prob: str,
    likely_score: str,
    score_line: str,
    resistance_paths: str,
    reliability_lines: str,
    profile_section: str,
    market_hint: str,
) -> str:
    data_quality = result.get("data_quality") or {}
    grade = data_quality.get("confidence_grade", "C")
    publication_status = data_quality.get("publication_status", "review_required")
    probs = preferred_probabilities(result)
    raw_probs = result.get("raw_probabilities", {})
    xg = result.get("expected_goals", {})
    multi = result.get("multi_factor_view") or {}
    low_draws = multi.get("low_score_draws") or {}
    recommendation = result.get("score_recommendation") or predictor.score_recommendation(result)
    primary_row = recommendation.get("primary_score") or {}
    alternative_rows = recommendation.get("alternative_scores") or []
    primary_text = f"{primary_row.get('score', '待定')}（{primary_row.get('probability', 'N/A')}）"
    alternative_text = " / ".join(
        f"{row.get('score')}（{row.get('probability')}）" for row in alternative_rows
    ) or "待定"
    attention_text = "\n".join(f"- {item}" for item in recommendation.get("special_attention") or ["无额外标注"])
    profile_report_line = f"- 球员/战术/优缺点报告：{profile_report_path.resolve()}" if profile_report_path else ""
    if publication_status == "draft_only":
        main_direction = "实时数据覆盖不足，本场仅保留为内部草稿，不建议发布强结论。"
        cover_direction = "观察为主"
    elif publication_status == "review_required":
        main_direction = f"模型暂倾向：{lean}（{lean_prob}），发布前必须复核数据。"
        cover_direction = "待复核"
    else:
        main_direction = f"模型倾向：{lean}（{lean_prob}）。"
        cover_direction = f"{lean} {lean_prob}"

    return f"""# 小红书足球赛前数据观察草稿

## 标题备选
1. {home} vs {away}：赛前数据复盘
2. {home} vs {away}：比分区间与低概率路径
3. {home} vs {away}：模型倾向和风险观察

## 封面字
{home} vs {away}
{cover_direction}
比分区间：{likely_score}

## 正文
### 主方向
{main_direction}
胜平负概率采用校准/市场融合后的口径：主胜 {probs.get('home_win', 'N/A')} / 平局 {probs.get('draw', 'N/A')} / 客胜 {probs.get('away_win', 'N/A')}。
原始模型概率仅用于审计：主胜 {raw_probs.get('home_win', 'N/A')} / 平局 {raw_probs.get('draw', 'N/A')} / 客胜 {raw_probs.get('away_win', 'N/A')}。

### 比分区间
预期进球：{home} {xg.get('home', 'N/A')} - {xg.get('away', 'N/A')} {away}
首选比分：{primary_text}
次选比分：{alternative_text}

### 特别注意
{attention_text}

### 风险路径
低比分平局：0-0 {low_draws.get('0-0', 'N/A')} / 1-1 {low_draws.get('1-1', 'N/A')}
低概率路径：{resistance_paths}
{market_hint}

### 数据依据
数据质量：{grade}
{json.dumps(data_quality, ensure_ascii=False)}
{compact_context_line(context)}

球员/战术/优缺点：
{profile_section}

可靠性折扣：
{reliability_lines}

### 免责声明
仅做赛前数据观察，不构成任何建议。临场首发、伤停和市场数据变化可能影响判断。

## 话题
#世界杯 #足球 #赛前分析 #足球数据 #足球观察 #数据分析 #体育内容 #世界杯赛程

## 发布前人工检查
- 打开新闻报告链接确认：{report_path.resolve()}
{profile_report_line}
"""


def _legacy_build_xhs_note(
    home: str,
    away: str,
    result: dict,
    context: dict,
    report_path: Path,
    team_profiles: dict | None,
    profile_report_path: Path | None,
) -> str:
    lean, lean_prob = prediction_lean(result)
    top_scores = result.get("top_scores") or []
    likely_score = top_scores[0]["score"] if top_scores else "待定"
    score_line = " / ".join(f"{row['score']}({row['probability']})" for row in top_scores[:5])
    probs = preferred_probabilities(result)
    raw_probs = result.get("raw_probabilities", {})
    xg = result.get("expected_goals", {})
    ou = result.get("over_under_2_5", {})
    btts = result.get("btts", {})
    multi = result.get("multi_factor_view") or {}
    low_draws = multi.get("low_score_draws") or {}
    resistance_paths = " / ".join(
        f"{row['score']}({row['probability']})"
        for row in (multi.get("upset_or_resistance_paths") or [])[:3]
    ) or "暂无"
    reliability_lines = "\n".join(f"- {item}" for item in reliability_notes(result, context, len(context.get("all_evidence", []))))
    profile_section = build_profile_section(team_profiles)
    profile_report_line = f"- 球员/战术/优缺点报告：{profile_report_path.resolve()}" if profile_report_path else ""
    market_hint = market_value_hint(result)
    return build_controlled_xhs_note(
        home,
        away,
        result,
        context,
        report_path,
        profile_report_path,
        lean,
        lean_prob,
        likely_score,
        score_line,
        resistance_paths,
        reliability_lines,
        profile_section,
        market_hint,
    )

    return f"""# 小红书足球赛前数据观察草稿

## 标题备选
1. {home} vs {away}：模型倾向 {lean_prob}，比分更像 {likely_score}
2. {home} vs {away}：赛前数据观察和低概率路径
3. {home} vs {away}：比分区间与风险路径观察

## 封面字
{home} vs {away}
模型头号比分：{likely_score}
{lean} {lean_prob}

## 正文
先说结论：模型倾向 **{lean}**，但不写绝对结论。

胜平负概率（已使用校准/市场融合后的口径）：
主胜 {probs.get('home_win', 'N/A')} / 平局 {probs.get('draw', 'N/A')} / 客胜 {probs.get('away_win', 'N/A')}

原始模型概率只做审计参考：
主胜 {raw_probs.get('home_win', 'N/A')} / 平局 {raw_probs.get('draw', 'N/A')} / 客胜 {raw_probs.get('away_win', 'N/A')}

预期进球：
{home} {xg.get('home', 'N/A')} - {xg.get('away', 'N/A')} {away}

比分区间：
{score_line}

风险路径：
低比分平局：0-0 {low_draws.get('0-0', 'N/A')} / 1-1 {low_draws.get('1-1', 'N/A')}
爆冷/抵抗路径：{resistance_paths}

大小球：
大 2.5：{ou.get('over', 'N/A')}
小 2.5：{ou.get('under', 'N/A')}

双方进球：
是：{btts.get('yes', 'N/A')}
否：{btts.get('no', 'N/A')}

数据依据：
{compact_context_line(context)}

球员/战术/优缺点：
{profile_section}

可靠性折扣：
{reliability_lines}
{market_hint}

免责声明：
仅做赛前数据复盘，不构成任何建议。临场首发和伤停更新可能明显改变模型倾向。

## 话题
#世界杯 #足球 #赛前分析 #足球数据 #足球观察 #数据分析 #体育内容 #世界杯赛程

## 发布前人工检查
- 打开新闻报告链接确认：{report_path.resolve()}
{profile_report_line}
- 发布前运行统一风控词检查。
"""


def sanitize_xhs_text(text: str) -> str:
    cleaned = sanitize_publication_text(text)
    assert_safe_publication_text(cleaned)
    return cleaned


def build_xhs_note(
    home: str,
    away: str,
    result: dict,
    context: dict,
    report_path: Path,
    team_profiles: dict | None,
    profile_report_path: Path | None,
) -> str:
    lean, lean_prob = prediction_lean(result)
    probs = preferred_probabilities(result)
    raw_probs = result.get("raw_probabilities") or {}
    xg = result.get("expected_goals") or {}
    top_scores = result.get("top_scores") or []
    score_line = " / ".join(f"{row.get('score')}({row.get('probability')})" for row in top_scores[:5]) or "待定"
    likely_score = top_scores[0].get("score", "待定") if top_scores else "待定"
    multi = result.get("multi_factor_view") or {}
    low_draws = multi.get("low_score_draws") or {}
    resistance_paths = " / ".join(
        f"{row.get('score')}({row.get('probability')})"
        for row in (multi.get("upset_or_resistance_paths") or [])[:3]
    ) or "待定"
    data_quality = result.get("data_quality") or {}
    grade = data_quality.get("confidence_grade", "C")
    level = publish_level(grade)
    if result.get("market_implied_probabilities"):
        probability_source = "融合概率"
        market_hint = "市场数据与模型存在分歧时，仅作比赛不确定性观察。"
    elif result.get("calibrated_probabilities"):
        probability_source = "校准概率"
        market_hint = "暂未接入可用市场数据。"
    else:
        probability_source = "原始概率"
        market_hint = "暂未接入可用市场数据。"
    profile_line = f"\n球员/战术报告：{profile_report_path.resolve()}" if profile_report_path else ""
    lead_line, cover_line = publication_copy(level, lean, lean_prob)
    disclaimer = "\n".join(DISCLAIMER_LINES)

    note = f"""# 小红书世界杯赛前数据观察

## 标题备选
1. {home} vs {away}：赛前数据观察
2. {home} vs {away}：模型概率与比分区间
3. {home} vs {away}：比赛不确定性观察

## 封面字
{home} vs {away}
{cover_line}
比分区间：{likely_score}

## 正文
{lead_line}

胜平负使用{probability_source}口径：
主胜 {probs.get('home_win', 'N/A')} / 平局 {probs.get('draw', 'N/A')} / 客胜 {probs.get('away_win', 'N/A')}
概率仅代表当前数据下的模型估计。

原始模型概率只做审计：
主胜 {raw_probs.get('home_win', 'N/A')} / 平局 {raw_probs.get('draw', 'N/A')} / 客胜 {raw_probs.get('away_win', 'N/A')}

预期进球：
{home} {xg.get('home', 'N/A')} - {xg.get('away', 'N/A')} {away}

高概率比分区间：
{score_line}

低概率路径：
低比分平局：0-0 {low_draws.get('0-0', 'N/A')} / 1-1 {low_draws.get('1-1', 'N/A')}
其他路径：{resistance_paths}

市场数据观察：
{market_hint}

数据完整度：
{json.dumps(data_quality, ensure_ascii=False)}
publish_level：{level}

复核清单：
- 首发和伤停是否更新
- recent xG 是否覆盖两队
- 市场数据方向是否和模型方向一致
- 赛制、战意、体能是否有人工上下文

资料路径：
新闻报告：{report_path.resolve()}{profile_line}

免责声明：
{disclaimer}

## 话题
#世界杯 #足球 #赛前分析 #足球数据 #足球观察 #数据分析 #体育内容 #世界杯赛程

## 评论区互动
你觉得哪场最容易出意外？
"""
    return sanitize_xhs_text(note)


def write_run_summary(
    path: Path,
    home: str,
    away: str,
    context_path: Path,
    report_path: Path,
    prediction_path: Path,
    note_path: Path,
    profile_path: Path | None,
    profile_report_path: Path | None,
    result: dict,
    article_count: int,
    context: dict,
) -> None:
    lean, lean_prob = prediction_lean(result)
    recommendation = result.get("score_recommendation") or predictor.score_recommendation(result)
    trusted_news = result.get("trusted_news") or {}
    trusted_counts = trusted_news.get("counts") or {}
    primary = recommendation.get("primary_score") or {}
    alternatives = recommendation.get("alternative_scores") or []
    alternative_text = " / ".join(
        f"{row.get('score')} ({row.get('probability')})" for row in alternatives
    ) or "N/A"
    lines = [
        f"# One-click Prediction Run: {home} vs {away}",
        "",
        f"- Lean: {lean} ({lean_prob})",
        f"- Primary score: {primary.get('score', 'N/A')} ({primary.get('probability', 'N/A')})",
        f"- Alternative scores: {alternative_text}",
        f"- Special attention: {' / '.join(recommendation.get('special_attention') or ['None'])}",
        f"- Expected goals: {result['expected_goals']['home']} - {result['expected_goals']['away']}",
        f"- News articles: {article_count}",
        f"- News status: {result.get('news_status')}",
        f"- Data quality: {(result.get('data_quality') or {}).get('confidence_grade')}",
        f"- Publication status: {(result.get('data_quality') or {}).get('publication_status')}",
        f"- News impact mode: {context.get('match', {}).get('news_impact_mode')}",
        f"- Trusted news status: {trusted_news.get('status', 'unavailable')}",
        f"- Trusted news events: {trusted_counts.get('events', 0)}",
        f"- Confirmed/probable high-impact events: {trusted_counts.get('confirmed_high_impact', 0)} / {trusted_counts.get('probable_high_impact', 0)}",
        "- Trusted news numeric impact: shadow-only (applied_to_model=false)",
        "",
        "## Reliability Notes",
        "",
        *[f"- {item}" for item in reliability_notes(result, context, article_count)],
        "",
        "## Files",
        "",
        f"- Context JSON: {context_path.resolve()}",
        f"- News report: {report_path.resolve()}",
        f"- Prediction JSON: {prediction_path.resolve()}",
        f"- XHS note draft: {note_path.resolve()}",
        *( [f"- Team profiles JSON: {profile_path.resolve()}"] if profile_path else [] ),
        *( [f"- Team profiles report: {profile_report_path.resolve()}"] if profile_report_path else [] ),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect news, predict score, and generate a Xiaohongshu note.")
    parser.add_argument("home", help="Listed-first team name")
    parser.add_argument("away", help="Listed-second team name")
    venue_group = parser.add_mutually_exclusive_group()
    venue_group.add_argument("--venue-mode", choices=("auto", "neutral", "home"), dest="venue_mode")
    venue_group.add_argument("--neutral", action="store_const", const="neutral", dest="venue_mode")
    venue_group.add_argument("--home-advantage", action="store_const", const="home", dest="venue_mode")
    parser.set_defaults(venue_mode="auto")
    parser.add_argument("--venue-country", help="Venue country/team code used by automatic venue resolution")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "predictions"))
    parser.add_argument("--slug")
    parser.add_argument("--cache-minutes", type=float, default=30.0)
    parser.add_argument("--max-articles", type=int, default=25)
    parser.add_argument("--news-engine", choices=("legacy", "async", "async-llm"), default="legacy")
    parser.add_argument("--gemini-api-key", default=predictor.read_env_var("GEMINI_API_KEY"))
    parser.add_argument("--gemini-model", default="gemini-1.5-flash")
    parser.add_argument("--profile-cache-minutes", type=float, default=60.0)
    parser.add_argument("--max-profile-articles", type=int, default=18)
    parser.add_argument("--skip-team-profiles", action="store_true")
    parser.add_argument("--news-home-name")
    parser.add_argument("--news-away-name")
    parser.add_argument("--manual-context-file")
    parser.add_argument("--recent-xg-file", help="JSON file with latest rolling xG fields for teams")
    parser.add_argument(
        "--fotmob-xg-file",
        default=str(DEFAULT_FOTMOB_XG_FILE),
        help="FotMob World Cup tournament xG/xGA shadow file. It is never applied to model probabilities.",
    )
    parser.add_argument("--scrapling-xg-config", help="Reviewed Scrapling source config for automatic recent xG collection")
    parser.add_argument("--scrapling-xg-html-file", help="Parse a saved authorized xG page instead of making a request")
    parser.add_argument("--worldcup-team-data-file", default=str(DEFAULT_WORLDCUP_TEAM_DATA_FILE))
    parser.add_argument("--worldcup-team-data-cache-hours", type=float, default=0.25)
    parser.add_argument("--no-worldcup-team-data", action="store_true", help="Disable Scrapling World Cup standings drilldown")
    parser.add_argument("--xhs-rank-file", default=str(DEFAULT_XHS_RANK_FILE))
    parser.add_argument("--xhs-player-profiles-file", default=str(DEFAULT_XHS_PLAYER_PROFILES_FILE))
    parser.add_argument("--xhs-player-cache-hours", type=float, default=24.0)
    parser.add_argument("--refresh-xhs-player-data", action="store_true", help="Refresh and attach XHS scorer/assist context. Intended for post-match runs only.")
    parser.add_argument("--no-xhs-player-data", action="store_true", help="Disable XHS scorer/assist context entirely")
    parser.add_argument("--home-recent-xg-for", type=float)
    parser.add_argument("--home-recent-xg-against", type=float)
    parser.add_argument("--home-recent-xg-matches", type=int)
    parser.add_argument("--home-recent-xg-source")
    parser.add_argument("--away-recent-xg-for", type=float)
    parser.add_argument("--away-recent-xg-against", type=float)
    parser.add_argument("--away-recent-xg-matches", type=int)
    parser.add_argument("--away-recent-xg-source")
    parser.add_argument("--news-impact", choices=("review-only", "conservative"), default="review-only")
    parser.add_argument("--elo-cache-hours", type=float, default=12.0)
    parser.add_argument("--no-world-elo", action="store_true")
    parser.add_argument("--allow-default-elo", action="store_true")
    parser.add_argument("--params-file")
    parser.add_argument("--home-elo", type=float)
    parser.add_argument("--away-elo", type=float)
    parser.add_argument("--home-gf", type=float)
    parser.add_argument("--home-ga", type=float)
    parser.add_argument("--away-gf", type=float)
    parser.add_argument("--away-ga", type=float)
    parser.add_argument("--api-football-key", default=predictor.read_env_var("API_FOOTBALL_KEY"))
    parser.add_argument("--api-football-fixture", type=int)
    parser.add_argument("--api-football-date", help="Match date YYYY-MM-DD used to auto-find API-Football fixture")
    parser.add_argument("--api-football-timezone", default="Asia/Shanghai")
    parser.add_argument("--no-api-football-auto-fixture", action="store_true")
    parser.add_argument("--football-data-key", default=predictor.read_env_var("FOOTBALL_DATA_API_KEY"))
    parser.add_argument("--football-data-match-id", type=int)
    parser.add_argument("--no-fotmob", action="store_true", help="Disable free FotMob fallback for lineups/injuries")
    parser.add_argument("--the-odds-api-key", default=predictor.read_env_var("THE_ODDS_API_KEY"))
    parser.add_argument("--live-cache-hours", type=float, default=0.25)
    parser.add_argument("--poisson-model", choices=("independent", "dixon-coles", "blend"), default="blend")
    parser.add_argument("--dc-rho", type=float)
    parser.add_argument("--draw-multiplier", type=float)
    parser.add_argument("--market-weight", type=float, default=0.20)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(args.out_dir) / f"{timestamp}_{args.slug or safe_slug(f'{args.home}_vs_{args.away}')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    context_path = run_dir / "context.json"
    report_path = run_dir / "news_report.md"
    profile_path = run_dir / "team_profiles.json"
    profile_report_path = run_dir / "team_profiles.md"
    prediction_path = run_dir / "prediction.json"
    note_path = run_dir / "xhs_note.md"
    summary_path = run_dir / "run_summary.md"

    teams = resolve_teams(args)
    fixture_date = (teams.source or {}).get("date") or args.api_football_date
    venue_resolution = resolve_venue_assumption(args, teams)
    args.neutral = venue_resolution["neutral"]
    news_home, news_away = resolve_news_names(args, teams)
    context, articles, news_writer = collect_news_context(args, news_home, news_away)
    context = apply_news_impact_mode(context, args.news_impact)
    context["match"]["input_home"] = args.home
    context["match"]["input_away"] = args.away
    context["match"]["news_search_home"] = news_home
    context["match"]["news_search_away"] = news_away
    context["match"]["news_engine"] = args.news_engine
    context["match"]["venue_resolution"] = venue_resolution
    if teams.source:
        context["match"]["fixture_tournament"] = teams.source.get("tournament")
        context["match"]["fixture_date"] = teams.source.get("date")
        context["match"]["fixture_venue"] = teams.source.get("venue")
    context = deep_merge(context, load_worldcup_team_drilldown(args, teams))
    context = deep_merge(context, load_pre_match_team_stats(args.home, args.away, fixture_date))
    if args.no_xhs_player_data:
        xhs_player_status = {"status": "disabled", "applied": False}
    elif args.refresh_xhs_player_data:
        xhs_player_status = xhs_player_data.refresh_player_data(
            Path(args.xhs_rank_file),
            Path(args.xhs_player_profiles_file),
            cache_hours=args.xhs_player_cache_hours,
        )
        context = deep_merge(
            context,
            xhs_player_data.build_match_player_context(
                args.home,
                args.away,
                predictor.load_team_metadata(),
                Path(args.xhs_rank_file),
                Path(args.xhs_player_profiles_file),
                xhs_player_status,
            ),
        )
    else:
        xhs_player_status = xhs_player_data.cached_player_data_status(
            Path(args.xhs_rank_file),
            Path(args.xhs_player_profiles_file),
            max_age_hours=args.xhs_player_cache_hours,
            prediction_date=fixture_date,
        )
        context = deep_merge(
            context,
            xhs_player_data.build_match_player_context(
                args.home,
                args.away,
                predictor.load_team_metadata(),
                Path(args.xhs_rank_file),
                Path(args.xhs_player_profiles_file),
                xhs_player_status,
            ),
        )
    recent_xg_file, scrapling_status = prepare_scrapling_recent_xg(args, run_dir)
    recent_xg_context = load_recent_xg_context(recent_xg_file, teams, args)
    context = deep_merge(context, recent_xg_context)
    context["match"]["scrapling_xg"] = scrapling_status
    if scrapling_status["status"] == "loaded":
        debug = context["match"].get("recent_xg_debug") or {}
        found = int(bool(debug.get("home_recent_xg_found"))) + int(bool(debug.get("away_recent_xg_found")))
        context["match"]["recent_xg_input_status"] = (
            "scrapling" if found == 2 else "scrapling_partial" if found == 1 else "scrapling_no_match"
        )
    context = deep_merge(context, cli_recent_xg_context(args))
    context = deep_merge(context, load_manual_context(args.manual_context_file))
    context = deep_merge(context, load_recent_xg_context(recent_xg_file, teams, args))
    fotmob_xg_shadow = load_fotmob_xg_shadow(args.fotmob_xg_file, teams)
    context["match"]["fotmob_xg_shadow"] = {
        "status": fotmob_xg_shadow.get("status"),
        "mode": "shadow",
        "applied_to_model": False,
        "model_weight": 0.0,
        "source": fotmob_xg_shadow.get("source"),
        "fetched_at": fotmob_xg_shadow.get("fetched_at"),
    }
    context["match"]["venue_resolution"] = venue_resolution
    context_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    news_writer.write_report(report_path, news_home, news_away, context)

    team_profiles = None
    if not args.skip_team_profiles:
        team_profiles = profiles.build_profiles(news_home, news_away, args.profile_cache_minutes, args.max_profile_articles)
        profile_path.write_text(json.dumps(team_profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        profiles.write_report(profile_report_path, team_profiles)

    result = resolve_prediction(args, teams, context_path)
    result = apply_trusted_news_publication_gate(result, context)
    result["fotmob_xg_shadow"] = fotmob_xg_shadow
    result["team_player_context"] = team_player_context_summary(context)
    result["workflow"].update(
        {
            "news_report": str(report_path.resolve()),
            "xhs_note": str(note_path.resolve()),
            "articles": len(articles),
            "news_search_home": news_home,
            "news_search_away": news_away,
            "news_impact": args.news_impact,
            "trusted_news": result.get("trusted_news"),
            "news_impact_shadow": result.get("news_impact_shadow"),
            "reliability_notes": reliability_notes(result, context, len(articles)),
            "team_profiles": str(profile_path.resolve()) if team_profiles else None,
            "team_profiles_report": str(profile_report_path.resolve()) if team_profiles else None,
            "scrapling_xg": scrapling_status,
            "worldcup_team_data": context.get("match", {}).get("worldcup_team_data"),
            "xhs_player_data": xhs_player_status,
            "venue_resolution": venue_resolution,
            "fotmob_xg_shadow_status": fotmob_xg_shadow.get("status"),
            "fotmob_xg_applied_to_model": False,
            "fotmob_xg_model_weight": 0.0,
            "publish_level": publish_level((result.get("data_quality") or {}).get("confidence_grade")),
        }
    )
    prediction_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    note_path.write_text(
        build_xhs_note(args.home, args.away, result, context, report_path, team_profiles, profile_report_path if team_profiles else None),
        encoding="utf-8",
    )
    write_run_summary(
        summary_path,
        args.home,
        args.away,
        context_path,
        report_path,
        prediction_path,
        note_path,
        profile_path if team_profiles else None,
        profile_report_path if team_profiles else None,
        result,
        len(articles),
        context,
    )

    lean, lean_prob = prediction_lean(result)
    output = {
        "run_dir": str(run_dir.resolve()),
        "context": str(context_path.resolve()),
        "news_report": str(report_path.resolve()),
        "prediction": str(prediction_path.resolve()),
        "xhs_note": str(note_path.resolve()),
        "summary": str(summary_path.resolve()),
        "team_profiles": str(profile_path.resolve()) if team_profiles else None,
        "team_profiles_report": str(profile_report_path.resolve()) if team_profiles else None,
        "articles": len(articles),
        "news_engine": args.news_engine,
        "news_impact": args.news_impact,
        "news_status": result.get("news_status"),
        "trusted_news": result.get("trusted_news"),
        "news_impact_shadow": result.get("news_impact_shadow"),
        "xhs_player_data": xhs_player_status,
        "lean": lean,
        "lean_probability": lean_prob,
        "top_scores": result["top_scores"][:5],
        "score_recommendation": result.get("score_recommendation"),
        "expected_goals": result["expected_goals"],
        "raw_probabilities": result.get("raw_probabilities"),
        "calibrated_probabilities": result.get("calibrated_probabilities"),
        "market_implied_probabilities": result.get("market_implied_probabilities"),
        "blended_probabilities": result.get("blended_probabilities"),
        "data_quality": result.get("data_quality"),
        "publication_status": (result.get("data_quality") or {}).get("publication_status"),
        "publication_reasons": (result.get("data_quality") or {}).get("publication_reasons"),
        "parameter_audit": result.get("parameter_audit"),
        "api_football_status": result.get("workflow", {}).get("api_football_status"),
        "api_football_fixture": result.get("workflow", {}).get("api_football_fixture"),
        "live_data_source": result.get("workflow", {}).get("live_data_source"),
        "live_data_provider_status": result.get("workflow", {}).get("live_data_provider_status"),
        "football_data_match_id": result.get("workflow", {}).get("football_data_match_id"),
        "recent_xg_input_status": result.get("workflow", {}).get("recent_xg_input_status"),
        "recent_xg_debug": result.get("recent_xg_debug"),
        "fotmob_xg_shadow": result.get("fotmob_xg_shadow"),
        "scrapling_xg": result.get("workflow", {}).get("scrapling_xg"),
        "worldcup_team_data": result.get("workflow", {}).get("worldcup_team_data"),
        "team_player_context": result.get("team_player_context"),
        "odds_api_loaded": bool(args.the_odds_api_key),
        "market_value_analysis": result.get("market_value_analysis"),
        "multi_factor_view": result.get("multi_factor_view"),
        "model_details": result.get("model_details"),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
