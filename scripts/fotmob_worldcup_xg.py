#!/usr/bin/env python3
"""Collect World Cup tournament xG/xGA as a zero-weight shadow feature.

FotMob is an unofficial, best-effort source in this project. The collector is
deliberately cached, keeps provider status explicit, and never writes into the
rolling recent_xg input used by the production model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import worldcup_predictor as predictor


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROVIDER_MAP = SCRIPT_DIR / "worldcup_team_provider_ids.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "fotmob_worldcup_xg.latest.json"
DEFAULT_HISTORY_OUTPUT = SCRIPT_DIR / "fotmob_worldcup_match_xg.latest.json"
DEFAULT_LEAGUE_ID = 77
DEFAULT_SEASON_ID = 24254


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp_path, path)


def load_provider_mapping(path: Path = DEFAULT_PROVIDER_MAP) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    teams = payload.get("teams")
    if not isinstance(teams, list):
        raise ValueError(f"provider mapping must contain a teams list: {path}")
    return payload


def validate_provider_mapping(mapping: dict, metadata: dict | None = None) -> dict:
    rows = mapping.get("teams") or []
    metadata = metadata or predictor.load_team_metadata()
    metadata_codes = {str(row.get("code") or "").upper() for row in metadata.get("teams") or []}
    codes = [str(row.get("code") or "").upper() for row in rows]
    ids = [row.get("fotmob_id") for row in rows]
    duplicate_codes = sorted({code for code in codes if code and codes.count(code) > 1})
    duplicate_ids = sorted({value for value in ids if value is not None and ids.count(value) > 1})
    missing_codes = sorted(metadata_codes.difference(codes))
    unknown_codes = sorted(set(codes).difference(metadata_codes))
    invalid_rows = [
        index
        for index, row in enumerate(rows)
        if not row.get("code") or row.get("fotmob_id") is None or not row.get("fotmob_name")
    ]
    status = "valid" if not (duplicate_codes or duplicate_ids or missing_codes or unknown_codes or invalid_rows) else "invalid"
    return {
        "status": status,
        "rows": len(rows),
        "duplicate_codes": duplicate_codes,
        "duplicate_fotmob_ids": duplicate_ids,
        "missing_codes": missing_codes,
        "unknown_codes": unknown_codes,
        "invalid_row_indexes": invalid_rows,
    }


def mapping_indexes(mapping: dict) -> tuple[dict[int, dict], dict[str, dict]]:
    by_id: dict[int, dict] = {}
    by_code: dict[str, dict] = {}
    for row in mapping.get("teams") or []:
        code = str(row.get("code") or "").upper()
        fotmob_id = row.get("fotmob_id")
        if code and fotmob_id is not None:
            normalized = dict(row)
            normalized["code"] = code
            normalized["fotmob_id"] = int(fotmob_id)
            by_id[int(fotmob_id)] = normalized
            by_code[code] = normalized
    return by_id, by_code


def fetch_deep_stat(stat: str, league_id: int, season_id: int, cache_hours: float) -> dict:
    return predictor.fetch_fotmob_json(
        "data/leagueseasondeepstats",
        {
            "id": str(league_id),
            "season": str(season_id),
            "type": "teams",
            "stat": stat,
            "slug": "world-cup-teams",
        },
        cache_hours,
    )


def fetch_league(league_id: int, cache_hours: float) -> dict:
    return predictor.fetch_fotmob_json(
        "data/leagues",
        {"id": str(league_id), "ccode3": "CHN_MA"},
        cache_hours,
    )


def stat_rows(payload: dict, expected_stat: str) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for row in payload.get("statsData") or []:
        stat = row.get("statValue") or {}
        team_id = row.get("teamId") or row.get("id")
        if team_id is None or stat.get("name") != expected_stat:
            continue
        try:
            value = float(stat.get("value"))
        except (TypeError, ValueError):
            continue
        out[int(team_id)] = {
            "team_id": int(team_id),
            "name": row.get("name"),
            "value": value,
            "rank": row.get("rank"),
            "goals": (row.get("substatValue") or {}).get("value"),
        }
    return out


def played_rows(league_payload: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for section in league_payload.get("table") or []:
        data = section.get("data") or {}
        for table in data.get("tables") or []:
            all_rows = ((table.get("table") or {}).get("all") or [])
            for row in all_rows:
                team_id = row.get("id")
                played = row.get("played")
                if team_id is None or played is None:
                    continue
                out[int(team_id)] = max(out.get(int(team_id), 0), int(played))
    return out


def build_current_snapshot(
    mapping: dict,
    xg_payload: dict,
    xga_payload: dict,
    league_payload: dict,
    *,
    league_id: int,
    season_id: int,
) -> dict:
    validation = validate_provider_mapping(mapping)
    if validation["status"] != "valid":
        raise ValueError(f"invalid provider mapping: {validation}")
    by_id, _ = mapping_indexes(mapping)
    xg = stat_rows(xg_payload, "expected_goals_team")
    xga = stat_rows(xga_payload, "expected_goals_conceded_team")
    played = played_rows(league_payload)
    teams: dict[str, dict] = {}
    missing: list[str] = []
    for fotmob_id, entity in sorted(by_id.items(), key=lambda item: item[1]["code"]):
        attack = xg.get(fotmob_id)
        defense = xga.get(fotmob_id)
        matches = played.get(fotmob_id, 0)
        complete = bool(attack and defense and matches > 0)
        if not complete:
            missing.append(entity["code"])
        teams[entity["code"]] = {
            "code": entity["code"],
            "fotmob_id": fotmob_id,
            "fotmob_name": entity["fotmob_name"],
            "matches": matches,
            "tournament_xg_for_total": attack.get("value") if attack else None,
            "tournament_xg_against_total": defense.get("value") if defense else None,
            "tournament_xg_for_per_match": round(attack["value"] / matches, 4) if attack and matches else None,
            "tournament_xg_against_per_match": round(defense["value"] / matches, 4) if defense and matches else None,
            "goals": attack.get("goals") if attack else None,
            "rank_xg": attack.get("rank") if attack else None,
            "rank_xga": defense.get("rank") if defense else None,
            "status": "available" if complete else "partial",
        }
    return {
        "schema_version": 1,
        "mode": "shadow",
        "applied_to_model": False,
        "model_weight": 0.0,
        "source": "FotMob",
        "source_type": "unofficial_web_endpoint",
        "league_id": league_id,
        "season_id": season_id,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "status": "complete" if not missing else "partial",
        "mapping_validation": validation,
        "missing_codes": missing,
        "teams": teams,
    }


def extract_match_xg(payload: dict) -> tuple[float | None, float | None]:
    categories = (((payload.get("content") or {}).get("stats") or {}).get("Periods") or {}).get("All", {}).get("stats") or []
    for category in categories:
        for row in category.get("stats") or []:
            if row.get("key") != "expected_goals":
                continue
            values = row.get("stats") or []
            if len(values) != 2 or values[0] is None or values[1] is None:
                continue
            try:
                return float(values[0]), float(values[1])
            except (TypeError, ValueError):
                continue
    return None, None


def parse_score(value: object) -> tuple[int | None, int | None]:
    match = re.search(r"(\d+)\s*[-:]\s*(\d+)", str(value or ""))
    return (int(match.group(1)), int(match.group(2))) if match else (None, None)


def build_match_history(
    mapping: dict,
    league_payload: dict,
    *,
    cache_hours: float,
    request_pause_seconds: float = 0.05,
) -> dict:
    validation = validate_provider_mapping(mapping)
    if validation["status"] != "valid":
        raise ValueError(f"invalid provider mapping: {validation}")
    by_id, _ = mapping_indexes(mapping)
    fixtures = (league_payload.get("fixtures") or {}).get("allMatches") or []
    rows = []
    skipped = []
    for fixture in fixtures:
        status = fixture.get("status") or {}
        if not status.get("finished"):
            continue
        match_id = fixture.get("id")
        home_id = (fixture.get("home") or {}).get("id")
        away_id = (fixture.get("away") or {}).get("id")
        home_entity = by_id.get(int(home_id)) if home_id is not None else None
        away_entity = by_id.get(int(away_id)) if away_id is not None else None
        if not match_id or not home_entity or not away_entity:
            skipped.append({"match_id": match_id, "reason": "entity_mapping_missing"})
            continue
        try:
            details = predictor.fetch_fotmob_json("data/matchDetails", {"matchId": str(match_id)}, cache_hours)
        except Exception as exc:
            skipped.append(
                {
                    "match_id": match_id,
                    "reason": "match_details_fetch_failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        home_xg, away_xg = extract_match_xg(details)
        home_goals, away_goals = parse_score(status.get("scoreStr"))
        kickoff = status.get("utcTime")
        if home_xg is None or away_xg is None or home_goals is None or away_goals is None or not kickoff:
            skipped.append({"match_id": match_id, "reason": "completed_match_data_incomplete"})
            continue
        rows.append(
            {
                "match_id": int(match_id),
                "kickoff_utc": kickoff,
                "date": str(kickoff)[:10],
                "home_code": home_entity["code"],
                "away_code": away_entity["code"],
                "home_fotmob_id": int(home_id),
                "away_fotmob_id": int(away_id),
                "home_goals": home_goals,
                "away_goals": away_goals,
                "home_xg": home_xg,
                "away_xg": away_xg,
                "status": "completed",
            }
        )
        if request_pause_seconds:
            time.sleep(request_pause_seconds)
    rows.sort(key=lambda row: (row["kickoff_utc"], row["match_id"]))
    return {
        "schema_version": 1,
        "source": "FotMob",
        "source_type": "unofficial_web_endpoint",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "status": "available" if rows else "missing",
        "mapping_validation": validation,
        "matches": rows,
        "skipped": skipped,
    }


def collect(
    *,
    provider_map_path: Path = DEFAULT_PROVIDER_MAP,
    output_path: Path = DEFAULT_OUTPUT,
    history_output_path: Path | None = None,
    league_id: int = DEFAULT_LEAGUE_ID,
    season_id: int = DEFAULT_SEASON_ID,
    cache_hours: float = 6.0,
) -> dict:
    mapping = load_provider_mapping(provider_map_path)
    league = fetch_league(league_id, cache_hours)
    snapshot = build_current_snapshot(
        mapping,
        fetch_deep_stat("expected_goals_team", league_id, season_id, cache_hours),
        fetch_deep_stat("expected_goals_conceded_team", league_id, season_id, cache_hours),
        league,
        league_id=league_id,
        season_id=season_id,
    )
    atomic_write_json(output_path, snapshot)
    result = {
        "status": snapshot["status"],
        "output": str(output_path.resolve()),
        "teams": len(snapshot["teams"]),
        "missing_codes": snapshot["missing_codes"],
        "applied_to_model": False,
        "model_weight": 0.0,
    }
    if history_output_path is not None:
        history = build_match_history(mapping, league, cache_hours=max(cache_hours, 24.0))
        atomic_write_json(history_output_path, history)
        result["history_output"] = str(history_output_path.resolve())
        result["completed_matches"] = len(history["matches"])
        result["history_skipped"] = len(history["skipped"])
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect FotMob World Cup xG/xGA as a zero-weight shadow feature.")
    parser.add_argument("--provider-map", default=str(DEFAULT_PROVIDER_MAP))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--history-out", help="Also collect completed match-level xG for chronological backtests")
    parser.add_argument("--league-id", type=int, default=DEFAULT_LEAGUE_ID)
    parser.add_argument("--season-id", type=int, default=DEFAULT_SEASON_ID)
    parser.add_argument("--cache-hours", type=float, default=6.0)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(__import__("sys").stdout, "reconfigure"):
        __import__("sys").stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    result = collect(
        provider_map_path=Path(args.provider_map),
        output_path=Path(args.out),
        history_output_path=Path(args.history_out) if args.history_out else None,
        league_id=args.league_id,
        season_id=args.season_id,
        cache_hours=args.cache_hours,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
