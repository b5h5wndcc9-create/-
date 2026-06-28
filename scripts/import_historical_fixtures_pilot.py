#!/usr/bin/env python3
"""Pilot importer for historical national-team fixtures.

Research-only: no predictor imports, no snapshot writes, no parameter updates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from audit_historical_replay_dataset import audit_dataset
from historical_replay_contracts import normalize_replay_record, sha256_json
from historical_source_capabilities import check_source
from replay_elo_v1 import attach_replay_elo


API_FOOTBALL_BASE_URL = "https://v3.football.api-sports.io"
ALLOWED_COMPETITION_KEYWORDS = (
    "world cup",
    "euro",
    "nations league",
    "copa america",
    "asian cup",
    "africa cup",
    "gold cup",
    "concacaf",
    "conmebol",
    "uefa",
    "afc",
    "caf",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import a small historical fixture pilot dataset.")
    parser.add_argument("--source", required=True, choices=["api_football", "football_data", "football_data_local", "github_international_results"])
    parser.add_argument("--source-file", type=Path, help="Local JSON or CSV source for football_data_local.")
    parser.add_argument("--record-namespace", help="Record namespace. Defaults to source.")
    parser.add_argument("--competition-code", default="EC", help="Football-Data.org competition code, e.g. EC or WC.")
    parser.add_argument("--from", dest="date_from", required=True)
    parser.add_argument("--to", dest="date_to", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("data/historical_replay/normalized"))
    parser.add_argument("--raw-output", type=Path, default=Path("data/historical_replay/raw"))
    parser.add_argument("--manifest-output", type=Path, default=Path("data/historical_replay/manifests"))
    parser.add_argument("--reports-output", type=Path, default=Path("data/historical_replay/reports"))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args(argv)


def import_pilot(args: argparse.Namespace) -> dict[str, Any]:
    args.output.mkdir(parents=True, exist_ok=True)
    args.raw_output.mkdir(parents=True, exist_ok=True)
    args.manifest_output.mkdir(parents=True, exist_ok=True)
    args.reports_output.mkdir(parents=True, exist_ok=True)

    capability = check_source_capability(args)
    raw_payload: Any = {"unavailable": capability}
    raw_path = args.raw_output / f"historical_fixtures_pilot_raw.{safe_now()}.json"
    fixtures: list[dict[str, Any]] = []
    if capability["available"]:
        try:
            raw_payload = fetch_source_payload(args)
        except Exception as exc:
            capability = {
                **capability,
                "available": False,
                "reason": f"{type(exc).__name__}: {exc}",
                "permission_status": "request_failed",
            }
            raw_payload = {"unavailable": capability}
        raw_path.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2 if args.pretty else None), encoding="utf-8")
        fixtures = select_fixtures(raw_payload, args)[: args.limit] if capability["available"] else []
    else:
        raw_path.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2 if args.pretty else None), encoding="utf-8")

    with_elo, elo_audit = attach_replay_elo(fixtures)
    written = []
    for fixture in with_elo:
        normalized = normalize_replay_record(to_replay_record(fixture))
        target = args.output / f"{normalized['record_fingerprint_sha256']}.json"
        if target.exists():
            raise SystemExit(f"Refusing to overwrite existing replay record: {target}")
        target.write_text(json.dumps(normalized, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True), encoding="utf-8")
        written.append(
            {
                "record_id": normalized["record_id"],
                "fixture_id": normalized["fixture_id"],
                "tier": normalized["tier"],
                "inclusion_status": normalized["inclusion_status"],
                "validation_scope": normalized["validation_scope"],
                "path": str(target.resolve()),
                "sha256": sha256_file(target),
            }
        )

    run_id = f"pilot_{safe_now()}"
    audit = audit_dataset(
        argparse.Namespace(
            normalized_dir=args.output,
            quarantined_dir=Path("data/historical_replay/quarantined"),
            reports_output=args.reports_output,
            manifest_output=args.manifest_output,
            run_id=run_id,
            overwrite=False,
            pretty=args.pretty,
        )
    )
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": args.source,
        "source_capability": capability,
        "date_from": args.date_from,
        "date_to": args.date_to,
        "limit": args.limit,
        "raw_payload_path": str(raw_path.resolve()),
        "raw_payload_sha256": sha256_file(raw_path),
        "imported_fixture_count": len(written),
        "tier_a_count": sum(1 for row in written if row["tier"] == "tier_a"),
        "quarantined_count": sum(1 for row in written if row["tier"] == "quarantined"),
        "records": written,
        "elo_audit": elo_audit,
        "audit_run_id": run_id,
        "audit_outputs": {
            "split_manifest_path": audit["split_manifest_path"],
            "walk_forward_path": audit["walk_forward_path"],
            "audit_report_path": audit["audit_report_path"],
        },
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
    }
    manifest["manifest_payload_sha256"] = sha256_json(manifest)
    manifest_path = args.manifest_output / f"historical_fixtures_pilot_import_v1.{run_id}.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite existing import manifest: {manifest_path}")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path.resolve())
    manifest["manifest_file_sha256"] = sha256_file(manifest_path)
    return manifest


def check_source_capability(args: argparse.Namespace) -> dict[str, Any]:
    if args.source == "github_international_results":
        if not args.source_file:
            return {
                "source": "github_international_results",
                "available": False,
                "reason": "missing_source_file",
                "supports_historical_query": True,
                "permission_status": "local_blob_file_required",
            }
        return {
            "source": "github_international_results",
            "available": args.source_file.exists(),
            "reason": None if args.source_file.exists() else "source_file_not_found",
            "supports_historical_query": True,
            "permission_status": "local_blob_file" if args.source_file.exists() else "local_blob_file_missing",
        }
    checked = check_source(args.source, source_file=args.source_file)
    if checked["available"] or checked["reason"] in {"unsupported_source"}:
        return checked
    if args.source == "api_football":
        key = os.environ.get("API_FOOTBALL_KEY")
        return {
            "source": "api_football",
            "available": bool(key),
            "reason": None if key else "missing_api_football_key",
            "supports_historical_query": True,
            "permission_status": "key_present" if key else "missing_key",
        }
    if args.source == "football_data":
        key = os.environ.get("FOOTBALL_DATA_API_KEY")
        return {
            "source": "football_data",
            "available": bool(key),
            "reason": None if key else "missing_football_data_api_key",
            "supports_historical_query": True,
            "permission_status": "key_present" if key else "missing_key",
        }
    if args.source == "github_international_results" and args.source_file and args.source_file.exists():
        return {
            "source": "github_international_results",
            "available": True,
            "reason": None,
            "supports_historical_query": True,
            "permission_status": "local_blob_file",
        }
    if not args.source_file:
        return {
            "source": "football_data_local",
            "available": False,
            "reason": "missing_source_file",
            "supports_historical_query": True,
            "permission_status": "local_file_required",
        }
    return {
        "source": "football_data_local",
        "available": args.source_file.exists(),
        "reason": None if args.source_file.exists() else "source_file_not_found",
        "supports_historical_query": True,
        "permission_status": "local_file",
    }


def fetch_source_payload(args: argparse.Namespace) -> Any:
    if args.source == "api_football":
        return fetch_api_football_payload(args)
    if args.source == "football_data":
        return fetch_football_data_payload(args)
    text = args.source_file.read_text(encoding="utf-8-sig")
    if args.source_file.suffix.lower() == ".csv":
        return {"source_file": str(args.source_file.resolve()), "rows": list(csv.DictReader(text.splitlines()))}
    return {"source_file": str(args.source_file.resolve()), "payload": json.loads(text)}


def fetch_football_data_payload(args: argparse.Namespace) -> dict[str, Any]:
    query = urlencode({"dateFrom": args.date_from, "dateTo": args.date_to})
    url = f"https://api.football-data.org/v4/competitions/{args.competition_code}/matches?{query}"
    request = Request(url, headers={"X-Auth-Token": os.environ["FOOTBALL_DATA_API_KEY"], "User-Agent": "historical-replay-pilot/0.1"})
    with urlopen(request, timeout=30) as response:
        return {"endpoint": url, "payload": json.loads(response.read().decode("utf-8"))}


def fetch_api_football_payload(args: argparse.Namespace) -> dict[str, Any]:
    years = sorted({args.date_from[:4], args.date_to[:4]})
    league_payloads = [_api_get("/leagues", {"season": year, "type": "cup"}) for year in years]
    leagues = []
    for payload in league_payloads:
        for row in payload.get("response", []):
            league_name = str(row.get("league", {}).get("name") or "")
            if _allowed_competition(league_name):
                leagues.append({"id": row.get("league", {}).get("id"), "name": league_name, "season": int(payload.get("parameters", {}).get("season"))})
    fixtures = []
    for league in leagues[:20]:
        if not league["id"] or not league["season"]:
            continue
        payload = _api_get("/fixtures", {"league": league["id"], "season": league["season"], "status": "FT"})
        fixtures.extend(payload.get("response", []))
    return {
        "endpoint": "api_football:/leagues + /fixtures",
        "league_query_count": len(league_payloads),
        "fixture_query_count": min(len(leagues), 20),
        "matched_leagues": leagues[:20],
        "payload": {"response": fixtures},
    }


def _api_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    url = f"{API_FOOTBALL_BASE_URL}{path}?{urlencode(params)}"
    request = Request(url, headers={"x-apisports-key": os.environ["API_FOOTBALL_KEY"], "User-Agent": "historical-replay-pilot/0.1"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def select_fixtures(raw_payload: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = _raw_rows(raw_payload)
    selected = []
    for row in rows:
        fixture = parse_fixture(row, args.source)
        if fixture and args.date_from <= fixture["kickoff_at"][:10] <= args.date_to:
            if args.record_namespace:
                fixture["source_namespace"] = args.record_namespace
            selected.append(fixture)
    return [row for row in sorted(selected, key=lambda item: (item["kickoff_at"], item["source_fixture_id"])) if not _is_2026_world_cup(row)]


def parse_fixture(row: dict[str, Any], source: str) -> dict[str, Any] | None:
    if source == "api_football":
        fixture = row.get("fixture", {})
        league = row.get("league", {})
        teams = row.get("teams", {})
        goals = row.get("goals", {})
        status = fixture.get("status", {})
        competition = str(league.get("name") or "")
        if status.get("short") not in {"FT", "AET", "PEN"} or not _allowed_competition(competition):
            return None
        if goals.get("home") is None or goals.get("away") is None:
            return None
        return {
            "source_namespace": "api_football",
            "source_fixture_id": str(fixture.get("id")),
            "fixture_id": str(fixture.get("id")),
            "kickoff_at": fixture.get("date"),
            "home_team": teams.get("home", {}).get("name"),
            "away_team": teams.get("away", {}).get("name"),
            "home_goals": int(goals["home"]),
            "away_goals": int(goals["away"]),
            "competition": competition,
            "competition_type": _competition_type(competition),
            "status": status.get("short"),
            "neutral": False,
        }
    if source == "football_data":
        score = row.get("score", {}).get("fullTime", {})
        competition = str(row.get("competition", {}).get("name") or "European Championship")
        if row.get("status") != "FINISHED" or score.get("home") is None or score.get("away") is None:
            return None
        return {
            "source_namespace": "football_data",
            "source_fixture_id": str(row.get("id")),
            "fixture_id": str(row.get("id")),
            "kickoff_at": row.get("utcDate"),
            "home_team": row.get("homeTeam", {}).get("name"),
            "away_team": row.get("awayTeam", {}).get("name"),
            "home_goals": int(score["home"]),
            "away_goals": int(score["away"]),
            "competition": competition,
            "competition_type": _competition_type(competition),
            "status": row.get("status"),
            "neutral": False,
        }
    competition = str(row.get("tournament") or row.get("competition") or "")
    if not _allowed_competition(competition):
        return None
    home_goals = row.get("home_score") or row.get("home_goals")
    away_goals = row.get("away_score") or row.get("away_goals")
    if home_goals in (None, "") or away_goals in (None, ""):
        return None
    try:
        home_goal_int = int(home_goals)
        away_goal_int = int(away_goals)
    except (TypeError, ValueError):
        return None
    date = str(row.get("date") or row.get("kickoff_at"))
    kickoff_at = date if "T" in date else f"{date}T12:00:00+00:00"
    return {
        "source_namespace": "github_international_results" if source == "github_international_results" else "football_data_local",
        "source_fixture_id": str(row.get("fixture_id") or f"{date}:{row.get('home_team')}:{row.get('away_team')}"),
        "fixture_id": str(row.get("fixture_id") or f"{date}:{row.get('home_team')}:{row.get('away_team')}"),
        "kickoff_at": kickoff_at,
        "home_team": row.get("home_team"),
        "away_team": row.get("away_team"),
        "home_goals": home_goal_int,
        "away_goals": away_goal_int,
        "competition": competition,
        "competition_type": _competition_type(competition),
        "status": row.get("status") or "FT",
        "neutral": str(row.get("neutral", "")).lower() in {"true", "1", "yes"},
    }


def to_replay_record(fixture: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_namespace": fixture["source_namespace"],
        "source_fixture_id": fixture["source_fixture_id"],
        "fixture_id": fixture["fixture_id"],
        "kickoff_at": fixture["kickoff_at"],
        "home_team": fixture["home_team"],
        "away_team": fixture["away_team"],
        "competition": fixture["competition"],
        "competition_type": fixture["competition_type"],
        "neutral": fixture["neutral"],
        "feature_profile": "replay_elo_only",
        "eligible_model_families": ["elo_baseline_research"],
        "feature_completeness": {
            "elo": "available",
            "odds": "missing",
            "recent_xg": "missing",
            "lineup_projection": "missing",
            "injuries": "missing",
        },
        "pre_match_features": fixture["pre_match_features"],
        "postmatch_labels": {"home_goals": fixture["home_goals"], "away_goals": fixture["away_goals"]},
    }


def _raw_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict) and isinstance(payload.get("payload"), dict):
        if isinstance(payload["payload"].get("matches"), list):
            return payload["payload"]["matches"]
        response = payload["payload"].get("response", [])
        return response if isinstance(response, list) else []
    if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        return payload["rows"]
    if isinstance(payload, dict) and isinstance(payload.get("payload"), list):
        return payload["payload"]
    return payload if isinstance(payload, list) else []


def _allowed_competition(name: str) -> bool:
    lowered = name.casefold()
    return bool(name) and "friendly" not in lowered and any(key in lowered for key in ALLOWED_COMPETITION_KEYWORDS)


def _competition_type(name: str) -> str:
    lowered = name.casefold()
    if "world cup" in lowered:
        return "world_cup_qualifier" if "qualification" in lowered or "qualifier" in lowered else "world_cup"
    if "nations league" in lowered:
        return "nations_league"
    if "euro" in lowered:
        return "euro"
    if "copa america" in lowered:
        return "copa_america"
    if "asian cup" in lowered:
        return "asian_cup"
    return "national_team_competition"


def _is_2026_world_cup(fixture: dict[str, Any]) -> bool:
    return "world cup" in fixture["competition"].casefold() and fixture["kickoff_at"].startswith("2026-")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    args = parse_args(argv)
    result = import_pilot(args)
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True))
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
