#!/usr/bin/env python3
"""Predict today's national-team fixtures and optionally build XHS card packs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import worldcup_predictor as predictor
import xhs_player_data
import fotmob_worldcup_xg
import prediction_snapshots
from xhs_publish_safety import publish_level, sanitize_publication_text


SCRIPT_DIR = Path(__file__).resolve().parent
ONE_CLICK = SCRIPT_DIR / "one_click_predict.py"
XHS_CARDS = SCRIPT_DIR / "generate_xhs_match_cards.py"
XHS_CONTEXT = SCRIPT_DIR / "fetch_xhs_worldcup_context.py"
DEFAULT_XHS_CONTEXT_FILE = SCRIPT_DIR / "today_context.latest.json"
DEFAULT_XHS_RANK_FILE = SCRIPT_DIR / "xhs_shooters.latest.json"
DEFAULT_XHS_PLAYER_PROFILES_FILE = SCRIPT_DIR / "xhs_worldcup_players.latest.json"
DEFAULT_FOTMOB_XG_FILE = SCRIPT_DIR / "fotmob_worldcup_xg.latest.json"
DEFAULT_FOTMOB_XG_HISTORY_FILE = SCRIPT_DIR / "fotmob_worldcup_match_xg.latest.json"
DEFAULT_RECENT_XG_FILE = SCRIPT_DIR / "recent_xg.latest.json"
DEFAULT_SNAPSHOT_DIR = SCRIPT_DIR / "prediction_snapshots"
DEFAULT_XHS_SCHEDULE_URL = (
    "https://xhslink.com/m/9IveVPoQQHt?xhsshare=CopyLink"
    "&appuid=644cdb1a000000001400ebbd&apptime=1781701243"
    "&share_id=cd6112abc33d41ea86f994da128a6a64"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch-predict fixtures for a target date.")
    parser.add_argument("--date", default=date.today().isoformat(), help="Target date in YYYY-MM-DD. Default: today.")
    parser.add_argument("--source", choices=("auto", "xhs", "api-football", "football-data", "world-elo"), default="auto")
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--api-football-key", default=predictor.read_env_var("API_FOOTBALL_KEY"))
    parser.add_argument("--football-data-key", default=predictor.read_env_var("FOOTBALL_DATA_API_KEY"))
    parser.add_argument("--the-odds-api-key", default=predictor.read_env_var("THE_ODDS_API_KEY"))
    parser.add_argument("--no-fotmob", action="store_true", help="Disable free FotMob fallback for lineups/injuries")
    parser.add_argument(
        "--recent-xg-file",
        default=str(DEFAULT_RECENT_XG_FILE),
        help="Rolling xG JSON passed through to one_click_predict.py. Defaults to the canonical refreshed snapshot.",
    )
    parser.add_argument("--fotmob-xg-file", default=str(DEFAULT_FOTMOB_XG_FILE))
    parser.add_argument("--fotmob-xg-history-file", default=str(DEFAULT_FOTMOB_XG_HISTORY_FILE))
    parser.add_argument("--fotmob-xg-cache-hours", type=float, default=6.0)
    parser.add_argument("--no-fotmob-xg", action="store_true", help="Disable FotMob World Cup xG/xGA shadow refresh")
    parser.add_argument("--no-fotmob-xg-history", action="store_true", help="Skip completed match xG history refresh")
    parser.add_argument("--worldcup-team-data-file", help="Optional Scrapling World Cup standings cache passed through to one_click_predict.py")
    parser.add_argument("--worldcup-team-data-cache-hours", type=float, default=0.25)
    parser.add_argument("--no-worldcup-team-data", action="store_true", help="Disable automatic Scrapling World Cup standings drilldown")
    parser.add_argument("--manual-context-file", help="Optional JSON context file. Supports top-level home/away or matches blocks.")
    parser.add_argument("--xhs-schedule-url", default=DEFAULT_XHS_SCHEDULE_URL, help="Xiaohongshu World Cup schedule URL used to refresh context before predictions.")
    parser.add_argument("--xhs-context-file", default=str(DEFAULT_XHS_CONTEXT_FILE), help="Output path for auto-generated XHS context.")
    parser.add_argument("--xhs-rank-file", default=str(DEFAULT_XHS_RANK_FILE), help="Optional local XHS shooters/assists ranking JSON used while refreshing context.")
    parser.add_argument("--xhs-player-profiles-file", default=str(DEFAULT_XHS_PLAYER_PROFILES_FILE))
    parser.add_argument("--xhs-player-cache-hours", type=float, default=24.0)
    parser.add_argument("--refresh-xhs-player-data", action="store_true", help="Refresh and attach XHS player rankings during this prediction run. Default is post-match only.")
    parser.add_argument("--no-xhs-player-data", action="store_true", help="Disable XHS player ranking context entirely")
    parser.add_argument("--no-xhs-context", action="store_true", help="Skip automatic XHS schedule/standings context refresh.")
    venue_group = parser.add_mutually_exclusive_group()
    venue_group.add_argument("--venue-mode", choices=("auto", "neutral", "home"), dest="venue_mode")
    venue_group.add_argument("--neutral", action="store_const", const="neutral", dest="venue_mode")
    venue_group.add_argument("--home-advantage", action="store_const", const="home", dest="venue_mode")
    parser.set_defaults(venue_mode="auto")
    parser.add_argument("--news-engine", choices=("legacy", "async", "async-llm"), default="async")
    parser.add_argument("--news-impact", choices=("review-only", "conservative"), default="review-only")
    parser.add_argument("--max-articles", type=int, default=8)
    parser.add_argument("--params-file")
    parser.add_argument("--allow-default-elo", action="store_true")
    parser.add_argument("--skip-team-profiles", action="store_true", default=True)
    parser.add_argument("--include-team-profiles", action="store_false", dest="skip_team_profiles")
    parser.add_argument("--live-cache-hours", type=float, default=0.25)
    parser.add_argument("--market-weight", type=float, default=0.20)
    parser.add_argument("--out-dir", default=str(SCRIPT_DIR / "daily_predictions"))
    parser.add_argument("--predictions-dir", default=str(SCRIPT_DIR / "predictions"))
    parser.add_argument("--generate-xhs", action="store_true", help="Generate Xiaohongshu PNG cards for successful runs.")
    parser.add_argument("--xhs-out-dir", default=str(SCRIPT_DIR / "xhs_match_posts"))
    parser.add_argument("--limit", type=int, help="Limit number of fixtures, useful for smoke tests.")
    parser.add_argument("--fixture-id", type=int, help="Run only one API-Football fixture id.")
    parser.add_argument(
        "--snapshot-stage",
        choices=("auto", "off", "t_minus_1", "t_minus_75", "t_minus_15"),
        default="auto",
    )
    parser.add_argument("--snapshot-trigger", default="scheduled_window", help="Audit label describing why this snapshot run was triggered.")
    parser.add_argument("--snapshot-dir", default=str(DEFAULT_SNAPSHOT_DIR))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def metadata_aliases() -> dict[str, str]:
    aliases = {}
    for row in predictor.load_team_metadata().get("teams", []):
        code = row.get("code")
        if not code:
            continue
        values = [row.get("english_name"), row.get("news_search_name"), *(row.get("aliases") or [])]
        for value in values:
            if value:
                aliases[str(value).strip().lower()] = code
    return aliases


def metadata_by_name() -> dict[str, dict]:
    rows = predictor.load_team_metadata().get("teams", [])
    out = {}
    for row in rows:
        values = [row.get("english_name"), row.get("news_search_name"), row.get("chinese_name"), *(row.get("aliases") or [])]
        for value in values:
            if value:
                out[str(value).strip().lower()] = row
    return out


def display_team_name(name: str, metadata: dict[str, dict]) -> str:
    row = metadata.get(str(name).strip().lower())
    return row.get("chinese_name") if row and row.get("chinese_name") else name


def resolve_fixture_team_name(name: str, aliases: dict[str, str], elo_aliases: dict[str, str], teams: dict[str, list[str]]) -> str | None:
    key = name.strip().lower()
    code = aliases.get(key) or elo_aliases.get(key)
    if not code:
        return None
    return teams.get(code, [name])[0]


def api_football_fixtures(args: argparse.Namespace) -> list[dict]:
    if not args.api_football_key:
        return []
    payload = predictor.api_football_get(
        "fixtures",
        args.api_football_key,
        {"date": args.date, "timezone": args.timezone},
        args.live_cache_hours,
    )
    elo_data = predictor.load_elo_data(cache_hours=1)
    aliases = metadata_aliases()
    rows = []
    for item in payload.get("response") or []:
        home_raw = str(item.get("teams", {}).get("home", {}).get("name", "")).strip()
        away_raw = str(item.get("teams", {}).get("away", {}).get("name", "")).strip()
        home = resolve_fixture_team_name(home_raw, aliases, elo_data["aliases"], elo_data["teams"])
        away = resolve_fixture_team_name(away_raw, aliases, elo_data["aliases"], elo_data["teams"])
        if not home or not away:
            continue
        fixture = item.get("fixture") or {}
        league = item.get("league") or {}
        rows.append(
            {
                "home": home,
                "away": away,
                "date": args.date,
                "source": "api-football",
                "api_football_fixture": fixture.get("id"),
                "status": fixture.get("status"),
                "kickoff_utc": fixture.get("date"),
                "venue": fixture.get("venue"),
                "league": league,
                "raw_home": home_raw,
                "raw_away": away_raw,
            }
        )
    return rows


def football_data_fixtures(args: argparse.Namespace) -> list[dict]:
    if not args.football_data_key:
        return []
    payload = predictor.football_data_get(
        "competitions/WC/matches",
        args.football_data_key,
        {"dateFrom": args.date, "dateTo": args.date},
        args.live_cache_hours,
    )
    elo_data = predictor.load_elo_data(cache_hours=1)
    aliases = metadata_aliases()
    rows = []
    for item in payload.get("matches") or []:
        home_data = item.get("homeTeam") or {}
        away_data = item.get("awayTeam") or {}
        home_raw = str(home_data.get("name") or home_data.get("shortName") or "").strip()
        away_raw = str(away_data.get("name") or away_data.get("shortName") or "").strip()
        home = resolve_fixture_team_name(home_raw, aliases, elo_data["aliases"], elo_data["teams"])
        away = resolve_fixture_team_name(away_raw, aliases, elo_data["aliases"], elo_data["teams"])
        if not home or not away:
            continue
        rows.append(
            {
                "home": home,
                "away": away,
                "date": args.date,
                "source": "football-data",
                "football_data_match_id": item.get("id"),
                "api_football_fixture": None,
                "status": item.get("status"),
                "kickoff_utc": item.get("utcDate"),
                "venue": item.get("venue"),
                "competition": item.get("competition"),
                "raw_home": home_raw,
                "raw_away": away_raw,
            }
        )
    return rows


def world_elo_fixtures(day: str) -> list[dict]:
    data = predictor.load_elo_data(cache_hours=1)
    return [
        {
            "home": fixture["home"],
            "away": fixture["away"],
            "date": day,
            "source": "world-elo",
            "api_football_fixture": None,
            "tournament": fixture.get("tournament"),
            "venue": fixture.get("venue"),
        }
        for fixture in data["fixtures"]
        if fixture.get("date") == day
    ]


def xhs_fixtures(day: str, context_file: str | None) -> list[dict]:
    if not context_file:
        return []
    path = Path(context_file)
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"XHS fixture file could not be loaded: {path}: {exc}", file=sys.stderr)
        return []
    fixtures = payload.get("fixtures") if isinstance(payload, dict) else None
    if not isinstance(fixtures, list):
        return []
    return [
        dict(fixture)
        for fixture in fixtures
        if isinstance(fixture, dict)
        and fixture.get("date") == day
        and fixture.get("home")
        and fixture.get("away")
    ]


def load_fixtures(args: argparse.Namespace, xhs_context_result: dict | None = None) -> tuple[str, list[dict]]:
    xhs_refresh_loaded = bool(xhs_context_result and xhs_context_result.get("status") == "loaded")
    use_xhs = args.source == "xhs" or (
        args.source == "auto"
        and not args.no_xhs_context
        and not args.manual_context_file
        and xhs_refresh_loaded
    )
    if use_xhs:
        fixtures = xhs_fixtures(args.date, args.xhs_context_file)
        if fixtures or args.source == "xhs":
            return "xhs", fixtures
    if args.source in {"auto", "api-football"} and args.api_football_key:
        fixtures = api_football_fixtures(args)
        if fixtures or args.source == "api-football":
            return "api-football", fixtures
    if args.source in {"auto", "football-data"} and args.football_data_key:
        fixtures = football_data_fixtures(args)
        if fixtures or args.source == "football-data":
            return "football-data", fixtures
    if args.source in {"auto", "api-football", "football-data", "world-elo"}:
        return "world-elo", world_elo_fixtures(args.date)
    return args.source, []


def filter_fixture_id(fixtures: list[dict], fixture_id: int | None) -> list[dict]:
    if fixture_id is None:
        return fixtures
    return [fixture for fixture in fixtures if str(fixture.get("api_football_fixture")) == str(fixture_id)]


SENSITIVE_COMMAND_OPTIONS = {"--api-football-key", "--football-data-key", "--the-odds-api-key"}


def redact_command(command: list[str]) -> list[str]:
    redacted: list[str] = []
    hide_next = False
    for token in command:
        if hide_next:
            redacted.append("***REDACTED***")
            hide_next = False
            continue
        option, separator, _ = token.partition("=")
        if option in SENSITIVE_COMMAND_OPTIONS:
            redacted.append(f"{option}=***REDACTED***" if separator else option)
            hide_next = not separator
        else:
            redacted.append(token)
    return redacted


def recent_xg_coverage(path: str | None, fixtures: list[dict], stale_after_hours: float = 48.0) -> dict:
    teams = []
    for fixture in fixtures:
        for key in ("home", "away"):
            name = str(fixture.get(key) or "").strip()
            if name and name not in teams:
                teams.append(name)

    result = {
        "required": len(teams),
        "matched": 0,
        "missing_teams": teams,
        "status": "missing_file" if not path else "missing",
        "freshness_status": "missing",
        "age_hours": None,
        "stale_after_hours": stale_after_hours,
    }
    if not path:
        return result
    source_path = Path(path)
    if not source_path.exists():
        return result
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        result["status"] = "invalid_file"
        return result

    age_hours = max(0.0, (datetime.now(timezone.utc).timestamp() - source_path.stat().st_mtime) / 3600.0)
    result["age_hours"] = round(age_hours, 2)
    result["freshness_status"] = "stale" if age_hours > stale_after_hours else "fresh"
    matched = []
    missing = []
    for name in teams:
        row = predictor.named_team_context(payload, predictor.TeamInput(name=name, elo=0.0))
        has_values = (
            row.get("recent_xg_for") is not None
            and row.get("recent_xg_against") is not None
            and predictor.safe_optional_int(row.get("recent_xg_matches"))
            and str(row.get("recent_xg_source") or "").strip()
        )
        (matched if has_values else missing).append(name)
    result["matched"] = len(matched)
    result["missing_teams"] = missing
    if result["freshness_status"] == "stale":
        result["status"] = "stale"
    elif not teams:
        result["status"] = "not_applicable"
    elif not missing:
        result["status"] = "complete"
    elif matched:
        result["status"] = "partial"
    else:
        result["status"] = "missing"
    return result


def refresh_default_recent_xg_from_fotmob_history(args: argparse.Namespace) -> dict:
    """Build the canonical recent-xG snapshot from completed pre-date match xG.

    Only the canonical ``recent_xg.latest.json`` is managed automatically. Custom
    files remain caller-owned. The target-date cutoff prevents completed matches
    from the prediction date leaking into reruns made later that day.
    """
    if not args.recent_xg_file:
        return {"status": "not_requested"}

    output_path = Path(args.recent_xg_file).resolve()
    if output_path != DEFAULT_RECENT_XG_FILE.resolve():
        return {"status": "custom_file_unchanged", "output": str(output_path)}

    history_path = Path(args.fotmob_xg_history_file)
    if args.no_fotmob_xg_history or not history_path.exists():
        return {"status": "history_unavailable", "history": str(history_path.resolve())}

    try:
        history = json.loads(history_path.read_text(encoding="utf-8-sig"))
        matches = history.get("matches")
        if not isinstance(matches, list):
            raise ValueError("FotMob match xG history must contain a matches list")

        target_day = date.fromisoformat(args.date)
        cutoff_local = datetime.combine(target_day, datetime.min.time(), tzinfo=ZoneInfo(args.timezone))
        cutoff_utc = cutoff_local.astimezone(timezone.utc)

        by_code: dict[str, list[tuple[datetime, float, float]]] = {}
        for match in matches:
            if not isinstance(match, dict) or match.get("status") != "completed":
                continue
            kickoff_text = str(match.get("kickoff_utc") or "").strip()
            try:
                kickoff = datetime.fromisoformat(kickoff_text.replace("Z", "+00:00"))
                if kickoff.tzinfo is None:
                    kickoff = kickoff.replace(tzinfo=timezone.utc)
                if kickoff.astimezone(timezone.utc) >= cutoff_utc:
                    continue
                home_xg = float(match["home_xg"])
                away_xg = float(match["away_xg"])
            except (KeyError, TypeError, ValueError):
                continue
            home_code = str(match.get("home_code") or "").upper()
            away_code = str(match.get("away_code") or "").upper()
            if home_code:
                by_code.setdefault(home_code, []).append((kickoff, home_xg, away_xg))
            if away_code:
                by_code.setdefault(away_code, []).append((kickoff, away_xg, home_xg))

        teams: dict[str, dict] = {}
        for metadata in predictor.load_team_metadata().get("teams", []):
            code = str(metadata.get("code") or "").upper()
            samples = sorted(by_code.get(code, []), key=lambda item: item[0])[-6:]
            if not samples:
                continue
            english_name = str(metadata.get("english_name") or code)
            aliases = list(
                dict.fromkeys(
                    value
                    for value in [
                        english_name,
                        code,
                        metadata.get("news_search_name"),
                        metadata.get("chinese_name"),
                        *(metadata.get("aliases") or []),
                    ]
                    if value
                )
            )
            teams[english_name] = {
                "english_name": english_name,
                "code": code,
                "aliases": aliases,
                "recent_xg_for": round(sum(item[1] for item in samples) / len(samples), 4),
                "recent_xg_against": round(sum(item[2] for item in samples) / len(samples), 4),
                "recent_xg_matches": len(samples),
                "recent_xg_source": f"fotmob_match_xg:last_{len(samples)}_before_{cutoff_local.isoformat()}",
            }

        if not teams:
            raise ValueError("FotMob match xG history has no completed pre-date samples")

        payload = {
            "schema_version": 1,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "as_of": cutoff_local.isoformat(),
            "source": "FotMob completed match xG history",
            "source_file": str(history_path.resolve()),
            "note": "Rolling per-match World Cup xG averages, capped at the last 6 matches and cut off before the target local date.",
            "teams": teams,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_path.replace(output_path)
        return {"status": "refreshed", "output": str(output_path), "teams": len(teams), "as_of": payload["as_of"]}
    except Exception as exc:
        return {"status": "refresh_failed", "error": str(exc), "history": str(history_path.resolve())}


def prediction_context_source(args: argparse.Namespace) -> str | None:
    if args.manual_context_file:
        return args.manual_context_file
    if args.no_xhs_context:
        return None
    return getattr(args, "xhs_context_file", None)


def run_one_match(args: argparse.Namespace, fixture: dict) -> dict:
    context_source = prediction_context_source(args)
    match_context_file = prepare_match_context_file(context_source, fixture)
    cmd = [
        sys.executable,
        str(ONE_CLICK),
        fixture["home"],
        fixture["away"],
        "--venue-mode",
        args.venue_mode,
        "--news-engine",
        args.news_engine,
        "--news-impact",
        args.news_impact,
        "--max-articles",
        str(args.max_articles),
        "--api-football-date",
        args.date,
        "--api-football-timezone",
        args.timezone,
        "--live-cache-hours",
        str(args.live_cache_hours),
        "--market-weight",
        str(args.market_weight),
        "--out-dir",
        args.predictions_dir,
        "--pretty",
    ]
    if args.skip_team_profiles:
        cmd.append("--skip-team-profiles")
    if args.api_football_key:
        cmd.extend(["--api-football-key", args.api_football_key])
    if args.football_data_key:
        cmd.extend(["--football-data-key", args.football_data_key])
    if args.no_fotmob:
        cmd.append("--no-fotmob")
    if fixture.get("api_football_fixture"):
        cmd.extend(["--api-football-fixture", str(fixture["api_football_fixture"])])
    if fixture.get("football_data_match_id"):
        cmd.extend(["--football-data-match-id", str(fixture["football_data_match_id"])])
    venue_country = fixture.get("venue_country") or fixture.get("venue")
    if isinstance(venue_country, str) and venue_country.strip():
        cmd.extend(["--venue-country", venue_country.strip()])
    if args.the_odds_api_key:
        cmd.extend(["--the-odds-api-key", args.the_odds_api_key])
    if args.recent_xg_file:
        cmd.extend(["--recent-xg-file", args.recent_xg_file])
    if args.fotmob_xg_file:
        cmd.extend(["--fotmob-xg-file", args.fotmob_xg_file])
    if args.worldcup_team_data_file:
        cmd.extend(["--worldcup-team-data-file", args.worldcup_team_data_file])
    cmd.extend(["--worldcup-team-data-cache-hours", str(args.worldcup_team_data_cache_hours)])
    if args.no_worldcup_team_data:
        cmd.append("--no-worldcup-team-data")
    cmd.extend(
        [
            "--xhs-rank-file",
            args.xhs_rank_file,
            "--xhs-player-profiles-file",
            args.xhs_player_profiles_file,
            "--xhs-player-cache-hours",
            str(args.xhs_player_cache_hours),
        ]
    )
    if args.refresh_xhs_player_data:
        cmd.append("--refresh-xhs-player-data")
    if args.no_xhs_player_data:
        cmd.append("--no-xhs-player-data")
    if match_context_file:
        cmd.extend(["--manual-context-file", str(match_context_file)])
    if args.params_file:
        cmd.extend(["--params-file", args.params_file])
    if args.allow_default_elo:
        cmd.append("--allow-default-elo")

    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    audit_command = redact_command(cmd)
    if completed.returncode != 0:
        return {
            "fixture": fixture,
            "command": audit_command,
            "error": completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}",
        }
    try:
        output = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {
            "fixture": fixture,
            "command": audit_command,
            "error": "Could not parse one_click_predict.py JSON",
            "stdout": completed.stdout,
        }
    return {"fixture": fixture, "command": audit_command, "output": output}


def fixture_keys(fixture: dict) -> list[str]:
    home = str(fixture.get("home", "")).strip()
    away = str(fixture.get("away", "")).strip()
    return [
        f"{home} vs {away}",
        f"{home}_vs_{away}",
        f"{home}-{away}",
        f"{home}|{away}",
    ]


def prepare_match_context_file(path: str | None, fixture: dict) -> Path | None:
    if not path:
        return None
    source_path = Path(path)
    if not source_path.exists():
        return None
    payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("--manual-context-file must contain a JSON object")
    matches = payload.get("matches")
    if not isinstance(matches, dict):
        return source_path

    selected = None
    for key in fixture_keys(fixture):
        if key in matches:
            selected = matches[key]
            break
    if selected is None:
        selected = {}
    if not isinstance(selected, dict):
        raise ValueError(f"Context for {fixture.get('home')} vs {fixture.get('away')} must be a JSON object")

    base = {key: value for key, value in payload.items() if key != "matches"}
    merged = deep_merge(base, selected)
    tmp_dir = Path(__file__).resolve().parent / "tmp_match_contexts"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{args_safe_slug(fixture.get('home'))}_vs_{args_safe_slug(fixture.get('away'))}_context.json"
    tmp_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    return tmp_path


def args_safe_slug(value: object) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value or "").strip()).strip("_") or "team"


def deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def trusted_news_attention_text(output: dict) -> str | None:
    counts = ((output.get("trusted_news") or {}).get("counts") or {})
    if int(counts.get("confirmed_high_impact") or 0):
        return "可信来源已确认高影响新闻事件。"
    if int(counts.get("probable_high_impact") or 0):
        return "单一主流来源报告高影响新闻事件，尚待交叉确认。"
    return None


def write_report(path: Path, day: str, source: str, rows: list[dict], xhs_player_status: dict | None = None) -> None:
    metadata = metadata_by_name()
    player_status = xhs_player_status or {"status": "unknown", "applied": False}
    player_status_line = f"{player_status.get('status')} (applied={str(bool(player_status.get('applied'))).lower()}"
    if player_status.get("cache_age_hours") is not None:
        player_status_line += f", cache_age_hours={player_status.get('cache_age_hours')}"
    player_status_line += ")"
    if player_status.get("status") == "degraded_stale_cache":
        player_status_line += " - live refresh failed; stale cache retained for audit only and not used"
    lines = [
        f"# Daily Football Pre-match Data Observation: {day}",
        "",
        f"- fixture_source: {source}",
        f"- generated_at: {date.today().isoformat()}",
        f"- xhs_player_data: {player_status_line}",
        "",
        "| Match | 模型估计 | 高概率比分 | 其他比分区间 | 信息提示 | xG | Data quality | Publish level | Files |",
        "|---|---:|---:|---|---|---:|---|---|---|",
    ]
    for row in rows:
        fixture = row["fixture"]
        home_display = display_team_name(fixture["home"], metadata)
        away_display = display_team_name(fixture["away"], metadata)
        match = f"{home_display} vs {away_display}"
        if row.get("error"):
            safe_error = str(row["error"]).replace("|", "/").replace("\n", " ")
            lines.append(f"| {match} | ERROR | - | - | {safe_error} | - | - | blocked | - |")
            continue
        output = row.get("output", {})
        recommendation = output.get("score_recommendation") or {}
        primary = recommendation.get("primary_score") or ((output.get("top_scores") or [{}])[0])
        primary_score = f"{primary.get('score', '-')} {primary.get('probability', '')}".strip()
        alternatives = recommendation.get("alternative_scores") or (output.get("top_scores") or [])[1:4]
        alternative_scores = " / ".join(
            f"{item.get('score')} {item.get('probability')}" for item in alternatives
        ) or "-"
        attention_items = list(recommendation.get("special_attention") or ["无额外标注"])
        trusted_attention = trusted_news_attention_text(output)
        if trusted_attention:
            attention_items.append(trusted_attention)
        attention = sanitize_publication_text(" ".join(attention_items))
        attention = attention.replace("|", "/").replace("\n", " ")
        xg = output.get("expected_goals", {})
        quality = output.get("data_quality") or {}
        publish_status = publish_level(quality.get("confidence_grade"))
        files = f"[summary]({output.get('summary')}) / [xhs]({output.get('xhs_note')})"
        lines.append(
            f"| {match} | {output.get('lean')} {output.get('lean_probability')} | "
            f"{primary_score} | {alternative_scores} | {attention} | "
            f"{xg.get('home')} - {xg.get('away')} | {quality.get('confidence_grade')} | "
            f"{publish_status} | {files} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_xhs_cards(args: argparse.Namespace, run_dirs: list[str]) -> dict | None:
    if not args.generate_xhs or not run_dirs:
        return None
    out_dir = Path(args.xhs_out_dir) / args.date.replace("-", "")
    cmd = [sys.executable, str(XHS_CARDS), "--out-dir", str(out_dir), "--run-dirs", *run_dirs]
    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        return {"error": completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}", "command": cmd}
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"raw_stdout": completed.stdout, "command": cmd}


def refresh_xhs_context(args: argparse.Namespace, xhs_player_result: dict | None = None) -> dict | None:
    if args.no_xhs_context or args.manual_context_file:
        return None
    out_path = Path(args.xhs_context_file)
    cmd = [
        sys.executable,
        str(XHS_CONTEXT),
        "--url",
        args.xhs_schedule_url,
        "--out",
        str(out_path),
        "--pretty",
    ]
    if xhs_player_result and xhs_player_result.get("applied"):
        cmd.extend(["--rank-file", args.xhs_rank_file])
    else:
        cmd.append("--no-rank-data")
    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        print(completed.stderr.strip() or completed.stdout.strip() or "XHS context refresh failed", file=sys.stderr)
        return {"status": "failed", "command": cmd, "error": completed.stderr.strip() or completed.stdout.strip()}
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        payload = {"raw_stdout": completed.stdout}
    payload["status"] = "loaded"
    payload["context_file"] = str(out_path.resolve())
    return payload


def refresh_xhs_player_data(args: argparse.Namespace) -> dict:
    if args.no_xhs_player_data:
        return {"status": "disabled", "applied": False}
    if not args.refresh_xhs_player_data:
        return xhs_player_data.cached_player_data_status(
            Path(args.xhs_rank_file),
            Path(args.xhs_player_profiles_file),
            max_age_hours=args.xhs_player_cache_hours,
            prediction_date=args.date,
        )
    return xhs_player_data.refresh_player_data(
        Path(args.xhs_rank_file),
        Path(args.xhs_player_profiles_file),
        cache_hours=args.xhs_player_cache_hours,
    )


def refresh_fotmob_xg_shadow(args: argparse.Namespace) -> dict:
    if args.no_fotmob_xg:
        return {"status": "disabled", "applied_to_model": False, "model_weight": 0.0}
    output_path = Path(args.fotmob_xg_file)
    history_path = None if args.no_fotmob_xg_history else Path(args.fotmob_xg_history_file)
    try:
        return fotmob_worldcup_xg.collect(
            output_path=output_path,
            history_output_path=history_path,
            cache_hours=args.fotmob_xg_cache_hours,
        )
    except Exception as exc:
        return {
            "status": "refresh_failed_with_cache" if output_path.exists() else "refresh_failed",
            "error": str(exc),
            "output": str(output_path.resolve()),
            "cache_available": output_path.exists(),
            "applied_to_model": False,
            "model_weight": 0.0,
        }


def save_prediction_snapshots(args: argparse.Namespace, rows: list[dict], source_status: dict) -> list[dict]:
    results = []
    for row in rows:
        fixture = row.get("fixture") or {}
        if row.get("error"):
            results.append({"status": "prediction_error", "fixture": fixture})
            continue
        stage_info = prediction_snapshots.classify_snapshot_stage(
            fixture,
            args.date,
            args.timezone,
            override=args.snapshot_stage,
        )
        result = prediction_snapshots.write_snapshot(
            Path(args.snapshot_dir),
            target_date=args.date,
            fixture=fixture,
            row=row,
            stage_info=stage_info,
            source_status=source_status,
        )
        result["fixture"] = {"home": fixture.get("home"), "away": fixture.get("away")}
        results.append(result)
    return results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fotmob_xg_result = refresh_fotmob_xg_shadow(args)
    xhs_player_result = refresh_xhs_player_data(args)
    xhs_context_result = refresh_xhs_context(args, xhs_player_result)

    source, fixtures = load_fixtures(args, xhs_context_result)
    fixtures = filter_fixture_id(fixtures, args.fixture_id)
    if args.limit:
        fixtures = fixtures[: args.limit]

    recent_xg_refresh = refresh_default_recent_xg_from_fotmob_history(args)
    if recent_xg_refresh.get("status") == "refresh_failed":
        print(f"recent xG refresh failed: {recent_xg_refresh.get('error')}", file=sys.stderr)
    if args.recent_xg_file and not Path(args.recent_xg_file).exists():
        print(f"recent xG file not found after refresh: {args.recent_xg_file}", file=sys.stderr)
    xg_coverage = recent_xg_coverage(args.recent_xg_file, fixtures)

    rows = [run_one_match(args, fixture) for fixture in fixtures]
    snapshot_results = save_prediction_snapshots(
        args,
        rows,
        {
            "fotmob_xg": fotmob_xg_result,
            "recent_xg": xg_coverage,
            "xhs_player_data": xhs_player_result,
            "xhs_context": xhs_context_result,
            "snapshot_trigger": args.snapshot_trigger,
        },
    )
    run_dirs = [
        row.get("output", {}).get("run_dir")
        for row in rows
        if row.get("output", {}).get("run_dir")
    ]
    xhs_result = generate_xhs_cards(args, run_dirs)

    json_path = out_dir / f"{args.date}_predictions.json"
    md_path = out_dir / f"{args.date}_predictions.md"
    payload = {
        "date": args.date,
        "fixture_source": source,
        "api_football_key_status": "configured" if args.api_football_key else "missing_key",
        "football_data_key_status": "configured" if args.football_data_key else "missing_key",
        "the_odds_api_key_status": "configured" if args.the_odds_api_key else "missing_key",
        "recent_xg_file": str(Path(args.recent_xg_file).resolve()) if args.recent_xg_file else None,
        "recent_xg_coverage": xg_coverage,
        "fotmob_xg_shadow": fotmob_xg_result,
        "xhs_rank_file": str(Path(args.xhs_rank_file).resolve()) if args.xhs_rank_file else None,
        "xhs_player_data": xhs_player_result,
        "xhs_context": xhs_context_result,
        "matches": len(fixtures),
        "rows": rows,
        "snapshots": snapshot_results,
        "snapshot_trigger": args.snapshot_trigger,
        "xhs_cards": xhs_result,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(md_path, args.date, source, rows, xhs_player_result)

    print(
        json.dumps(
            {
                "date": args.date,
                "fixture_source": source,
                "matches": len(fixtures),
                "api_football_key_status": payload["api_football_key_status"],
                "football_data_key_status": payload["football_data_key_status"],
                "the_odds_api_key_status": payload["the_odds_api_key_status"],
                "recent_xg_coverage": xg_coverage,
                "report": str(md_path.resolve()),
                "json": str(json_path.resolve()),
                "xhs_context": xhs_context_result,
                "xhs_player_data": xhs_player_result,
                "xhs_cards": xhs_result,
            },
            ensure_ascii=False,
            indent=2 if args.pretty else None,
        )
    )


if __name__ == "__main__":
    main()
