#!/usr/bin/env python3
"""Window-gated API-Football prediction and post-match evaluation service."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import api_football_postmatch
import prediction_snapshots
import worldcup_predictor as predictor


SCRIPT_DIR = Path(__file__).resolve().parent
PREDICT_TODAY = SCRIPT_DIR / "predict_today_matches.py"
DEFAULT_RECENT_XG = SCRIPT_DIR / "api_football_recent_xg.latest.json"
DEFAULT_SNAPSHOT_ROOT = SCRIPT_DIR / "prediction_snapshots"
DEFAULT_WINDOW_OUT = SCRIPT_DIR / "window_predictions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Service T-15 predictions and completed API-Football matches.")
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--api-football-key", default=predictor.read_env_var("API_FOOTBALL_KEY"))
    parser.add_argument("--cache-hours", type=float, default=0.0)
    parser.add_argument("--league-id", type=int, default=1)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--recent-xg-file", default=str(DEFAULT_RECENT_XG))
    parser.add_argument("--snapshot-root", default=str(DEFAULT_SNAPSHOT_ROOT))
    parser.add_argument("--snapshot-stage", choices=("auto", "t_minus_1", "t_minus_75", "t_minus_15"), default="auto")
    parser.add_argument("--window-out", default=str(DEFAULT_WINDOW_OUT))
    parser.add_argument("--ledger", default=str(api_football_postmatch.DEFAULT_LEDGER))
    parser.add_argument("--rolling-window", type=int, default=6)
    parser.add_argument("--monitor-min-sample", type=int, default=30)
    parser.add_argument("--tuning-min-sample", type=int, default=100)
    parser.add_argument("--skip-postmatch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def fixture_view(item: dict, target_date: str) -> dict:
    fixture = item.get("fixture") or {}
    teams = item.get("teams") or {}
    return {
        "home": (teams.get("home") or {}).get("name"),
        "away": (teams.get("away") or {}).get("name"),
        "date": target_date,
        "source": "api-football",
        "api_football_fixture": fixture.get("id"),
        "kickoff_utc": fixture.get("date"),
        "status": fixture.get("status"),
    }


def confirmed_lineups(payload: dict, expected_teams: list[str] | None = None) -> dict:
    teams = []
    for row in payload.get("response") or []:
        starters = len(row.get("startXI") or [])
        teams.append(
            {
                "team": (row.get("team") or {}).get("name"),
                "formation": row.get("formation"),
                "starters": starters,
            }
        )
    checked = teams
    if expected_teams:
        checked = []
        for expected in expected_teams[:2]:
            matched = next((row for row in teams if predictor.names_match(expected, str(row.get("team") or ""))), None)
            checked.append(matched or {"team": expected, "formation": None, "starters": 0})
    complete = [row for row in checked[:2] if row["starters"] >= 11]
    confirmed = len(checked) >= 2 and len(complete) == 2
    status = "confirmed" if confirmed else "partial" if teams else "missing"
    return {
        "confirmed": confirmed,
        "lineup_confirmed": confirmed,
        "status": status,
        "teams": teams,
        "missing_lineup_teams": [row["team"] for row in checked[:2] if row["starters"] < 11],
    }


def t15_snapshot_exists(root: Path, target_date: str, fixture: dict) -> bool:
    return snapshot_exists(root, target_date, fixture, "t_minus_15")


def snapshot_exists(root: Path, target_date: str, fixture: dict, stage: str) -> bool:
    match_slug = f"{prediction_snapshots.safe_slug(fixture.get('home'))}_vs_{prediction_snapshots.safe_slug(fixture.get('away'))}"
    directory = root / target_date / match_slug / stage
    return directory.exists() and any(directory.glob("*.json"))


def prediction_command(
    *,
    target_date: str,
    timezone_name: str,
    fixture_id: int,
    recent_xg_file: Path,
    snapshot_root: Path,
    window_out: Path,
    snapshot_stage: str = "t_minus_15",
    snapshot_trigger: str = "confirmed_lineups",
) -> list[str]:
    command = [
        sys.executable,
        str(PREDICT_TODAY),
        "--date",
        target_date,
        "--source",
        "api-football",
        "--timezone",
        timezone_name,
        "--no-xhs-context",
        "--no-xhs-player-data",
        "--fixture-id",
        str(fixture_id),
        "--live-cache-hours",
        "0",
        "--snapshot-stage",
        snapshot_stage,
        "--snapshot-trigger",
        snapshot_trigger,
        "--snapshot-dir",
        str(snapshot_root),
        "--out-dir",
        str(window_out / target_date / str(fixture_id)),
        "--pretty",
    ]
    if recent_xg_file.exists():
        command.extend(["--recent-xg-file", str(recent_xg_file)])
    return command


def service_t15(args: argparse.Namespace, fixture_payload: dict) -> list[dict]:
    results = []
    snapshot_root = Path(args.snapshot_root)
    recent_xg_file = Path(args.recent_xg_file)
    window_out = Path(args.window_out)
    requested_stage = getattr(args, "snapshot_stage", "auto")
    for item in fixture_payload.get("response") or []:
        if not api_football_postmatch.is_target_competition(item, args.league_id, args.season):
            continue
        fixture = fixture_view(item, args.date)
        stage = prediction_snapshots.classify_snapshot_stage(fixture, args.date, args.timezone, override=requested_stage)
        stage_name = stage.get("stage")
        if requested_stage == "auto" and stage_name != "t_minus_15":
            continue
        if stage_name not in prediction_snapshots.VALID_STAGES:
            results.append({"fixture_id": fixture.get("api_football_fixture"), "status": "skipped_outside_snapshot_window", "stage": stage})
            continue
        fixture_id = int(fixture["api_football_fixture"])
        if snapshot_exists(snapshot_root, args.date, fixture, str(stage_name)):
            results.append({"fixture_id": fixture_id, "status": f"skipped_existing_{stage_name}", "stage": stage})
            continue
        lineup_status = {"status": "not_required_for_stage", "lineup_confirmed": False, "missing_lineup_teams": []}
        fallback_due = False
        if stage_name == "t_minus_15":
            lineups_payload = predictor.api_football_get("fixtures/lineups", args.api_football_key, {"fixture": str(fixture_id)}, 0.0)
            lineup_status = confirmed_lineups(lineups_payload, [str(fixture.get("home") or ""), str(fixture.get("away") or "")])
            minutes_to_kickoff = float(stage.get("minutes_to_kickoff") or 0.0)
            fallback_due = not lineup_status["confirmed"] and 0.0 < minutes_to_kickoff <= 5.0
            if not lineup_status["confirmed"] and not fallback_due:
                results.append({"fixture_id": fixture_id, "status": "waiting_for_confirmed_lineups", "stage": stage, "lineups": lineup_status})
                continue
        snapshot_trigger = "t_minus_5_fallback" if fallback_due else "confirmed_lineups" if stage_name == "t_minus_15" else "scheduled_window"
        command = prediction_command(
            target_date=args.date,
            timezone_name=args.timezone,
            fixture_id=fixture_id,
            recent_xg_file=recent_xg_file,
            snapshot_root=snapshot_root,
            window_out=window_out,
            snapshot_stage=str(stage_name),
            snapshot_trigger=snapshot_trigger,
        )
        if args.dry_run:
            results.append(
                {
                    "fixture_id": fixture_id,
                    "status": "dry_run_ready",
                    "stage": stage,
                    "snapshot_trigger": snapshot_trigger,
                    "lineup_status": lineup_status["status"],
                    "lineup_confirmed": lineup_status["lineup_confirmed"],
                    "missing_lineup_teams": lineup_status["missing_lineup_teams"],
                    "lineups": lineup_status,
                    "command": command,
                }
            )
            continue
        environment = os.environ.copy()
        environment["API_FOOTBALL_KEY"] = args.api_football_key
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", env=environment)
        results.append(
            {
                "fixture_id": fixture_id,
                "status": "rerun_complete" if completed.returncode == 0 else "rerun_failed",
                "stage": stage,
                "snapshot_trigger": snapshot_trigger,
                "lineup_status": lineup_status["status"],
                "lineup_confirmed": lineup_status["lineup_confirmed"],
                "missing_lineup_teams": lineup_status["missing_lineup_teams"],
                "lineups": lineup_status,
                "returncode": completed.returncode,
                "stdout": completed.stdout.strip(),
                "stderr": completed.stderr.strip(),
            }
        )
    return results


def service(args: argparse.Namespace) -> dict:
    if not args.api_football_key:
        raise SystemExit("API_FOOTBALL_KEY is required")
    fixtures = predictor.api_football_get(
        "fixtures",
        args.api_football_key,
        {"date": args.date, "timezone": args.timezone},
        args.cache_hours,
    )
    t15 = service_t15(args, fixtures)
    postmatch = None
    if not args.skip_postmatch and not args.dry_run:
        postmatch = api_football_postmatch.collect_date(
            target_date=args.date,
            timezone_name=args.timezone,
            api_key=args.api_football_key,
            cache_hours=args.cache_hours,
            snapshot_root=Path(args.snapshot_root),
            ledger_path=Path(args.ledger),
            recent_xg_path=Path(args.recent_xg_file),
            rolling_window=max(1, args.rolling_window),
            monitor_min_sample=max(1, args.monitor_min_sample),
            tuning_min_sample=max(args.monitor_min_sample, args.tuning_min_sample),
            league_id=args.league_id,
            season=args.season,
        )
    return {"date": args.date, "source": "api-football", "xhs_disabled": True, "t_minus_15": t15, "postmatch": postmatch}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    print(json.dumps(service(args), ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
