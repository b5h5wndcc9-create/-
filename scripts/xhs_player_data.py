#!/usr/bin/env python3
"""Refresh and load Xiaohongshu World Cup player ranking data.

The browser refresh is deliberately outside the probability model.  This module
only supplies current scorer/assist context and an auditable freshness status.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RANK_FILE = SCRIPT_DIR / "xhs_shooters.latest.json"
DEFAULT_PROFILES_FILE = SCRIPT_DIR / "xhs_worldcup_players.latest.json"
FIXTURES_URL = "https://www.xiaohongshu.com/worldcup26/fixtures?wcup_tab=scorers"


def parse_timestamp(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return None


def load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def cache_age_hours(path: Path) -> float | None:
    if not path.exists():
        return None
    payload = load_json(path)
    stamp = parse_timestamp(payload.get("updated_at") or payload.get("fetched_at"))
    if stamp is None:
        stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - stamp.astimezone(timezone.utc)).total_seconds() / 3600.0)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _run_openclaw(args: list[str], timeout_seconds: float) -> dict:
    executable = shutil.which("openclaw") or shutil.which("openclaw.cmd") or "openclaw.cmd"
    cmd = [executable, "browser", "--browser-profile", "openclaw", "--timeout", str(int(timeout_seconds * 1000)), "--json", *args]
    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds + 15,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or f"openclaw exited {completed.returncode}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("OpenClaw returned non-JSON output") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("OpenClaw returned an unexpected payload")
    return payload


def _encoded_function(source: str) -> str:
    encoded = base64.b64encode(source.encode("utf-8")).decode("ascii")
    return f"() => (eval(atob('{encoded}')))()"


def check_openclaw_health(timeout_seconds: float = 15.0, retry_delay_seconds: float = 2.0) -> dict:
    """Probe the gateway once, then retry once before declaring it unavailable."""
    checked_at = datetime.now().astimezone().isoformat(timespec="seconds")
    last_error: Exception | None = None
    for attempt in (1, 2):
        try:
            payload = _run_openclaw(["status"], timeout_seconds)
            return {
                "status": "healthy",
                "checked_at": checked_at,
                "attempts": attempt,
                "gateway_reachable": True,
                "profile": payload.get("profile") or "openclaw",
                "browser_running": bool(payload.get("running")),
                "browser_ready": bool(payload.get("cdpReady") and payload.get("cdpHttp")),
            }
        except Exception as exc:
            last_error = exc
            if attempt == 1:
                time.sleep(max(0.0, retry_delay_seconds))
    return {
        "status": "unavailable",
        "checked_at": checked_at,
        "attempts": 2,
        "gateway_reachable": False,
        "profile": "openclaw",
        "browser_running": False,
        "browser_ready": False,
        "error": f"{type(last_error).__name__}: {last_error}",
        "action": "Run `openclaw doctor`, restore the local gateway, then rerun the player-data refresh.",
    }


RANK_EXTRACTOR = r"""() => [...document.querySelectorAll('.xhs-player-rank-row')].map((row, index) => {
  const playerLink = row.querySelector('.xhs-player-rank-row-player');
  const teamLink = row.querySelector('.xhs-player-rank-row-team a');
  const playerHref = playerLink?.getAttribute('href') || '';
  const teamHref = teamLink?.getAttribute('href') || '';
  return {
    rank: Number(row.querySelector('.xhs-player-rank-row-rank-num')?.textContent?.trim() || index + 1),
    player: row.querySelector('.xhs-player-rank-row-name')?.textContent?.trim() || '',
    player_id: Number((playerHref.match(/\/player\/(\d+)/) || [])[1] || 0),
    team: row.querySelector('.xhs-player-rank-row-team-name')?.textContent?.trim() || '',
    team_id: Number((teamHref.match(/\/team\/(\d+)/) || [])[1] || 0),
    value: Number(row.querySelector('.xhs-player-rank-row-value')?.textContent?.trim() || 0)
  };
}).filter(row => row.player && row.team)"""


def _extract_rankings(timeout_seconds: float, health: dict) -> tuple[list[dict], list[dict]]:
    if health.get("status") != "healthy":
        raise RuntimeError(f"OpenClaw gateway unavailable: {health.get('error') or 'health check failed'}")
    if not health.get("browser_running") or not health.get("browser_ready"):
        started = _run_openclaw(["start"], timeout_seconds)
        health["browser_running"] = bool(started.get("running"))
        health["browser_ready"] = bool(started.get("cdpReady") and started.get("cdpHttp"))
        if not health["browser_ready"]:
            raise RuntimeError("OpenClaw browser profile started but CDP is not ready")
    _run_openclaw(["open", FIXTURES_URL], timeout_seconds)
    _run_openclaw(["wait", "--time", "2000"], timeout_seconds)
    scorers_result = _run_openclaw(["evaluate", "--fn", _encoded_function(RANK_EXTRACTOR)], timeout_seconds).get("result")
    if not isinstance(scorers_result, list) or not scorers_result:
        raise RuntimeError("XHS scorer table was not available; login or page state may be invalid")

    _run_openclaw(["navigate", "https://www.xiaohongshu.com/worldcup26/fixtures?wcup_tab=assists"], timeout_seconds)
    _run_openclaw(["wait", "--time", "2000"], timeout_seconds)
    assists_result = _run_openclaw(["evaluate", "--fn", _encoded_function(RANK_EXTRACTOR)], timeout_seconds).get("result")
    if not isinstance(assists_result, list) or not assists_result:
        raise RuntimeError("XHS assist table was not available")

    scorers = [{key: value for key, value in row.items() if key != "value"} | {"goals": int(row.get("value", 0))} for row in scorers_result]
    assists = [{key: value for key, value in row.items() if key != "value"} | {"assists": int(row.get("value", 0))} for row in assists_result]
    return scorers, assists


def _merge_profiles(existing: dict, scorers: list[dict], assists: list[dict], fetched_at: str) -> dict:
    by_id: dict[int, dict] = {}
    for row in existing.get("players") or []:
        if isinstance(row, dict) and row.get("player_id"):
            clean = dict(row)
            clean.update({"scorer_rank": None, "rank_goals": None, "assist_rank": None, "rank_assists": None})
            by_id[int(row["player_id"])] = clean

    for kind, value_key, rows in (("scorer", "goals", scorers), ("assist", "assists", assists)):
        for row in rows:
            player_id = int(row.get("player_id") or 0)
            if not player_id:
                continue
            profile = by_id.setdefault(
                player_id,
                {
                    "player_id": player_id,
                    "short_name": row.get("player"),
                    "team": row.get("team"),
                    "team_id": row.get("team_id"),
                },
            )
            profile["short_name"] = row.get("player") or profile.get("short_name")
            profile["team"] = row.get("team") or profile.get("team")
            profile["team_id"] = row.get("team_id") or profile.get("team_id")
            profile[f"{kind}_rank"] = row.get("rank")
            profile[f"rank_{value_key}"] = row.get(value_key)

    players = sorted(
        by_id.values(),
        key=lambda row: (
            row.get("scorer_rank") is None,
            row.get("scorer_rank") or 9999,
            row.get("assist_rank") is None,
            row.get("assist_rank") or 9999,
            str(row.get("short_name") or ""),
        ),
    )
    return {
        "source": "xiaohongshu_worldcup26_openclaw",
        "fetched_at": fetched_at,
        "season_id": existing.get("season_id") or 10016,
        "shooters": scorers,
        "assists": assists,
        "players": players,
        "errors": [],
    }


def refresh_player_data(
    rank_file: Path = DEFAULT_RANK_FILE,
    profiles_file: Path = DEFAULT_PROFILES_FILE,
    cache_hours: float = 0.25,
    force: bool = False,
    timeout_seconds: float = 60.0,
) -> dict:
    age = cache_age_hours(rank_file)
    cached = load_json(rank_file)
    if not force and age is not None and age <= max(0.0, cache_hours) and (cached.get("shooters") or cached.get("assists")):
        return {
            "status": "fresh_cache",
            "applied": True,
            "cache_age_hours": round(age, 3),
            "shooters_count": len(cached.get("shooters") or []),
            "assists_count": len(cached.get("assists") or []),
            "rank_file": str(rank_file.resolve()),
            "profiles_file": str(profiles_file.resolve()),
        }

    health = check_openclaw_health(timeout_seconds=min(timeout_seconds, 15.0))
    try:
        scorers, assists = _extract_rankings(timeout_seconds, health)
        fetched_at = datetime.now().astimezone().isoformat(timespec="seconds")
        rank_payload = {
            "source": "xiaohongshu_worldcup26_openclaw",
            "updated_at": fetched_at,
            "shooters_updated_at": fetched_at,
            "assists_updated_at": fetched_at,
            "note": "Official XHS World Cup ranking tables refreshed through the logged-in OpenClaw browser.",
            "shooters": scorers,
            "assists": assists,
        }
        profiles_payload = _merge_profiles(load_json(profiles_file), scorers, assists, fetched_at)
        atomic_write_json(rank_file, rank_payload)
        atomic_write_json(profiles_file, profiles_payload)
        return {
            "status": "refreshed",
            "applied": True,
            "cache_age_hours": 0.0,
            "shooters_count": len(scorers),
            "assists_count": len(assists),
            "players_count": len(profiles_payload["players"]),
            "rank_file": str(rank_file.resolve()),
            "profiles_file": str(profiles_file.resolve()),
            "gateway_health": health,
        }
    except Exception as exc:
        cached = load_json(rank_file)
        cache_available = bool(cached.get("shooters") or cached.get("assists"))
        return {
            "status": "degraded_stale_cache" if cache_available else "failed",
            "applied": False,
            "cache_available": cache_available,
            "cache_age_hours": round(age, 3) if age is not None else None,
            "shooters_count": len(cached.get("shooters") or []),
            "assists_count": len(cached.get("assists") or []),
            "rank_file": str(rank_file.resolve()),
            "profiles_file": str(profiles_file.resolve()),
            "gateway_health": health,
            "degraded_reason": "Live XHS player refresh failed; stale cache was retained for audit only and was not attached to match context.",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _team_candidates(value: str, metadata: dict) -> set[str]:
    normalized = str(value or "").strip().casefold()
    candidates = {normalized}
    for row in metadata.get("teams") or []:
        values = [row.get("code"), row.get("english_name"), row.get("chinese_name"), row.get("news_search_name"), *(row.get("aliases") or [])]
        if normalized in {str(item).strip().casefold() for item in values if item}:
            candidates.update(str(item).strip().casefold() for item in values if item)
    return candidates


def build_match_player_context(home: str, away: str, metadata: dict, rank_file: Path, profiles_file: Path, status: dict) -> dict:
    if not status.get("applied"):
        return {
            "match": {"xhs_player_data_status": status},
            "home": {},
            "away": {},
        }
    ranking = load_json(rank_file)
    profiles = load_json(profiles_file)

    def team_block(team: str) -> dict:
        names = _team_candidates(team, metadata)
        shooters = [row for row in ranking.get("shooters") or [] if str(row.get("team") or "").strip().casefold() in names]
        assists = [row for row in ranking.get("assists") or [] if str(row.get("team") or "").strip().casefold() in names]
        player_rows = [row for row in profiles.get("players") or [] if str(row.get("team") or "").strip().casefold() in names]
        block: dict[str, Any] = {}
        if shooters:
            block["shooters"] = shooters
        if assists:
            block["assists"] = assists
        if player_rows:
            block["xhs_player_profiles"] = player_rows
        return block

    return {
        "match": {"xhs_player_data_status": status},
        "home": team_block(home),
        "away": team_block(away),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refresh XHS World Cup scorer, assist and ranked-player data through OpenClaw.")
    parser.add_argument("--rank-file", default=str(DEFAULT_RANK_FILE))
    parser.add_argument("--profiles-file", default=str(DEFAULT_PROFILES_FILE))
    parser.add_argument("--cache-hours", type=float, default=0.25)
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    result = refresh_player_data(
        Path(args.rank_file),
        Path(args.profiles_file),
        cache_hours=args.cache_hours,
        force=args.force,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
