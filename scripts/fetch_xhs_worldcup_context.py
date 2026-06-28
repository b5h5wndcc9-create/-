#!/usr/bin/env python3
"""Convert the Xiaohongshu World Cup schedule page into prediction context JSON."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from http_cache import XHS_MOBILE_HEADERS, request_text
import worldcup_predictor as predictor


DEFAULT_XHS_WORLDCUP_URL = (
    "https://xhslink.com/m/9IveVPoQQHt?xhsshare=CopyLink"
    "&appuid=644cdb1a000000001400ebbd&apptime=1781701243"
    "&share_id=cd6112abc33d41ea86f994da128a6a64"
)
DEFAULT_RANK_FILE = Path(__file__).resolve().parent / "xhs_shooters.latest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch XHS World Cup schedule data and build today_context.latest.json.")
    parser.add_argument("--url", default=DEFAULT_XHS_WORLDCUP_URL, help="XHS World Cup schedule share URL")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "today_context.latest.json"))
    parser.add_argument("--cache-html", default=str(Path(__file__).resolve().parent / "cache" / "xhs_worldcup_schedule.html"))
    parser.add_argument("--rank-file", default=str(DEFAULT_RANK_FILE), help="Optional local JSON with XHS shooters/assists rankings")
    parser.add_argument("--no-rank-data", action="store_true", help="Do not attach local scorer/assist rankings to prediction context")
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def extract_setup_state(html: str) -> dict:
    match = re.search(r"<script>window\.__SETUP_SERVER_STATE__=(.*?)</script>", html, re.S)
    if not match:
        raise ValueError("Could not find window.__SETUP_SERVER_STATE__ in XHS page")
    return json.loads(match.group(1))


def find_calendar_data(state: dict) -> dict:
    for key, value in state.items():
        if isinstance(value, dict) and isinstance((value.get("data") or {}).get("calendarList"), list):
            return value.get("data") or {}
    raise ValueError("Could not find calendarList in XHS page state")


def metadata_lookup() -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    for row in predictor.load_team_metadata().get("teams", []):
        values = [row.get("code"), row.get("english_name"), row.get("chinese_name"), row.get("news_search_name")]
        values.extend(row.get("aliases") or [])
        for value in values:
            if value:
                lookup[str(value).strip().lower()] = row
    return lookup


def english_team(name: str, lookup: dict[str, dict]) -> str:
    row = lookup.get(str(name).strip().lower())
    return row.get("english_name") if row and row.get("english_name") else name


def compact_date(value: object) -> str:
    text = str(value or "")
    return text[:8] if len(text) >= 8 else text


def result_available(match: dict) -> bool:
    return match.get("statusId") == 8 and match.get("homeScore") is not None and match.get("awayScore") is not None


def empty_record(group_label: str = "") -> dict:
    return {
        "group": group_label,
        "played": 0,
        "points": 0,
        "goals_for": 0,
        "goals_against": 0,
        "goal_difference": 0,
    }


def standings_snapshot(records: dict[str, dict], group_label: str) -> dict[str, dict]:
    rows = [dict(row) for row in records.values() if row.get("group") == group_label]
    rows.sort(key=lambda row: (-row["points"], -row["goal_difference"], -row["goals_for"], row.get("team", "")))
    out = {}
    for index, row in enumerate(rows, start=1):
        row["position"] = index
        out[row["team"]] = row
    return out


def update_standings(records: dict[str, dict], match: dict) -> None:
    group_label = str(match.get("groupLabel") or "")
    home = str(match.get("homeTeamName") or "")
    away = str(match.get("awayTeamName") or "")
    if not home or not away or not result_available(match):
        return
    home_score = int(match.get("homeScore") or 0)
    away_score = int(match.get("awayScore") or 0)
    for team in (home, away):
        records.setdefault(team, empty_record(group_label))
        records[team]["team"] = team
        records[team]["group"] = group_label
    records[home]["played"] += 1
    records[away]["played"] += 1
    records[home]["goals_for"] += home_score
    records[home]["goals_against"] += away_score
    records[away]["goals_for"] += away_score
    records[away]["goals_against"] += home_score
    if home_score > away_score:
        records[home]["points"] += 3
    elif home_score < away_score:
        records[away]["points"] += 3
    else:
        records[home]["points"] += 1
        records[away]["points"] += 1
    for team in (home, away):
        records[team]["goal_difference"] = records[team]["goals_for"] - records[team]["goals_against"]


def normalize_rank_rows(rows: object, value_key: str) -> list[dict]:
    if not isinstance(rows, list):
        return []
    out = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        value = row.get(value_key, row.get("value", 0))
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = 0
        normalized = {
            "player": row.get("player") or row.get("playerName") or row.get("name"),
            "team": row.get("team") or row.get("teamName"),
            "rank": row.get("rank", index),
            value_key: value,
        }
        if row.get("penalty_goals") is not None:
            normalized["penalty_goals"] = row.get("penalty_goals")
        if normalized["player"] and normalized["team"]:
            out.append(normalized)
    return out


def load_rank_data(rank_file: str | None) -> tuple[list[dict], list[dict], dict]:
    status = {"shooters": "unavailable", "assists": "unavailable", "errors": []}
    if not rank_file:
        return [], [], status
    path = Path(rank_file)
    if not path.exists():
        status["shooters"] = "missing_file"
        status["assists"] = "missing_file"
        status["errors"].append(f"rank file not found: {path}")
        return [], [], status
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        status["shooters"] = "file_error"
        status["assists"] = "file_error"
        status["errors"].append(f"rank file parse failed: {path}: {exc}")
        return [], [], status
    if not isinstance(payload, dict):
        status["shooters"] = "file_error"
        status["assists"] = "file_error"
        status["errors"].append(f"rank file must contain a JSON object: {path}")
        return [], [], status

    shooters = normalize_rank_rows(payload.get("shooters") or payload.get("scorers"), "goals")
    assists = normalize_rank_rows(payload.get("assists") or payload.get("assistants"), "assists")
    status["shooters"] = "loaded_file" if shooters else "missing"
    status["assists"] = "loaded_file" if assists else "missing"
    status["rank_file"] = str(path.resolve())
    status["shooters_count"] = len(shooters)
    status["assists_count"] = len(assists)
    return shooters, assists, status


def fetch_rank_data(rank_file: str | None = None) -> tuple[list[dict], list[dict], dict]:
    shooters, assists, status = load_rank_data(rank_file)
    if shooters or assists or status.get("errors"):
        return shooters, assists, status
    status = {"shooters": "unavailable", "assists": "unavailable", "errors": []}
    # The XHS component fetches this through a signed/client bridge. Plain HTTP often returns an empty 406 payload.
    # Keep the attempt for observability, but do not fabricate ranking data when the endpoint refuses public access.
    return [], [], status


def player_rows_for_team(rows: list[dict], team_name: str, value_key: str) -> list[dict]:
    out = []
    for index, row in enumerate(rows, start=1):
        team = str(row.get("teamName") or row.get("team") or "")
        if team and team != team_name:
            continue
        out.append(
            {
                "player": row.get("playerName") or row.get("name") or row.get("player"),
                "rank": row.get("rank", index),
                value_key: row.get("value", row.get(value_key, 0)),
                **({"penalty_goals": row.get("penalty_goals")} if row.get("penalty_goals") is not None else {}),
            }
        )
    return out


def reversed_match_context(context: dict) -> dict:
    return {
        "match": dict(context.get("match") or {}),
        "home": dict(context.get("away") or {}),
        "away": dict(context.get("home") or {}),
    }


def build_context(calendar_data: dict, rank_file: str | None = None) -> dict:
    lookup = metadata_lookup()
    records: dict[str, dict] = {}
    matches_context: dict[str, dict] = {}
    fixtures: list[dict] = []
    shooters, assists, rank_status = fetch_rank_data(rank_file)
    calendar_list = sorted(calendar_data.get("calendarList") or [], key=lambda row: compact_date(row.get("date")))

    for day in calendar_list:
        date_value = compact_date(day.get("date"))
        matches = sorted(day.get("matches") or [], key=lambda row: int(row.get("matchTime") or 0))
        for match in matches:
            home_cn = str(match.get("homeTeamName") or "")
            away_cn = str(match.get("awayTeamName") or "")
            if not home_cn or not away_cn:
                continue
            group_label = str(match.get("groupLabel") or "")
            snapshot = standings_snapshot(records, group_label)
            home_en = english_team(home_cn, lookup)
            away_en = english_team(away_cn, lookup)
            fixtures.append(
                {
                    "home": home_en,
                    "away": away_en,
                    "raw_home": home_cn,
                    "raw_away": away_cn,
                    "date": f"{date_value[:4]}-{date_value[4:6]}-{date_value[6:8]}",
                    "source": "xhs",
                    "xhs_match_id": match.get("matchId"),
                    "status": match.get("statusDesc"),
                    "status_id": match.get("statusId"),
                    "kickoff_label": match.get("matchTimeLabel"),
                    "tournament": "WC",
                    "group_label": group_label,
                    "venue": None,
                    "api_football_fixture": None,
                }
            )
            home_standings = snapshot.get(home_cn)
            away_standings = snapshot.get(away_cn)
            home_block = {
                "xhs_team_name": home_cn,
                "motivation_status": "normal",
                "playstyle": "balanced",
                "playstyle_confidence": "low",
                "playstyle_evidence": [],
                "xhs_schedule_note": (match.get("liveInfo") or {}).get("matchHighlight"),
            }
            away_block = {
                "xhs_team_name": away_cn,
                "motivation_status": "normal",
                "playstyle": "balanced",
                "playstyle_confidence": "low",
                "playstyle_evidence": [],
                "xhs_schedule_note": (match.get("liveInfo") or {}).get("matchHighlight"),
            }
            if home_standings:
                home_block["standings"] = {k: v for k, v in home_standings.items() if k != "team"}
            if away_standings:
                away_block["standings"] = {k: v for k, v in away_standings.items() if k != "team"}
            home_shooters = player_rows_for_team(shooters, home_cn, "goals")
            away_shooters = player_rows_for_team(shooters, away_cn, "goals")
            home_assists = player_rows_for_team(assists, home_cn, "assists")
            away_assists = player_rows_for_team(assists, away_cn, "assists")
            if home_shooters:
                home_block["shooters"] = home_shooters
            if away_shooters:
                away_block["shooters"] = away_shooters
            if home_assists:
                home_block["assists"] = home_assists
            if away_assists:
                away_block["assists"] = away_assists

            match_context = {
                "match": {
                    "fixture_tournament": "WC",
                    "stage": "group" if "组" in group_label else str(match.get("roundStage") or ""),
                    "group_label": group_label,
                    "xhs_date": date_value,
                    "xhs_match_time_label": match.get("matchTimeLabel"),
                    "xhs_status": match.get("statusDesc"),
                    "xhs_match_id": match.get("matchId"),
                    "xhs_context_status": {
                        "schedule": "loaded",
                        "standings": "computed_from_completed_calendar_results",
                        "shooters": rank_status["shooters"],
                        "assists": rank_status["assists"],
                    },
                    "enable_tournament_adjustment": True,
                    "enable_group_context_adjustment": True,
                },
                "home": home_block,
                "away": away_block,
            }
            direct_keys = {
                f"{home_en} vs {away_en}",
                f"{home_en}_vs_{away_en}",
                f"{home_en}-{away_en}",
                f"{home_en}|{away_en}",
                f"{home_cn} vs {away_cn}",
            }
            reverse_keys = {
                f"{away_en} vs {home_en}",
                f"{away_en}_vs_{home_en}",
                f"{away_en}-{home_en}",
                f"{away_en}|{home_en}",
                f"{away_cn} vs {home_cn}",
            }
            for key in direct_keys:
                matches_context[key] = match_context
            reverse_context = reversed_match_context(match_context)
            for key in reverse_keys:
                matches_context[key] = reverse_context
            update_standings(records, match)

    return {
        "note": "Generated from Xiaohongshu World Cup schedule page. Standings are computed from completed calendar results available in the page. Shooter/assist data is included when available from a local ranking file.",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": {
            "name": "xiaohongshu_worldcup_schedule",
            "rank_status": rank_status,
        },
        "match": {
            "fixture_tournament": "WC",
            "stage": "group",
            "enable_tournament_adjustment": True,
            "enable_group_context_adjustment": True,
        },
        "fixtures": fixtures,
        "matches": matches_context,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    html = request_text(
        args.url,
        headers=XHS_MOBILE_HEADERS,
        timeout=25,
        errors="replace",
    )
    cache_path = Path(args.cache_html)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(html, encoding="utf-8")
    state = extract_setup_state(html)
    calendar_data = find_calendar_data(state)
    context = build_context(calendar_data, None if args.no_rank_data else args.rank_file)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    result = {
        "out": str(out_path.resolve()),
        "fixtures": len(context.get("fixtures") or []),
        "matches": len(context.get("matches") or {}),
        "rank_status": context["source"]["rank_status"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
