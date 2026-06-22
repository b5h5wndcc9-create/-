#!/usr/bin/env python3
"""Scrape current 2026 World Cup group standings with Scrapling."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib import robotparser

from scrapling.fetchers import Fetcher

from scrape_recent_xg import DEFAULT_METADATA, load_team_index, normalize_name


SOURCE_URL = "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup"
ROBOTS_URL = "https://en.wikipedia.org/robots.txt"
USER_AGENT = "CodexWorldCupCollector/1.0"
GROUPS = tuple("ABCDEFGHIJKL")
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_JSON = SCRIPT_DIR / "worldcup_team_data.latest.json"


class WorldCupCollectionError(RuntimeError):
    pass


def fetch_bytes(url: str) -> tuple[int, bytes]:
    response = Fetcher.get(
        url,
        timeout=30,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8"},
    )
    return int(response.status), bytes(response.body)


def verify_robots() -> dict:
    status, body = fetch_bytes(ROBOTS_URL)
    if status != 200:
        raise WorldCupCollectionError(f"robots.txt returned HTTP {status}")
    text = body.decode("utf-8-sig", errors="replace")
    parser = robotparser.RobotFileParser()
    parser.set_url(ROBOTS_URL)
    parser.parse(text.splitlines())
    allowed = parser.can_fetch(USER_AGENT, SOURCE_URL)
    if not allowed:
        raise WorldCupCollectionError(f"robots.txt does not allow {USER_AGENT} to fetch the article")
    return {"url": ROBOTS_URL, "http_status": status, "allowed": True}


def direct_text(node) -> str:
    return str(node.get_all_text(separator=" ", strip=True)).strip()


def stat_table(table) -> bool:
    header = table.css("tr:first-child")[0] if table.css("tr:first-child") else None
    if header is None:
        return False
    labels = {direct_text(item) for item in header.css("abbr")}
    return {"Pld", "W", "D", "L", "GF", "GA", "GD", "Pts"}.issubset(labels)


def parse_int(value: str, field: str) -> int:
    cleaned = value.replace("−", "-").replace("+", "").strip()
    match = re.search(r"-?\d+", cleaned)
    if not match:
        raise WorldCupCollectionError(f"invalid {field} value: {value!r}")
    return int(match.group(0))


def resolve_team(raw_name: str, index: dict[str, dict]) -> dict:
    metadata = index.get(normalize_name(raw_name))
    if metadata:
        return metadata
    raise WorldCupCollectionError(f"team name is not mapped in worldcup_team_metadata.json: {raw_name}")


def parse_standings(page, metadata_path: Path) -> tuple[list[dict], list[dict]]:
    tables = [table for table in page.css("table.wikitable") if stat_table(table)]
    if len(tables) < 12:
        raise WorldCupCollectionError(f"expected 12 group tables, found {len(tables)}")
    index = load_team_index(metadata_path)
    teams: list[dict] = []
    audits: list[dict] = []

    for group, table in zip(GROUPS, tables[:12]):
        loaded = 0
        for row in table.css("tr")[1:]:
            team_links = row.css("th[scope='row'] a")
            cells = row.css(":scope > td")
            if not team_links or len(cells) < 9:
                continue
            raw_name = direct_text(team_links[0])
            metadata = resolve_team(raw_name, index)
            values = [direct_text(cell) for cell in cells]
            record = {
                "group": group,
                "position": parse_int(values[0], "position"),
                "code": metadata.get("code"),
                "team": metadata.get("english_name") or raw_name,
                "source_team_name": raw_name,
                "chinese_name": metadata.get("chinese_name"),
                "played": parse_int(values[1], "played"),
                "won": parse_int(values[2], "won"),
                "drawn": parse_int(values[3], "drawn"),
                "lost": parse_int(values[4], "lost"),
                "goals_for": parse_int(values[5], "goals_for"),
                "goals_against": parse_int(values[6], "goals_against"),
                "goal_difference": parse_int(values[7], "goal_difference"),
                "points": parse_int(values[8], "points"),
                "xg_for": None,
                "xg_against": None,
                "xg_status": "not_available_from_source",
                "team_page": "https://en.wikipedia.org" + str(team_links[0].attrib.get("href") or ""),
            }
            teams.append(record)
            loaded += 1
        audits.append({"group": group, "rows_loaded": loaded})

    codes = [str(row["code"]) for row in teams]
    if len(teams) != 48:
        raise WorldCupCollectionError(f"expected 48 teams, parsed {len(teams)}")
    if len(set(codes)) != 48:
        raise WorldCupCollectionError("duplicate canonical team codes detected")
    return teams, audits


def write_csv(path: Path, teams: list[dict]) -> None:
    fields = [
        "group",
        "position",
        "code",
        "team",
        "chinese_name",
        "played",
        "won",
        "drawn",
        "lost",
        "goals_for",
        "goals_against",
        "goal_difference",
        "points",
        "xg_for",
        "xg_against",
        "xg_status",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(teams)


def write_markdown(path: Path, payload: dict) -> None:
    lines = [
        "# 2026 世界杯球队数据",
        "",
        f"- 采集时间：{payload['generated_at']}",
        f"- 来源：[{payload['source']}]({payload['source']})",
        f"- 覆盖：{payload['coverage']['teams_loaded']}/48 支球队",
        "- xG：来源页面不提供，保持为空，未进行推算。",
        "",
    ]
    for group in GROUPS:
        lines.extend(
            [
                f"## {group} 组",
                "",
                "| 排名 | 球队 | 场次 | 胜 | 平 | 负 | 进球 | 失球 | 净胜球 | 积分 |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in payload["teams"]:
            if row["group"] != group:
                continue
            lines.append(
                f"| {row['position']} | {row['team']} | {row['played']} | {row['won']} | "
                f"{row['drawn']} | {row['lost']} | {row['goals_for']} | {row['goals_against']} | "
                f"{row['goal_difference']:+d} | {row['points']} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def collect(source_url: str, metadata_path: Path) -> dict:
    robots = verify_robots()
    status, body = fetch_bytes(source_url)
    if status != 200:
        raise WorldCupCollectionError(f"source returned HTTP {status}")
    from scrapling.parser import Selector

    page = Selector(body, url=source_url)
    teams, table_audit = parse_standings(page, metadata_path)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {
        "status": "loaded",
        "generated_at": generated_at,
        "source": source_url,
        "source_type": "public_article_group_standings",
        "collector": "Scrapling 0.4.9",
        "robots": robots,
        "coverage": {
            "teams_expected": 48,
            "teams_loaded": len(teams),
            "groups_loaded": len(table_audit),
            "xg_teams_loaded": 0,
        },
        "model_usage": {
            "standings_context": "eligible_after freshness review",
            "recent_xg": "not eligible; source has no xG",
        },
        "table_audit": table_audit,
        "teams": teams,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-url", default=SOURCE_URL)
    parser.add_argument("--metadata-file", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument("--markdown-output", type=Path)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    try:
        payload = collect(args.source_url, args.metadata_file)
    except WorldCupCollectionError as exc:
        raise SystemExit(f"World Cup collection failed: {exc}") from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = args.csv_output or args.output.with_suffix(".csv")
    markdown_path = args.markdown_output or args.output.with_suffix(".md")
    write_csv(csv_path, payload["teams"])
    write_markdown(markdown_path, payload)
    result = {
        "status": payload["status"],
        "generated_at": payload["generated_at"],
        "teams_loaded": payload["coverage"]["teams_loaded"],
        "groups_loaded": payload["coverage"]["groups_loaded"],
        "xg_teams_loaded": payload["coverage"]["xg_teams_loaded"],
        "json": str(args.output.resolve()),
        "csv": str(csv_path.resolve()),
        "markdown": str(markdown_path.resolve()),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
