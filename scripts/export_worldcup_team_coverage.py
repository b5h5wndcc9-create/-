#!/usr/bin/env python3
"""Export current World Cup team coverage from World Football Elo data."""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import worldcup_predictor as predictor


def ascii_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    data = predictor.load_elo_data(cache_hours=0)
    metadata = predictor.team_metadata_by_code()
    fixtures = [item for item in data["fixtures"] if item.get("tournament") == "WC"]
    teams: dict[str, dict] = {}
    for fixture in fixtures:
        for side in ("home", "away"):
            code = fixture[f"{side}_code"]
            rating = data["ratings"].get(code, {})
            meta = metadata.get(code, {})
            teams[code] = {
                "code": code,
                "name": fixture[side],
                "chinese_name": meta.get("chinese_name"),
                "news_search_name": ascii_name(fixture[side]),
                "curated_news_search_name": meta.get("news_search_name"),
                "alias_count": len(meta.get("aliases") or []),
                "elo": rating.get("elo"),
                "rank": rating.get("rank"),
                "has_rating": code in data["ratings"],
                "has_metadata": code in metadata,
                "fixture_count": 0,
            }
    for fixture in fixtures:
        teams[fixture["home_code"]]["fixture_count"] += 1
        teams[fixture["away_code"]]["fixture_count"] += 1

    rows = [teams[code] for code in sorted(teams)]
    out = {
        "source": "World Football Elo fixtures.tsv + World.tsv",
        "future_wc_fixture_count": len(fixtures),
        "team_count": len(rows),
        "missing_rating_count": sum(not row["has_rating"] for row in rows),
        "missing_metadata_count": sum(not row["has_metadata"] for row in rows),
        "teams": rows,
    }

    out_json = Path(__file__).resolve().parent / "worldcup_team_coverage.json"
    out_md = Path(__file__).resolve().parent / "worldcup_team_coverage.md"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# World Cup Team Coverage",
        "",
        f"- Source: {out['source']}",
        f"- Future WC fixtures: {out['future_wc_fixture_count']}",
        f"- Teams in fixtures: {out['team_count']}",
        f"- Missing Elo ratings: {out['missing_rating_count']}",
        f"- Missing metadata rows: {out['missing_metadata_count']}",
        "",
        "| Code | Team | 中文名 | Search Name | Aliases | Elo | Rank | Fixtures |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['code']} | {row['name']} | {row.get('chinese_name') or ''} | "
            f"{row.get('curated_news_search_name') or row['news_search_name']} | "
            f"{row.get('alias_count', 0)} | {row['elo']} | {row['rank']} | {row['fixture_count']} |"
        )
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({"json": str(out_json), "report": str(out_md), **{k: out[k] for k in ("future_wc_fixture_count", "team_count", "missing_rating_count", "missing_metadata_count")}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
