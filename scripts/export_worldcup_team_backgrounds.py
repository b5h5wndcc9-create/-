#!/usr/bin/env python3
"""Create a reviewable background scaffold for all World Cup teams.

This intentionally does not invent player or tactical facts. It prepares a
stable place to store manual research that can later be joined into note copy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import worldcup_predictor as predictor


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    metadata = predictor.load_team_metadata()
    ratings = predictor.load_elo_data(cache_hours=12).get("ratings", {})
    teams = []
    for row in sorted(metadata.get("teams", []), key=lambda item: item["code"]):
        rating = ratings.get(row["code"], {})
        teams.append(
            {
                "code": row["code"],
                "english_name": row["english_name"],
                "chinese_name": row["chinese_name"],
                "news_search_name": row["news_search_name"],
                "elo": rating.get("elo"),
                "rank": rating.get("rank"),
                "key_players": [],
                "injury_watch": [],
                "tactical_notes": [],
                "content_angles": [],
                "manual_review_status": "empty",
                "last_reviewed": None,
                "sources": [],
            }
        )

    out = {
        "source": "worldcup_team_metadata.json + World Football Elo World.tsv",
        "note": "Fill factual fields only after manual source review. Empty fields are intentional.",
        "team_count": len(teams),
        "teams": teams,
    }
    out_path = Path(__file__).resolve().parent / "worldcup_team_backgrounds.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"backgrounds": str(out_path), "team_count": len(teams)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
