#!/usr/bin/env python3
"""Audit overlap between standings and scorer/assist context adjustments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import worldcup_predictor as predictor


def component(team: dict, keep_standings: bool, keep_players: bool) -> dict:
    value = dict(team)
    if not keep_standings:
        value.pop("standings", None)
    if not keep_players:
        for key in ("shooters", "scorers", "assists", "assistants"):
            value.pop(key, None)
    return predictor.competition_table_adjustment(value, "team")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit standings/player signal overlap in daily prediction contexts.")
    parser.add_argument("--input", required=True, help="Daily predictions JSON")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "context_signal_overlap.latest.json"))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    daily = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    rows = []
    overlap_sides = 0
    for daily_row in daily.get("rows") or []:
        output = daily_row.get("output") or {}
        context_path = output.get("context")
        if not context_path or not Path(context_path).exists():
            continue
        context = json.loads(Path(context_path).read_text(encoding="utf-8-sig"))
        fixture = daily_row.get("fixture") or {}
        item = {"match": f"{fixture.get('home')} vs {fixture.get('away')}", "sides": {}}
        for side in ("home", "away"):
            team = context.get(side) or {}
            full = component(team, True, True)
            standings_only = component(team, True, False)
            players_only = component(team, False, True)
            overlap = bool(standings_only.get("applied") and players_only.get("applied"))
            overlap_sides += int(overlap)
            item["sides"][side] = {
                "overlap": overlap,
                "full": {"elo_delta": full.get("elo_delta"), "xg_delta": full.get("xg_delta"), "reasons": full.get("reasons")},
                "standings_only": {"elo_delta": standings_only.get("elo_delta"), "xg_delta": standings_only.get("xg_delta")},
                "players_only": {"elo_delta": players_only.get("elo_delta"), "xg_delta": players_only.get("xg_delta")},
            }
        rows.append(item)
    output = {
        "matches": len(rows),
        "team_sides": len(rows) * 2,
        "overlap_sides": overlap_sides,
        "overlap_rate": round(overlap_sides / max(1, len(rows) * 2), 4),
        "performance_ablation_status": "unavailable_without_historical_feature_snapshots",
        "promotion_eligible": False,
        "note": "This is a sensitivity/provenance audit, not evidence that either signal improves out-of-sample accuracy.",
        "rows": rows,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
