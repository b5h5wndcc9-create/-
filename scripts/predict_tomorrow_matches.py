#!/usr/bin/env python3
"""Predict all World Football Elo fixtures for a target date.

This is a simple wrapper for users who do not want to copy one_click_predict.py
commands match by match. It writes a compact Markdown report plus JSON.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import worldcup_predictor as predictor


SCRIPT_DIR = Path(__file__).resolve().parent
ONE_CLICK = SCRIPT_DIR / "one_click_predict.py"
XHS_CONTEXT = SCRIPT_DIR / "today_context.latest.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict every fixture on a target date.")
    parser.add_argument("--date", help="Target date in YYYY-MM-DD. Default: tomorrow.")
    parser.add_argument("--neutral", action="store_true", default=True)
    parser.add_argument("--news-engine", choices=("legacy", "async", "async-llm"), default="async")
    parser.add_argument("--news-impact", choices=("review-only", "conservative"), default="review-only")
    parser.add_argument("--max-articles", type=int, default=8)
    parser.add_argument("--params-file", help="JSON model parameter file to pass through to one_click_predict.py")
    parser.add_argument("--allow-default-elo", action="store_true", help="Allow unresolved teams to use default Elo in child predictions")
    parser.add_argument("--out-dir", default=str(SCRIPT_DIR / "daily_predictions"))
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def target_date(value: str | None) -> str:
    if value:
        return value
    return (date.today() + timedelta(days=1)).isoformat()


def load_xhs_fixtures(day: str, path: Path | None = None) -> list[dict]:
    path = path or XHS_CONTEXT
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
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


def load_fixtures(day: str) -> list[dict]:
    xhs_fixtures = load_xhs_fixtures(day)
    if xhs_fixtures:
        return xhs_fixtures
    data = predictor.load_elo_data(cache_hours=1)
    return [fixture for fixture in data["fixtures"] if fixture.get("date") == day]


def run_one_match(args: argparse.Namespace, fixture: dict) -> dict:
    cmd = [
        sys.executable,
        str(ONE_CLICK),
        fixture["home"],
        fixture["away"],
        "--neutral",
        "--api-football-date",
        fixture["date"],
        "--news-engine",
        args.news_engine,
        "--news-impact",
        args.news_impact,
        "--max-articles",
        str(args.max_articles),
        "--skip-team-profiles",
        "--pretty",
    ]
    if args.params_file:
        cmd.extend(["--params-file", args.params_file])
    if args.allow_default_elo:
        cmd.append("--allow-default-elo")
    completed = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        return {
            "fixture": fixture,
            "error": completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}",
        }
    try:
        output = json.loads(completed.stdout)
    except json.JSONDecodeError:
        output = {"raw_stdout": completed.stdout}
    return {"fixture": fixture, "output": output}


def write_report(path: Path, day: str, rows: list[dict]) -> None:
    lines = [
        f"# Daily Football Predictions: {day}",
        "",
        "| Match | Lean | xG | Top scores | Risk path | Files |",
        "|---|---:|---:|---|---|---|",
    ]
    for row in rows:
        fixture = row["fixture"]
        match = f"{fixture['home']} vs {fixture['away']}"
        if row.get("error"):
            lines.append(f"| {match} | ERROR | - | - | {row['error']} | - |")
            continue
        output = row.get("output", {})
        top_scores = " / ".join(f"{item['score']} {item['probability']}" for item in output.get("top_scores", [])[:3])
        xg = output.get("expected_goals", {})
        multi = output.get("multi_factor_view", {})
        risk = " / ".join(
            f"{item['score']} {item['probability']}"
            for item in (multi.get("upset_or_resistance_paths") or [])[:2]
        )
        files = f"[summary]({output.get('summary')})"
        lines.append(
            f"| {match} | {output.get('lean')} {output.get('lean_probability')} | "
            f"{xg.get('home')} - {xg.get('away')} | {top_scores} | {risk} | {files} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    day = target_date(args.date)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = load_fixtures(day)
    if not fixtures:
        print(json.dumps({"date": day, "matches": 0, "message": "No fixtures found."}, ensure_ascii=False, indent=2))
        return

    rows = [run_one_match(args, fixture) for fixture in fixtures]
    json_path = out_dir / f"{day}_predictions.json"
    md_path = out_dir / f"{day}_predictions.md"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(md_path, day, rows)
    print(
        json.dumps(
            {
                "date": day,
                "matches": len(fixtures),
                "report": str(md_path.resolve()),
                "json": str(json_path.resolve()),
            },
            ensure_ascii=False,
            indent=2 if args.pretty else None,
        )
    )


if __name__ == "__main__":
    main()
