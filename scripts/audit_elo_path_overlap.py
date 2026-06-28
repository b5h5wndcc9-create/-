#!/usr/bin/env python3
"""Static read-only audit for Elo path overlap in production code."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_FILES = [
    Path("scripts/worldcup_predictor.py"),
    Path("scripts/football_model_core.py"),
    Path("scripts/football_context_signals.py"),
    Path("scripts/backtest_predictor.py"),
    Path("scripts/tune_model_params.py"),
    Path("scripts/tune_production_calibration.py"),
]

ELO_PATTERN = re.compile(r"\belo\b|elo_|_elo|rating", re.IGNORECASE)
OVERLAP_HINTS = {
    "mismatch_boost": "total_goals_or_xg_channel",
    "favorite_late_goal": "strong_team_goal_channel",
    "home_advantage": "home_away_goal_channel",
    "rank": "team_strength_channel",
    "rating": "team_strength_channel",
    "market": "market_fusion_channel",
    "odds": "market_fusion_channel",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit static Elo path overlap without importing production modules.")
    parser.add_argument("--files", nargs="*", type=Path, default=DEFAULT_FILES)
    parser.add_argument("--reports-output", type=Path, default=Path("data/historical_replay/reports"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args(argv)


def audit(args: argparse.Namespace) -> dict[str, Any]:
    findings = []
    for path in args.files:
        if not path.exists():
            findings.append({"file": str(path), "status": "missing", "severity": "unclear"})
            continue
        findings.extend(scan_file(path))
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id or f"elo_path_overlap_{safe_now()}",
        "read_only_static_scan": True,
        "production_modules_imported": False,
        "production_prediction_modified": False,
        "snapshot_modified": False,
        "files": [str(path) for path in args.files],
        "findings": findings,
        "summary": summarize_findings(findings),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
    }
    write_report(args.reports_output, report, pretty=args.pretty)
    return report


def scan_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    functions = function_ranges(text)
    findings = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not ELO_PATTERN.search(line):
            continue
        context = function_for_line(functions, lineno)
        hints = [channel for token, channel in OVERLAP_HINTS.items() if token in line.casefold()]
        severity = "confirmed" if hints else "probable"
        findings.append(
            {
                "file": str(path),
                "line": lineno,
                "function": context,
                "severity": severity,
                "line_text": line.strip()[:240],
                "overlap_channels": sorted(set(hints or ["team_strength_channel"])),
                "affects_production_prediction": path.name in {"worldcup_predictor.py", "football_model_core.py", "football_context_signals.py"},
            }
        )
    return findings


def function_ranges(text: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    ranges = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ranges.append({"name": node.name, "start": node.lineno, "end": getattr(node, "end_lineno", node.lineno)})
    return ranges


def function_for_line(functions: list[dict[str, Any]], lineno: int) -> str | None:
    for fn in sorted(functions, key=lambda item: item["start"], reverse=True):
        if fn["start"] <= lineno <= fn["end"]:
            return fn["name"]
    return None


def summarize_findings(findings: list[dict[str, Any]]) -> dict[str, Any]:
    confirmed = [row for row in findings if row.get("severity") == "confirmed"]
    probable = [row for row in findings if row.get("severity") == "probable"]
    unclear = [row for row in findings if row.get("severity") == "unclear"]
    return {
        "finding_count": len(findings),
        "confirmed_overlap_paths": len(confirmed),
        "probable_overlap_paths": len(probable),
        "unclear_paths": len(unclear),
        "production_affecting_findings": sum(1 for row in findings if row.get("affects_production_prediction")),
        "files_with_findings": sorted({row.get("file") for row in findings if row.get("file")}),
    }


def write_report(reports_output: Path, report: dict[str, Any], *, pretty: bool) -> None:
    reports_output.mkdir(parents=True, exist_ok=True)
    json_path = reports_output / f"elo_path_overlap_audit_v1.{report['run_id']}.json"
    md_path = reports_output / f"elo_path_overlap_audit_v1.{report['run_id']}.md"
    if json_path.exists() or md_path.exists():
        raise SystemExit(f"Refusing to overwrite existing Elo audit report: {json_path}")
    report["report_paths"] = {"json": str(json_path.resolve()), "markdown": str(md_path.resolve())}
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2 if pretty else None, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Elo Path Overlap Audit v1",
        "",
        "Static read-only scan. No production module was imported or executed.",
        "",
        f"- Run ID: `{report['run_id']}`",
        f"- Findings: {summary['finding_count']}",
        f"- Confirmed overlap paths: {summary['confirmed_overlap_paths']}",
        f"- Probable overlap paths: {summary['probable_overlap_paths']}",
        f"- Production-affecting findings: {summary['production_affecting_findings']}",
        "",
        "## Top Findings",
    ]
    for row in report["findings"][:25]:
        if row.get("status") == "missing":
            lines.append(f"- {row['file']}: missing")
        else:
            lines.append(f"- {row['file']}:{row['line']} `{row.get('function')}` {row['severity']} {', '.join(row['overlap_channels'])}")
    return "\n".join(lines) + "\n"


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
    result = audit(parse_args(argv))
    print(json.dumps({k: result[k] for k in ("run_id", "summary", "report_paths")}, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
