#!/usr/bin/env python3
"""Read-only audit of World Cup prediction snapshot coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_STAGES = ("t_minus_1", "t_minus_75", "t_minus_15")
BEST_STAGE_PRIORITY = ("t_minus_15", "t_minus_75", "t_minus_1")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SNAPSHOT_ROOT = ROOT / "scripts" / "prediction_snapshots"
DEFAULT_DAILY_ROOT = ROOT / "scripts" / "daily_predictions"
DEFAULT_REPORT_ROOT = ROOT / "data" / "production_validation" / "reports"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_team(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def kickoff_from_fixture(fixture: dict[str, Any]) -> str | None:
    for key in ("kickoff_at", "kickoff", "date_time"):
        if fixture.get(key):
            return str(fixture[key])
    date_value = fixture.get("date") or fixture.get("local_date")
    if not date_value:
        return None
    label = fixture.get("kickoff_label") or "00:00"
    if "T" in str(date_value):
        return str(date_value)
    return f"{date_value}T{label}:00+08:00"


def fixture_keys(fixture: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for key, prefix in (("api_football_fixture", "api"), ("fixture_id", "api"), ("xhs_match_id", "xhs")):
        if fixture.get(key) not in (None, ""):
            keys.add(f"{prefix}:{fixture[key]}")
    date_value = fixture.get("date") or fixture.get("local_date")
    home = fixture.get("home") or fixture.get("home_team")
    away = fixture.get("away") or fixture.get("away_team")
    if date_value and home and away:
        keys.add(f"teams:{date_value}:{normalize_team(home)}:{normalize_team(away)}")
    return keys


def primary_fixture_id(fixture: dict[str, Any]) -> str:
    for key in ("api_football_fixture", "fixture_id", "xhs_match_id"):
        if fixture.get(key) not in (None, ""):
            return str(fixture[key])
    keys = sorted(fixture_keys(fixture))
    return keys[0] if keys else "unknown"


def snapshot_record(path: Path) -> dict[str, Any]:
    payload = load_json(path)
    fixture = payload.get("fixture") or {}
    schema_version = payload.get("schema_version")
    stage = payload.get("stage") or payload.get("snapshot_stage")
    excluded = payload.get("excluded_from_backtest") is True
    stage_validation = payload.get("stage_validation") or {}
    if excluded:
        status = "excluded"
    elif schema_version == 2:
        status = "valid" if stage_validation.get("status") == "valid" else "invalid"
    elif schema_version == 1 and stage in VALID_STAGES and isinstance(fixture, dict):
        status = "valid"
    else:
        status = "invalid"
    return {
        "path": str(path),
        "payload": payload,
        "fixture": fixture,
        "fixture_id": primary_fixture_id(fixture),
        "keys": fixture_keys(fixture),
        "home_team": fixture.get("home") or fixture.get("home_team"),
        "away_team": fixture.get("away") or fixture.get("away_team"),
        "kickoff_at": kickoff_from_fixture(fixture),
        "stage": stage,
        "schema_version": schema_version,
        "status": status,
        "generated_at": payload.get("generated_at") or "",
    }


def load_snapshots(snapshot_root: Path) -> list[dict[str, Any]]:
    records = []
    if not snapshot_root.exists():
        return records
    for path in sorted(snapshot_root.rglob("*.json")):
        try:
            records.append(snapshot_record(path))
        except (OSError, json.JSONDecodeError):
            continue
    return records


def daily_fixture_records(daily_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not daily_root.exists():
        return records
    for path in sorted(daily_root.glob("*_predictions.json")):
        try:
            data = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        rows = data.get("rows", []) if isinstance(data, dict) else data
        for row in rows or []:
            fixture = row.get("fixture") if isinstance(row, dict) else None
            if not isinstance(fixture, dict):
                continue
            records.append({
                "fixture_id": primary_fixture_id(fixture),
                "keys": fixture_keys(fixture),
                "home_team": fixture.get("home") or fixture.get("home_team"),
                "away_team": fixture.get("away") or fixture.get("away_team"),
                "kickoff_at": kickoff_from_fixture(fixture),
            })
    return records


def git_metadata(root: Path = ROOT) -> dict[str, Any]:
    def run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(args, cwd=str(root), text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    status = run(["git", "status", "--porcelain"])
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "dirty": None if status is None else bool(status),
    }


def input_hashes(paths: list[Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            hashes[str(path)] = sha256_file(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*.json")):
                hashes[str(child)] = sha256_file(child)
    return hashes


def choose_stage_record(records: list[dict[str, Any]]) -> dict[str, Any]:
    rank = {"valid": 3, "invalid": 2, "excluded": 1, "missing": 0}
    return max(records, key=lambda r: (rank.get(r["status"], 0), str(r.get("generated_at") or "")))


def build_snapshot_coverage(snapshot_root: Path, daily_root: Path) -> dict[str, Any]:
    snapshots = load_snapshots(snapshot_root)
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fixtures: dict[str, dict[str, Any]] = {}

    for fixture in daily_fixture_records(daily_root):
        keys = fixture["keys"] or {fixture["fixture_id"]}
        canonical = sorted(keys)[0]
        fixtures[canonical] = fixture
        for key in keys:
            fixtures.setdefault(key, fixture)

    for record in snapshots:
        keys = record["keys"] or {record["fixture_id"]}
        canonical = sorted(keys)[0]
        fixtures.setdefault(canonical, record)
        for key in keys:
            by_key[key].append(record)
            fixtures.setdefault(key, record)

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for key, fixture in sorted(fixtures.items()):
        if key in seen:
            continue
        keys = fixture.get("keys") or {key}
        related = []
        for candidate in keys:
            related.extend(by_key.get(candidate, []))
            seen.add(candidate)
        unique_related = {r["path"]: r for r in related}.values()
        stages: dict[str, str] = {stage: "missing" for stage in VALID_STAGES}
        selected: dict[str, dict[str, Any]] = {}
        reasons: list[str] = []
        for stage in VALID_STAGES:
            stage_records = [r for r in unique_related if r.get("stage") == stage]
            if not stage_records:
                continue
            if len(stage_records) > 1:
                reasons.append(f"duplicate_snapshots:{stage}:{len(stage_records)}")
            chosen = choose_stage_record(stage_records)
            selected[stage] = chosen
            stages[stage] = chosen["status"]

        valid_records = [r for r in selected.values() if r["status"] == "valid"]
        best = next((stage for stage in BEST_STAGE_PRIORITY if stages[stage] == "valid"), "none")
        if any(r["schema_version"] == 2 for r in valid_records):
            scope = "external_verified"
            schema_version = 2
        elif valid_records:
            scope = "external_legacy_unverified"
            schema_version = 1
        else:
            scope = "unavailable"
            schema_version = max([r.get("schema_version") or 0 for r in selected.values()], default=None)
        coverage_status = "complete" if all(stages[s] == "valid" for s in VALID_STAGES) else ("partial" if valid_records else "missing")
        rows.append({
            "fixture_id": str(fixture.get("fixture_id") or primary_fixture_id(fixture.get("fixture", fixture))),
            "home_team": fixture.get("home_team") or fixture.get("home"),
            "away_team": fixture.get("away_team") or fixture.get("away"),
            "kickoff_at": fixture.get("kickoff_at") or kickoff_from_fixture(fixture.get("fixture", fixture)),
            "snapshot_stages": stages,
            "best_available_stage": best,
            "schema_version": schema_version,
            "validation_scope": scope,
            "coverage_status": coverage_status,
            "reasons": reasons,
        })

    counts = defaultdict(int)
    for row in rows:
        counts[row["coverage_status"]] += 1
    return {
        "schema_version": "snapshot_coverage_v1",
        "generated_at": utc_now(),
        "summary": {
            "fixture_count": len(rows),
            "complete": counts["complete"],
            "partial": counts["partial"],
            "missing": counts["missing"],
            "external_verified": sum(1 for r in rows if r["validation_scope"] == "external_verified"),
            "external_legacy_unverified": sum(1 for r in rows if r["validation_scope"] == "external_legacy_unverified"),
            "missing_snapshot": sum(1 for r in rows if r["coverage_status"] == "missing"),
        },
        "fixtures": rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Snapshot Coverage Audit",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- fixture_count: {summary.get('fixture_count', 0)}",
        f"- complete: {summary.get('complete', 0)}",
        f"- partial: {summary.get('partial', 0)}",
        f"- missing: {summary.get('missing', 0)}",
        f"- external_verified: {summary.get('external_verified', 0)}",
        f"- external_legacy_unverified: {summary.get('external_legacy_unverified', 0)}",
        "",
        "| Fixture | Stages | Best | Scope | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["fixtures"]:
        stages = ", ".join(f"{k}={v}" for k, v in row["snapshot_stages"].items())
        lines.append(
            f"| {row.get('home_team')} vs {row.get('away_team')} | {stages} | "
            f"{row['best_available_stage']} | {row['validation_scope']} | {row['coverage_status']} |"
        )
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], report_root: Path, run_id: str, pretty: bool) -> tuple[Path, Path]:
    report_root.mkdir(parents=True, exist_ok=True)
    json_path = report_root / f"snapshot_coverage_v1.{run_id}.json"
    md_path = report_root / f"snapshot_coverage_v1.{run_id}.md"
    if json_path.exists() or md_path.exists():
        raise FileExistsError(f"run_id already exists: {run_id}")
    report["run_id"] = run_id
    report["git"] = git_metadata()
    indent = 2 if pretty else None
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=indent, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-root", type=Path, default=DEFAULT_SNAPSHOT_ROOT)
    parser.add_argument("--daily-root", type=Path, default=DEFAULT_DAILY_ROOT)
    parser.add_argument("--report-root", type=Path, default=DEFAULT_REPORT_ROOT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id or default_run_id("snapshot_coverage")
    report = build_snapshot_coverage(args.snapshot_root, args.daily_root)
    report["inputs"] = {
        "snapshot_root": str(args.snapshot_root),
        "daily_root": str(args.daily_root),
        "hashes": input_hashes([args.snapshot_root, args.daily_root]),
    }
    json_path, md_path = write_report(report, args.report_root, run_id, args.pretty)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "summary": report["summary"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
