#!/usr/bin/env python3
"""Build Phase 2 historical replay split and audit files from local records."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from replay_splits import (
    assign_walk_forward_folds,
    build_audit_report,
    build_replay_splits,
    validate_split_integrity,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit local historical replay records and build research splits.")
    parser.add_argument("--normalized-dir", type=Path, default=Path("data/historical_replay/normalized"))
    parser.add_argument("--quarantined-dir", type=Path, default=Path("data/historical_replay/quarantined"))
    parser.add_argument("--reports-output", type=Path, default=Path("data/historical_replay/reports"))
    parser.add_argument("--manifest-output", type=Path, default=Path("data/historical_replay/manifests"))
    parser.add_argument("--run-id", help="Stable audit run id. Defaults to YYYYMMDDTHHMMSSZ.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing files for the same run id.")
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args(argv)


def load_replay_records(paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    records: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for root in paths:
        if not root.exists():
            continue
        for path in sorted(root.glob("*.json")):
            if path.name.startswith("historical_replay_"):
                continue
            hashes[str(path.resolve())] = sha256_file(path)
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                payload.setdefault("_source_path", str(path.resolve()))
                records.append(payload)
    return records, hashes


def audit_dataset(args: argparse.Namespace) -> dict[str, Any]:
    records, input_hashes = load_replay_records([args.normalized_dir, args.quarantined_dir])
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created_at = datetime.now(timezone.utc).isoformat()
    split_config: dict[str, Any] = {}
    split_manifest = build_replay_splits(records, split_config)
    audit_meta = {
        "run_id": run_id,
        "created_at": created_at,
        "script_version": "phase2.1",
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "input_file_hashes": input_hashes,
        "split_config": split_config,
        "candidate_pool_fingerprint_sha256": candidate_pool_fingerprint(split_manifest),
    }
    split_manifest.update(audit_meta)
    split_manifest["generated_at"] = created_at
    split_manifest["integrity_errors"] = validate_split_integrity(split_manifest, records)

    walk_forward = {
        "schema_version": 1,
        **audit_meta,
        "generated_at": created_at,
        "fold_policy": {
            "evaluation_order": "kickoff_at_ascending",
            "training_rule": "train.kickoff_at < evaluation.kickoff_at",
            "model_execution": "disabled",
        },
        "folds": assign_walk_forward_folds(records, {}),
    }
    audit_report = build_audit_report(records, split_manifest, walk_forward["folds"])
    audit_report.update(audit_meta)
    audit_report["generated_at"] = created_at
    audit_report["input_dirs"] = {
        "normalized": str(args.normalized_dir.resolve()),
        "quarantined": str(args.quarantined_dir.resolve()),
    }
    audit_report["integrity_errors"] = split_manifest["integrity_errors"]

    args.reports_output.mkdir(parents=True, exist_ok=True)
    args.manifest_output.mkdir(parents=True, exist_ok=True)
    split_path = args.manifest_output / f"historical_replay_split_manifest_v1.{run_id}.json"
    fold_path = args.manifest_output / f"historical_replay_walk_forward_v1.{run_id}.json"
    audit_path = args.reports_output / f"historical_replay_audit_report_v1.{run_id}.json"
    write_json(split_path, split_manifest, pretty=args.pretty, overwrite=args.overwrite)
    write_json(fold_path, walk_forward, pretty=args.pretty, overwrite=args.overwrite)
    write_json(audit_path, audit_report, pretty=args.pretty, overwrite=args.overwrite)
    return {
        "run_id": run_id,
        "split_manifest_path": str(split_path.resolve()),
        "walk_forward_path": str(fold_path.resolve()),
        "audit_report_path": str(audit_path.resolve()),
        "audit_report": audit_report,
    }


def write_json(path: Path, payload: dict[str, Any], *, pretty: bool, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise SystemExit(f"Refusing to overwrite existing audit artifact: {path}")
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None, sort_keys=True),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_pool_fingerprint(split_manifest: dict[str, Any]) -> str:
    records = [
        item["record_id"]
        for name in ("historical_train", "historical_validation", "historical_holdout")
        for item in split_manifest.get("splits", {}).get(name, [])
    ]
    payload = json.dumps(sorted(records), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    args = parse_args(argv)
    result = audit_dataset(args)
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True))
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
