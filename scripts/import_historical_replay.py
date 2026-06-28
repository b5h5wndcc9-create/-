#!/usr/bin/env python3
"""Import local JSON/JSONL historical replay records.

This CLI is intentionally local-file only.  It does not import or call the
production predictor, tuner, or snapshot writer.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from historical_replay_contracts import normalize_replay_record, sha256_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import local historical replay JSON/JSONL records.")
    parser.add_argument("--input", required=True, type=Path, help="Local JSON or JSONL file.")
    parser.add_argument("--source-namespace", required=True, help="Namespace for provider-local fixture ids.")
    parser.add_argument("--output", default="data/historical_replay/normalized", type=Path)
    parser.add_argument("--quarantine-output", default="data/historical_replay/quarantined", type=Path)
    parser.add_argument("--manifest-output", default="data/historical_replay/manifests", type=Path)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args(argv)


def load_local_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        raise SystemExit(f"Input file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        records = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"JSONL line {line_no} must be an object")
            records.append(row)
        return records

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON: {exc}") from exc
    if isinstance(payload, dict):
        if isinstance(payload.get("records"), list):
            rows = payload["records"]
        else:
            rows = [payload]
    elif isinstance(payload, list):
        rows = payload
    else:
        raise SystemExit("Input JSON must be an object, an array, or an object with a records array")
    if not all(isinstance(row, dict) for row in rows):
        raise SystemExit("Every imported replay row must be a JSON object")
    return list(rows)


def import_records(args: argparse.Namespace) -> dict[str, Any]:
    input_path = args.input.resolve()
    raw_records = load_local_records(input_path)
    normalized_records = [
        normalize_replay_record(row, source_namespace=args.source_namespace)
        for row in raw_records
    ]

    seen: set[str] = set()
    duplicate_ids = sorted(
        {
            row["record_id"]
            for row in normalized_records
            if row["record_id"] in seen or seen.add(row["record_id"])
        }
    )
    if duplicate_ids:
        raise SystemExit(f"Duplicate source_namespace/source_fixture_id in input: {', '.join(duplicate_ids)}")

    args.output.mkdir(parents=True, exist_ok=True)
    args.quarantine_output.mkdir(parents=True, exist_ok=True)
    args.manifest_output.mkdir(parents=True, exist_ok=True)

    planned: list[tuple[Path, dict[str, Any], str]] = []
    for row in normalized_records:
        target_dir = args.quarantine_output if row["inclusion_status"] == "quarantined" else args.output
        target_path = target_dir / f"{row['record_fingerprint_sha256']}.json"
        if target_path.exists():
            raise SystemExit(f"Refusing to overwrite existing replay record: {target_path}")
        planned.append((target_path, row, target_dir.name))

    written = []
    for target_path, row, bucket in planned:
        write_json(target_path, row, pretty=args.pretty)
        written.append(
            {
                "record_id": row["record_id"],
                "record_fingerprint_sha256": row["record_fingerprint_sha256"],
                "source_namespace": row["source_namespace"],
                "source_fixture_id": row["source_fixture_id"],
                "tier": row["tier"],
                "replay_classification": row["replay_classification"],
                "validation_scope": row["validation_scope"],
                "inclusion_status": row["inclusion_status"],
                "quarantine_reasons": row["quarantine_reasons"],
                "bucket": bucket,
                "path": str(target_path.resolve()),
                "sha256": sha256_file(target_path),
            }
        )

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "source_namespace": args.source_namespace,
        "record_count": len(written),
        "included_count": sum(1 for row in written if row["inclusion_status"] == "included_probability"),
        "external_only_count": sum(1 for row in written if row["inclusion_status"] == "external_only"),
        "research_only_count": sum(1 for row in written if row["inclusion_status"] == "research_only"),
        "quarantined_count": sum(1 for row in written if row["inclusion_status"] == "quarantined"),
        "records": written,
    }
    manifest["manifest_payload_sha256"] = sha256_json(manifest)
    manifest_path = args.manifest_output / f"manifest_{args.source_namespace}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    if manifest_path.exists():
        raise SystemExit(f"Refusing to overwrite existing manifest: {manifest_path}")
    write_json(manifest_path, manifest, pretty=args.pretty)
    manifest["manifest_path"] = str(manifest_path.resolve())
    manifest["manifest_file_sha256"] = sha256_file(manifest_path)
    return manifest


def write_json(path: Path, payload: dict[str, Any], *, pretty: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None, sort_keys=True), encoding="utf-8")


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    result = import_records(args)
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True))
    return result


if __name__ == "__main__":
    main(sys.argv[1:])
