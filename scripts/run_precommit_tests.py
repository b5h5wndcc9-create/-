#!/usr/bin/env python3
"""Pre-commit test runner: reads staged files, runs targeted + full tests when required.

Trigger conditions for FULL test suite (pytest -q):
  1. Production model files (football_model_core, worldcup_predictor, prediction_contract,
     football_context_signals)
  2. Snapshot files (prediction_snapshots, backtest_production_snapshots)
  3. Postmatch (api_football_postmatch, api_football_workflow_service)
  4. Production backtest (backtest_predictor)
  5. Model configs (configs/model_params_*.json)
  6. Any unmapped Python (.py) or JSON config file
  7. Deleted or renamed files

Docs-only changes (docs/**, README.md, *.md) skip tests entirely.

Usage:
  python scripts/run_precommit_tests.py                    # reads staged files from git
  python scripts/run_precommit_tests.py --dry-run --files scripts/worldcup_predictor.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / ".claude" / "scripts" / "run_targeted_tests.py"

# ══════════════════════════════════════════════════════════════════════════════
#  Files that ALWAYS trigger full test suite
# ══════════════════════════════════════════════════════════════════════════════

FULL_TRIGGER_PREFIXES: tuple[str, ...] = (
    "scripts/football_model_core.py",
    "scripts/worldcup_predictor.py",
    "scripts/prediction_contract.py",
    "scripts/football_context_signals.py",
    "scripts/prediction_snapshots.py",
    "scripts/backtest_production_snapshots.py",
    "scripts/api_football_postmatch.py",
    "scripts/api_football_workflow_service.py",
    "scripts/backtest_predictor.py",
    "configs/model_params_",
)

FULL_PYTEST_CMD = [".venv-deepseek-gateway\\Scripts\\python.exe", "-m", "pytest", "-q"]


def _normalise(rel: str) -> str:
    return rel.replace("\\", "/")


def get_staged_files() -> list[str]:
    """Return list of staged file paths from git diff --cached."""
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    if result.returncode != 0:
        print(f"git diff --cached failed: {result.stderr}", file=sys.stderr)
        sys.exit(1)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def get_deleted_or_renamed_files() -> list[str]:
    """Return list of deleted or renamed staged files."""
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=DR"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def is_docs_only(paths: list[str]) -> bool:
    """Return True if every path is a documentation change."""
    if not paths:
        return False
    for p in paths:
        p_norm = _normalise(p).lower()
        if not (p_norm.startswith("docs/")
                or p_norm == "readme.md"
                or p_norm.endswith(".md")):
            return False
    return True


def needs_full_tests(paths: list[str], unmapped_files: list[str], has_deleted: bool) -> bool:
    """Determine if full test suite is required."""
    if has_deleted:
        return True
    if unmapped_files:
        return True
    for p in paths:
        p_norm = _normalise(p)
        for trigger in FULL_TRIGGER_PREFIXES:
            if p_norm.startswith(trigger):
                return True
    return False


def file_sha256(filepath: str) -> str:
    """Return sha256 hex digest of a file, or 'deleted' if missing."""
    full = ROOT / filepath
    if not full.exists():
        return "deleted"
    return hashlib.sha256(full.read_bytes()).hexdigest()[:16]


def compute_input_hashes(paths: list[str]) -> dict[str, str]:
    """Return {filepath: sha256_prefix} for input fingerprinting."""
    return {p: file_sha256(p) for p in sorted(paths)}


def run_precommit(dry_run: bool = False, files: list[str] | None = None) -> dict:
    """Main pre-commit logic. Returns structured result dict."""
    venv_python = str(ROOT / ".venv-deepseek-gateway" / "Scripts" / "python.exe")

    # Collect staged files
    staged = files if files is not None else get_staged_files()
    deleted = get_deleted_or_renamed_files() if files is None else []
    has_deleted = len(deleted) > 0
    all_files = staged + deleted

    if not all_files:
        return {"status": "no_staged_files", "exit_code": 0}

    # Check docs-only
    if is_docs_only(all_files):
        pass  # output handled by main()
        return {
            "status": "skipped_docs_only",
            "exit_code": 0,
            "changed_files": all_files,
        }

    # Call targeted test runner (dry_run=False for actual execution)
    files_arg = ",".join(staged)
    runner_cmd = [
        venv_python, str(RUNNER),
        "--files", files_arg,
        "--json",
    ]
    if dry_run:
        runner_cmd.append("--dry-run")

    targeted_result = subprocess.run(
        runner_cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=300,
    )

    targeted_data: dict = {}
    try:
        targeted_data = json.loads(targeted_result.stdout)
    except json.JSONDecodeError:
        pass

    targeted_passed = targeted_result.returncode == 0

    # Determine if full tests are needed
    unmapped_files = targeted_data.get("unmapped_files", [])
    requires_full = needs_full_tests(staged, unmapped_files, has_deleted)

    full_result_data: dict = {"status": "not_run"}
    full_passed = True

    if requires_full:
        full_cmd = [str(ROOT / ".venv-deepseek-gateway" / "Scripts" / "python.exe"), "-m", "pytest", "-q"]
        if dry_run:
            full_result_data = {"status": "dry_run", "output": f"[dry-run] Would run: {' '.join(full_cmd)}"}
        else:
            full_run = subprocess.run(
                full_cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=600,
            )
            full_passed = full_run.returncode == 0
            full_result_data = {
                "status": "ok" if full_passed else "tests_failed",
                "exit_code": full_run.returncode,
                "output": full_run.stdout.strip()[-2000:]
                           if len(full_run.stdout.strip()) > 2000
                           else full_run.stdout.strip(),
            }

    # Compute input hashes
    hashes = compute_input_hashes(all_files)

    exit_code = 0 if (targeted_passed and full_passed) else 1

    summary = {
        "status": "ok" if exit_code == 0 else "tests_failed",
        "exit_code": exit_code,
        "changed_files": all_files,
        "deleted_or_renamed": deleted,
        "docs_only": is_docs_only(all_files),
        "targeted_tests": {
            "passed": targeted_passed,
            "details": targeted_data,
        },
        "full_tests_triggered": requires_full,
        "full_tests": full_result_data,
        "input_hashes": hashes,
    }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-commit test runner.")
    parser.add_argument("--dry-run", action="store_true", help="Do not execute tests")
    parser.add_argument("--files", default=None, help="Comma-separated file paths (bypasses git diff --cached)")
    parser.add_argument("--json", action="store_true", help="Output JSON only")
    args = parser.parse_args()

    files_list = None
    if args.files:
        files_list = [f.strip() for f in args.files.split(",") if f.strip()]

    result = run_precommit(dry_run=args.dry_run, files=files_list)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Status:     {result['status']}")
        print(f"Files:      {', '.join(result.get('changed_files', []))}")
        if result.get('deleted_or_renamed'):
            print(f"Deleted:    {', '.join(result['deleted_or_renamed'])}")
        print(f"Targeted:   {'PASS' if result['targeted_tests']['passed'] else 'FAIL'}")
        print(f"Full tests: {'triggered' if result['full_tests_triggered'] else 'not triggered'}")
        if result['full_tests_triggered']:
            print(f"Full:       {result['full_tests'].get('status', 'unknown')}")
        print(f"Exit:       {result['exit_code']}")

    sys.exit(result["exit_code"])


if __name__ == "__main__":
    main()
