#!/usr/bin/env python3
"""Validate a football prediction context JSON file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import worldcup_predictor as predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a football prediction context JSON file.")
    parser.add_argument("context_file", help="Path to context JSON")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print validation result")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    path = Path(args.context_file)
    context = json.loads(path.read_text(encoding="utf-8-sig"))
    predictor.validate_context(context)
    result = {"valid": True, "context_file": str(path)}
    print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
