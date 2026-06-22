#!/usr/bin/env python3
"""Collect auditable rolling team xG aggregates from an authorized public page."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_METADATA = SCRIPT_DIR / "worldcup_team_metadata.json"


class CollectionError(RuntimeError):
    """Raised when a source cannot produce trustworthy recent-xG rows."""


def normalize_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def parse_number(value: object, field: str) -> float:
    text = str(value or "").strip().replace(",", ".")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        raise CollectionError(f"{field} is not numeric: {text!r}")
    return float(match.group(0))


def parse_positive_int(value: object, field: str) -> int:
    number = parse_number(value, field)
    if number <= 0 or not number.is_integer():
        raise CollectionError(f"{field} must be a positive integer: {value!r}")
    return int(number)


def load_json_object(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise CollectionError(f"could not read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CollectionError(f"JSON root must be an object: {path}")
    return payload


def validate_config(config: dict) -> None:
    if config.get("authorized") is not True:
        raise CollectionError("config must set authorized=true after robots.txt/ToS review")
    source = str(config.get("source") or "").strip()
    if not source:
        raise CollectionError("config.source is required")
    selectors = config.get("selectors")
    required = ("rows", "team", "recent_xg_for", "recent_xg_against", "recent_xg_matches")
    if not isinstance(selectors, dict) or any(not str(selectors.get(key) or "").strip() for key in required):
        raise CollectionError(f"config.selectors must define: {', '.join(required)}")


def validate_url(config: dict) -> str:
    url = str(config.get("url") or "").strip()
    parsed = urlparse(url)
    allowed = {"https"} if not config.get("allow_http") else {"http", "https"}
    if parsed.scheme not in allowed or not parsed.netloc:
        raise CollectionError("config.url must be an authorized HTTPS URL")
    if parsed.username or parsed.password:
        raise CollectionError("credentials must not be embedded in config.url")
    return url


def fetch_page(config: dict, html_file: Path | None = None):
    try:
        from scrapling.fetchers import DynamicFetcher, Fetcher, StealthyFetcher
        from scrapling.parser import Selector
    except ImportError as exc:
        raise CollectionError("Scrapling is not installed; run pip install -r requirements.txt") from exc

    if html_file is not None:
        return Selector(html_file.read_bytes(), url=html_file.resolve().as_uri())

    url = validate_url(config)
    fetcher = str(config.get("fetcher") or "get").strip().lower()
    timeout_seconds = max(1.0, float(config.get("timeout_seconds", 30)))
    common = {"timeout": timeout_seconds}
    if fetcher == "get":
        return Fetcher.get(url, **common)
    browser_common = {
        "headless": True,
        "network_idle": bool(config.get("network_idle", True)),
        "timeout": int(timeout_seconds * 1000),
    }
    if fetcher == "dynamic":
        return DynamicFetcher.fetch(url, **browser_common)
    if fetcher == "stealthy":
        if config.get("allow_stealthy") is not True:
            raise CollectionError("stealthy fetch requires allow_stealthy=true in the reviewed config")
        return StealthyFetcher.fetch(url, **browser_common)
    raise CollectionError("config.fetcher must be get, dynamic, or stealthy")


def selected_text(node, selector: str) -> str:
    matches = node.css(selector)
    if not matches:
        return ""
    first = matches[0]
    if isinstance(first, str):
        return first.strip()
    return str(first.get_all_text(separator=" ", strip=True)).strip()


def load_team_index(path: Path = DEFAULT_METADATA, overrides: dict | None = None) -> dict[str, dict]:
    payload = load_json_object(path)
    index: dict[str, dict] = {}
    for row in payload.get("teams", []):
        if not isinstance(row, dict):
            continue
        values = [
            row.get("code"),
            row.get("english_name"),
            row.get("chinese_name"),
            row.get("news_search_name"),
            *(row.get("aliases") or []),
        ]
        for value in values:
            key = normalize_name(value)
            if key:
                index[key] = row
    for canonical, aliases in (overrides or {}).items():
        base = index.get(normalize_name(canonical), {"english_name": canonical, "aliases": []})
        for value in [canonical, *(aliases if isinstance(aliases, list) else [])]:
            key = normalize_name(value)
            if key:
                index[key] = base
    return index


def extract_rows(page, config: dict, metadata_path: Path = DEFAULT_METADATA) -> tuple[dict, dict]:
    selectors = config["selectors"]
    rows = page.css(str(selectors["rows"]))
    if not rows:
        raise CollectionError(f"row selector matched nothing: {selectors['rows']!r}")

    index = load_team_index(metadata_path, config.get("team_aliases"))
    allowed_codes = {str(code).strip().upper() for code in config.get("team_codes", []) if str(code).strip()}
    teams: dict[str, dict] = {}
    rejected: list[dict] = []

    for position, row in enumerate(rows, start=1):
        raw_team = selected_text(row, str(selectors["team"]))
        if not raw_team:
            rejected.append({"row": position, "reason": "team_missing"})
            continue
        metadata = index.get(normalize_name(raw_team))
        if not metadata:
            rejected.append({"row": position, "team": raw_team, "reason": "team_alias_unresolved"})
            continue
        code = str(metadata.get("code") or "").upper()
        if allowed_codes and code not in allowed_codes:
            continue
        try:
            xg_for = parse_number(selected_text(row, str(selectors["recent_xg_for"])), "recent_xg_for")
            xg_against = parse_number(
                selected_text(row, str(selectors["recent_xg_against"])), "recent_xg_against"
            )
            matches = parse_positive_int(
                selected_text(row, str(selectors["recent_xg_matches"])), "recent_xg_matches"
            )
            if not (0 <= xg_for <= 10 and 0 <= xg_against <= 10):
                raise CollectionError("xG values must be between 0 and 10")
        except CollectionError as exc:
            rejected.append({"row": position, "team": raw_team, "reason": str(exc)})
            continue

        key = str(metadata.get("english_name") or raw_team)
        if key in teams:
            raise CollectionError(f"duplicate resolved team row: {key}")
        source_url = str(config.get("url") or "offline-fixture")
        teams[key] = {
            "english_name": metadata.get("english_name") or raw_team,
            "code": code,
            "aliases": list(dict.fromkeys([raw_team, *(metadata.get("aliases") or [])])),
            "recent_xg_for": round(xg_for, 4),
            "recent_xg_against": round(xg_against, 4),
            "recent_xg_matches": matches,
            "recent_xg_source": f"scrapling:{config['source']}:{source_url}",
        }

    if not teams:
        raise CollectionError("source produced no valid, metadata-resolved team rows")
    return teams, {"rows_seen": len(rows), "rows_loaded": len(teams), "rows_rejected": rejected}


def collect(
    config_path: Path,
    output_path: Path,
    *,
    html_file: Path | None = None,
    metadata_path: Path = DEFAULT_METADATA,
) -> dict:
    config = load_json_object(config_path)
    validate_config(config)
    page = fetch_page(config, html_file=html_file)
    teams, audit = extract_rows(page, config, metadata_path=metadata_path)
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = {
        "status": "loaded",
        "generated_at": generated_at,
        "source": config["source"],
        "source_url": config.get("url"),
        "fetcher": "offline_html" if html_file else config.get("fetcher", "get"),
        "audit": audit,
        "teams": teams,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=SCRIPT_DIR / "recent_xg.scrapling.json")
    parser.add_argument("--html-file", type=Path, help="Parse a saved authorized page instead of making a request")
    parser.add_argument("--metadata-file", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        payload = collect(
            args.config,
            args.output,
            html_file=args.html_file,
            metadata_path=args.metadata_file,
        )
    except CollectionError as exc:
        raise SystemExit(f"Scrapling xG collection failed: {exc}") from exc
    summary: dict[str, Any] = {
        "status": payload["status"],
        "output": str(args.output.resolve()),
        "teams": len(payload["teams"]),
        "audit": payload["audit"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
