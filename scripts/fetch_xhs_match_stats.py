#!/usr/bin/env python3
"""Fetch Xiaohongshu match-detail team stats into a local shadow cache."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from xhs_player_data import _encoded_function, _run_openclaw, check_openclaw_health


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONTEXTS = (
    SCRIPT_DIR / "today_context.xhs_refresh_20260626.json",
    SCRIPT_DIR / "today_context.latest.json",
)
DEFAULT_OUT = SCRIPT_DIR / "xhs_match_stats.latest.json"
MATCH_URL = "https://www.xiaohongshu.com/worldcup26/match/{match_id}"
BODY_TEXT_FN = "() => ({url: location.href, title: document.title, text: document.body?.innerText || ''})"
METRIC_LABELS = {
    "控球率": "possession",
    "角球": "corners",
    "射门": "total_shots",
    "射正": "shots_on_goal",
    "越位": "offsides",
    "犯规": "fouls",
    "黄牌": "yellow_cards",
    "红牌": "red_cards",
    "点球": "penalties",
    "传球成功率": "pass_success",
}


class StatsHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None
        self.capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "span":
            return
        classes = str(dict(attrs).get("class") or "")
        if "xhs-match-stats-value--home" in classes:
            self.current = self.current or {}
            self.capture = "home"
        elif "xhs-match-stats-value--away" in classes:
            self.current = self.current or {}
            self.capture = "away"
        elif "xhs-match-stats-type-name" in classes:
            self.current = self.current or {}
            self.capture = "label"

    def handle_data(self, data: str) -> None:
        if self.current is not None and self.capture:
            self.current[self.capture] = (self.current.get(self.capture, "") + data).strip()

    def handle_endtag(self, tag: str) -> None:
        if tag != "span":
            return
        self.capture = None
        if self.current and {"home", "away", "label"} <= set(self.current):
            self.rows.append(self.current)
            self.current = None


def load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def choose_context(path: str | None) -> Path:
    if path:
        return Path(path)
    for candidate in DEFAULT_CONTEXTS:
        if candidate.exists():
            return candidate
    return DEFAULT_CONTEXTS[0]


def walk_dicts(value: object):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk_dicts(child)


def completed_fixtures(payload: dict) -> list[dict]:
    seen: set[int] = set()
    fixtures = []
    for row in walk_dicts(payload):
        match_id = row.get("xhs_match_id")
        if not match_id:
            continue
        try:
            match_id = int(match_id)
        except (TypeError, ValueError):
            continue
        if match_id in seen:
            continue
        status = str(row.get("status") or "")
        status_id = row.get("status_id")
        if status_id != 8 and status != "完场":
            continue
        home = str(row.get("home") or "").strip()
        away = str(row.get("away") or "").strip()
        if not home or not away:
            continue
        seen.add(match_id)
        fixtures.append(
            {
                "xhs_match_id": match_id,
                "fixture_id": row.get("fixture_id"),
                "date": row.get("date"),
                "kickoff": row.get("kickoff"),
                "home": home,
                "away": away,
                "status": status,
                "status_id": status_id,
            }
        )
    return sorted(fixtures, key=lambda item: (str(item.get("date") or ""), int(item["xhs_match_id"])))


def parse_value(raw: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", raw.replace(",", ""))
    if not match:
        return None
    return float(match.group(0))


def parse_stats_text(text: str) -> dict:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    try:
        start = lines.index("球队统计")
    except ValueError:
        start = 0
    home_stats: dict[str, float] = {}
    away_stats: dict[str, float] = {}
    for idx in range(start, len(lines)):
        field = METRIC_LABELS.get(lines[idx])
        if not field or idx == 0 or idx + 1 >= len(lines):
            continue
        home_value = parse_value(lines[idx - 1])
        away_value = parse_value(lines[idx + 1])
        if home_value is None or away_value is None:
            continue
        home_stats[field] = home_value
        away_stats[field] = away_value
    return {"home": home_stats, "away": away_stats}


def parse_stats_html(html: str) -> dict:
    parser = StatsHTMLParser()
    parser.feed(html)
    home_stats: dict[str, float] = {}
    away_stats: dict[str, float] = {}
    for row in parser.rows:
        field = METRIC_LABELS.get(row.get("label") or "")
        if not field:
            continue
        home_value = parse_value(row.get("home") or "")
        away_value = parse_value(row.get("away") or "")
        if home_value is None or away_value is None:
            continue
        home_stats[field] = home_value
        away_stats[field] = away_value
    return {"home": home_stats, "away": away_stats}


def ensure_browser(timeout_seconds: float) -> dict:
    health = check_openclaw_health(timeout_seconds=min(15.0, timeout_seconds))
    if health.get("status") != "healthy":
        raise RuntimeError(f"OpenClaw gateway unavailable: {health.get('error') or 'health check failed'}")
    if not health.get("browser_running") or not health.get("browser_ready"):
        started = _run_openclaw(["start"], timeout_seconds)
        health["browser_running"] = bool(started.get("running"))
        health["browser_ready"] = bool(started.get("cdpReady") and started.get("cdpHttp"))
    if not health.get("browser_ready"):
        raise RuntimeError("OpenClaw browser is not ready")
    return health


def fetch_one_http(match_id: int, timeout_seconds: float) -> dict:
    url = MATCH_URL.format(match_id=match_id)
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=timeout_seconds) as response:
        html = response.read().decode("utf-8", errors="replace")
    return {"url": url, "stats": parse_stats_html(html), "method": "http_html"}


def fetch_one_openclaw(match_id: int, timeout_seconds: float, wait_ms: int) -> dict:
    url = MATCH_URL.format(match_id=match_id)
    _run_openclaw(["navigate", url], timeout_seconds)
    if wait_ms > 0:
        _run_openclaw(["wait", "--time", str(wait_ms)], timeout_seconds)
    payload = _run_openclaw(["evaluate", "--fn", _encoded_function(BODY_TEXT_FN)], timeout_seconds)
    value = payload.get("result") or payload.get("value")
    page = value if isinstance(value, dict) else {}
    return {**page, "stats": parse_stats_text(str(page.get("text") or "")), "method": "openclaw"}


def fetch_one(match_id: int, timeout_seconds: float, wait_ms: int, method: str) -> dict:
    if method in {"auto", "http"}:
        try:
            page = fetch_one_http(match_id, timeout_seconds)
            if (page.get("stats") or {}).get("home") and (page.get("stats") or {}).get("away"):
                return page
            if method == "http":
                return page
        except Exception:
            if method == "http":
                raise
    return fetch_one_openclaw(match_id, timeout_seconds, wait_ms)


def needs_openclaw(method: str, fixtures: list[dict]) -> bool:
    return bool(fixtures) and method in {"auto", "openclaw"}


def existing_by_match_id(payload: dict) -> dict[int, dict]:
    result = {}
    for row in payload.get("matches") or []:
        try:
            result[int(row.get("xhs_match_id"))] = row
        except (TypeError, ValueError):
            continue
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache XHS match-detail team statistics.")
    parser.add_argument("--context-file")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--max-new", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--method", choices=("auto", "http", "openclaw"), default="auto")
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    parser.add_argument("--wait-ms", type=int, default=2500)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    context_path = choose_context(args.context_file)
    fixtures = completed_fixtures(load_json(context_path))
    out = Path(args.out)
    previous = load_json(out)
    cached = existing_by_match_id(previous)
    errors = list(previous.get("errors") or [])
    to_fetch = []
    for fixture in fixtures:
        old = cached.get(int(fixture["xhs_match_id"]))
        if not args.force and old and (old.get("stats") or {}).get("home") and (old.get("stats") or {}).get("away"):
            continue
        to_fetch.append(fixture)
    if args.max_new is not None:
        to_fetch = to_fetch[: max(0, args.max_new)]

    health = ensure_browser(args.timeout_seconds) if needs_openclaw(args.method, to_fetch) else {}
    for index, fixture in enumerate(to_fetch, 1):
        match_id = int(fixture["xhs_match_id"])
        try:
            page = fetch_one(match_id, args.timeout_seconds, args.wait_ms, args.method)
            stats = page.get("stats") or parse_stats_text(str(page.get("text") or ""))
            row = {
                **fixture,
                "url": page.get("url") or MATCH_URL.format(match_id=match_id),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "stats": stats,
                "source": f"xiaohongshu_match_detail_{page.get('method') or args.method}",
            }
            cached[match_id] = row
            print(f"[{index}/{len(to_fetch)}] cached {fixture['home']} vs {fixture['away']} ({match_id})")
        except Exception as exc:
            error = {
                "xhs_match_id": match_id,
                "home": fixture.get("home"),
                "away": fixture.get("away"),
                "error": f"{type(exc).__name__}: {exc}",
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            errors.append(error)
            print(f"[{index}/{len(to_fetch)}] failed {match_id}: {error['error']}", file=sys.stderr)

    matches = sorted(cached.values(), key=lambda item: (str(item.get("date") or ""), int(item.get("xhs_match_id") or 0)))
    result = {
        "schema_version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": "xiaohongshu_match_detail_openclaw",
        "context_file": str(context_path),
        "openclaw_health": health,
        "summary": {
            "context_completed_fixtures": len(fixtures),
            "cached_matches": len(matches),
            "with_stats": sum(1 for item in matches if (item.get("stats") or {}).get("home") and (item.get("stats") or {}).get("away")),
            "new_attempted": len(to_fetch),
            "errors": len(errors),
        },
        "matches": matches,
        "errors": errors[-50:],
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
