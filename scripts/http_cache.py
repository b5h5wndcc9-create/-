"""Shared HTTP, request-header, and file-cache helpers."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Collection, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PREDICTOR_HEADERS = {"User-Agent": "worldcup-predictor/0.1"}
BACKTEST_HEADERS = {"User-Agent": "worldcup-predictor-backtest/0.2"}
NEWS_HEADERS = {"User-Agent": "worldcup-news-context/0.1"}
ASYNC_NEWS_HEADERS = {"User-Agent": "worldcup-news-context-v3/0.1"}
FOTMOB_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
XHS_MOBILE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 Mobile/15E148 MicroMessenger"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def merge_headers(
    base: Mapping[str, str] | None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    merged = dict(base or {})
    merged.update(extra or {})
    return merged


def api_football_headers(api_key: str) -> dict[str, str]:
    return merge_headers(PREDICTOR_HEADERS, {"x-apisports-key": api_key})


def request_text(
    url: str,
    *,
    headers: Mapping[str, str] | None,
    timeout: float,
    encoding: str = "utf-8",
    errors: str = "strict",
) -> str:
    request = Request(url, headers=dict(headers or {}))
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode(encoding, errors=errors)


def request_json(
    url: str,
    *,
    headers: Mapping[str, str] | None,
    timeout: float,
) -> Any:
    return json.loads(request_text(url, headers=headers, timeout=timeout))


def read_text_cache(cache_path: Path, max_age_seconds: float) -> str | None:
    if cache_path.exists() and time.time() - cache_path.stat().st_mtime < max_age_seconds:
        return cache_path.read_text(encoding="utf-8")
    return None


def write_text_cache(cache_path: Path, data: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(data, encoding="utf-8")


def fetch_cached_text(
    url: str,
    cache_path: Path,
    *,
    max_age_seconds: float,
    headers: Mapping[str, str] | None,
    timeout: float,
    errors: str = "strict",
    stale_if_error: bool = False,
) -> str:
    cached = read_text_cache(cache_path, max_age_seconds)
    if cached is not None:
        return cached

    try:
        data = request_text(url, headers=headers, timeout=timeout, errors=errors)
    except Exception:
        if stale_if_error and cache_path.exists():
            print(f"Warning: live fetch failed for {url}; using stale cache {cache_path}", file=sys.stderr)
            return cache_path.read_text(encoding="utf-8")
        raise
    write_text_cache(cache_path, data)
    return data


def fetch_cached_json(
    url: str,
    cache_path: Path,
    *,
    max_age_seconds: float,
    headers: Mapping[str, str] | None,
    timeout: float,
    stale_if_error: bool = False,
    retries: int = 0,
    retry_http_statuses: Collection[int] = (),
    backoff_base_seconds: float = 0.5,
    before_request: Callable[[], None] | None = None,
) -> Any:
    cached = read_text_cache(cache_path, max_age_seconds)
    if cached is not None:
        return json.loads(cached)

    try:
        attempt = 0
        while True:
            try:
                if before_request is not None:
                    before_request()
                data = request_json(url, headers=headers, timeout=timeout)
                break
            except HTTPError as exc:
                if attempt >= retries or exc.code not in retry_http_statuses:
                    raise
                exponential_delay = backoff_base_seconds * (2**attempt)
                retry_after = _retry_after_seconds(exc)
                delay = max(exponential_delay, retry_after or 0.0)
                print(
                    f"Warning: HTTP {exc.code} for {url}; retrying in {delay:.1f}s "
                    f"({attempt + 1}/{retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                attempt += 1
            except (TimeoutError, URLError) as exc:
                if attempt >= retries:
                    raise
                delay = backoff_base_seconds * (2**attempt)
                print(
                    f"Warning: {type(exc).__name__} for {url}; retrying in {delay:.1f}s "
                    f"({attempt + 1}/{retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                attempt += 1
    except Exception:
        if stale_if_error and cache_path.exists():
            print(f"Warning: live fetch failed for {url}; using stale cache {cache_path}", file=sys.stderr)
            return json.loads(cache_path.read_text(encoding="utf-8"))
        raise
    write_text_cache(cache_path, json.dumps(data, ensure_ascii=False))
    return data


def _retry_after_seconds(error: HTTPError) -> float | None:
    value = error.headers.get("Retry-After") if error.headers is not None else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None
