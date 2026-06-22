"""Trusted-source news verification and shadow-only event audit.

The module deliberately does not change predictor inputs. It classifies source
names supplied by the RSS feed, groups near-identical reports into events and
produces bounded numerical candidates for offline/shadow evaluation only.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable


DEFAULT_POLICY_FILE = Path(__file__).resolve().parents[1] / "configs" / "trusted_news_sources.json"
HIGH_IMPACT_TYPES = {"injury", "rotation"}
_STOPWORDS = {
    "about", "after", "ahead", "against", "amid", "before", "football", "from",
    "latest", "lineup", "match", "news", "official", "preview", "report", "says",
    "squad", "team", "that", "their", "this", "with", "world", "cup", "star",
}


def _normalize(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def load_policy(path: str | Path | None = None) -> dict:
    policy_path = Path(path) if path else DEFAULT_POLICY_FILE
    data = json.loads(policy_path.read_text(encoding="utf-8"))
    return {
        "version": int(data.get("version", 1)),
        "stale_hours": float(data.get("stale_hours", 72)),
        "official": [str(item) for item in data.get("official", [])],
        "mainstream": [str(item) for item in data.get("mainstream", [])],
        "path": str(policy_path.resolve()),
    }


def classify_source(source: object, policy: dict | None = None) -> dict:
    policy = policy or load_policy()
    normalized = _normalize(source)
    for tier in ("official", "mainstream"):
        for pattern in policy.get(tier, []):
            normalized_pattern = _normalize(pattern)
            if not normalized_pattern:
                continue
            matched = normalized == normalized_pattern
            if len(normalized_pattern) > 3:
                matched = matched or normalized_pattern in normalized
            if matched:
                return {
                    "source_tier": tier,
                    "source_trust_reason": f"matched_{tier}_pattern:{pattern}",
                    "source_pattern": pattern,
                }
    official_suffixes = (
        " football association",
        " football federation",
        " soccer federation",
        " national team official",
    )
    if any(normalized.endswith(suffix) for suffix in official_suffixes):
        return {
            "source_tier": "official",
            "source_trust_reason": "matched_official_organization_name",
            "source_pattern": "official_organization_suffix",
        }
    return {
        "source_tier": "unknown",
        "source_trust_reason": "no_trusted_source_pattern_match",
        "source_pattern": None,
    }


def prioritize_articles(articles: Iterable[object], policy: dict | None = None) -> list[object]:
    """Put official/mainstream and newer reports before unknown sources."""
    policy = policy or load_policy()
    tier_rank = {"official": 0, "mainstream": 1, "unknown": 2}

    def sort_key(article: object) -> tuple[int, float]:
        tier = classify_source(getattr(article, "source", ""), policy)["source_tier"]
        published = _parse_published(getattr(article, "published", None))
        timestamp = published.timestamp() if published is not None else 0.0
        return tier_rank.get(tier, 2), -timestamp

    return sorted(articles, key=sort_key)


def _parse_published(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _event_type(evidence: dict) -> str:
    labels = [str(label).lower() for label in evidence.get("labels") or []]
    for event_type in ("injury", "rotation", "lineup"):
        if event_type in labels:
            return event_type
    return "preview"


def _title_tokens(title: object, team: str) -> set[str]:
    ignored = _STOPWORDS | set(_normalize(team).split())
    return {
        token for token in _normalize(title).split()
        if len(token) >= 4 and token not in ignored
    }


def _same_event(left: dict, right: dict, team: str) -> bool:
    if left["event_type"] != right["event_type"]:
        return False
    left_title = _normalize(left["title"])
    right_title = _normalize(right["title"])
    if left_title == right_title:
        return True
    left_tokens = _title_tokens(left["title"], team)
    right_tokens = _title_tokens(right["title"], team)
    if not left_tokens or not right_tokens:
        return False
    overlap = left_tokens & right_tokens
    union = left_tokens | right_tokens
    return len(overlap) >= 2 and len(overlap) / len(union) >= 0.4


def annotate_evidence(evidence: Iterable[dict], policy: dict | None = None) -> list[dict]:
    policy = policy or load_policy()
    rows = []
    for item in evidence:
        row = dict(item)
        row.update(classify_source(row.get("source"), policy))
        rows.append(row)
    return rows


def build_team_events(
    team: str,
    evidence: Iterable[dict],
    *,
    policy: dict | None = None,
    now: datetime | None = None,
) -> list[dict]:
    policy = policy or load_policy()
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    stale_before = now - timedelta(hours=float(policy.get("stale_hours", 72)))
    prepared = []
    for raw in annotate_evidence(evidence, policy):
        published = _parse_published(raw.get("published"))
        prepared.append({
            **raw,
            "event_type": _event_type(raw),
            "stale": published is None or published < stale_before or published > now + timedelta(hours=2),
            "_published": published,
            "title": str(raw.get("title") or "Untitled report"),
        })

    groups: list[list[dict]] = []
    for row in prepared:
        target = next((group for group in groups if _same_event(group[0], row, team)), None)
        if target is None:
            groups.append([row])
        else:
            target.append(row)

    events = []
    for group in groups:
        fresh = [row for row in group if not row["stale"]]
        fresh_official = {_normalize(row.get("source")) for row in fresh if row["source_tier"] == "official"}
        fresh_mainstream = {_normalize(row.get("source")) for row in fresh if row["source_tier"] == "mainstream"}
        if fresh_official:
            verification = "confirmed"
        elif len(fresh_mainstream) >= 2:
            verification = "confirmed"
        elif len(fresh_mainstream) == 1:
            verification = "probable"
        elif not fresh:
            verification = "stale"
        else:
            verification = "unverified"
        published_values = sorted(row["_published"] for row in group if row["_published"] is not None)
        tiers = {row["source_tier"] for row in group}
        source_tier = "official" if "official" in tiers else "mainstream" if "mainstream" in tiers else "unknown"
        source_names = sorted({str(row.get("source") or "unknown") for row in group})
        trusted_fresh_sources = {
            _normalize(row.get("source"))
            for row in fresh
            if row["source_tier"] in {"official", "mainstream"}
        }
        event_seed = f"{team}|{group[0]['event_type']}|{_normalize(group[0]['title'])}"
        events.append({
            "event_id": hashlib.sha256(event_seed.encode("utf-8")).hexdigest()[:16],
            "team": team,
            "event_type": group[0]["event_type"],
            "verification_status": verification,
            "source_tier": source_tier,
            "sources": source_names,
            "independent_source_count": len(trusted_fresh_sources),
            "total_source_count": len({_normalize(source) for source in source_names}),
            "article_count": len(group),
            "first_published_at": published_values[0].isoformat() if published_values else None,
            "last_published_at": published_values[-1].isoformat() if published_values else None,
            "stale": not bool(fresh),
            "title": group[0]["title"],
            "summary": str(group[0].get("summary") or ""),
            "high_impact": group[0]["event_type"] in HIGH_IMPACT_TYPES,
            "applied_to_model": False,
        })
    return events


def _shadow_candidate(events: Iterable[dict]) -> dict:
    elo_delta = 0.0
    xg_delta = 0.0
    included = []
    for event in events:
        if not event.get("high_impact") or event.get("verification_status") not in {"confirmed", "probable"}:
            continue
        weight = 1.0 if event["verification_status"] == "confirmed" else 0.5
        base_elo, base_xg = (-3.0, -0.02) if event["event_type"] == "injury" else (-2.0, -0.015)
        elo_delta += base_elo * weight
        xg_delta += base_xg * weight
        included.append(event["event_id"])
    return {
        "elo_delta": round(max(-20.0, elo_delta), 2),
        "xg_delta": round(max(-0.12, xg_delta), 3),
        "event_ids": included,
        "applied_to_model": False,
        "model_weight": 0.0,
        "policy": "unique confirmed/probable trusted events with conservative caps",
    }


def build_audit(
    home: str,
    away: str,
    home_evidence: Iterable[dict],
    away_evidence: Iterable[dict],
    *,
    policy: dict | None = None,
    now: datetime | None = None,
) -> dict:
    policy = policy or load_policy()
    home_events = build_team_events(home, home_evidence, policy=policy, now=now)
    away_events = build_team_events(away, away_evidence, policy=policy, now=now)
    events = home_events + away_events
    verification_counts = Counter(event["verification_status"] for event in events)
    tier_counts = Counter(event["source_tier"] for event in events)
    confirmed_high = sum(event["high_impact"] and event["verification_status"] == "confirmed" for event in events)
    probable_high = sum(event["high_impact"] and event["verification_status"] == "probable" for event in events)
    return {
        "status": "available" if events else "no_events",
        "policy_version": policy["version"],
        "policy_file": policy["path"],
        "stale_hours": policy["stale_hours"],
        "applied_to_model": False,
        "model_weight": 0.0,
        "counts": {
            "events": len(events),
            "by_verification_status": dict(verification_counts),
            "by_source_tier": dict(tier_counts),
            "confirmed_high_impact": confirmed_high,
            "probable_high_impact": probable_high,
        },
        "home": {"team": home, "events": home_events, "numeric_shadow": _shadow_candidate(home_events)},
        "away": {"team": away, "events": away_events, "numeric_shadow": _shadow_candidate(away_events)},
        "events": events,
    }


def enrich_context(context: dict, home: str, away: str, *, now: datetime | None = None) -> dict:
    policy = load_policy()
    context.setdefault("home", {})["evidence"] = annotate_evidence(context.get("home", {}).get("evidence") or [], policy)
    context.setdefault("away", {})["evidence"] = annotate_evidence(context.get("away", {}).get("evidence") or [], policy)
    context["all_evidence"] = annotate_evidence(context.get("all_evidence") or [], policy)
    context.setdefault("match", {})["trusted_news"] = build_audit(
        home,
        away,
        context["home"]["evidence"],
        context["away"]["evidence"],
        policy=policy,
        now=now,
    )
    return context
