#!/usr/bin/env python3
"""Trusted-news audit pipeline: source-tier classification, deduplication,
and event extraction. Shadow-only; never applied to model probabilities.

Operates on already-collected all_evidence from either football_news_context
(football_news_context.py) or the async collector (football_news_context_v3_async.py).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "configs" / "trusted_news_sources.json"

# Event types ordered by priority (first match wins)
EVENT_TYPE_PRIORITY = ("injury", "suspension", "absence", "lineup", "rotation", "preview")

# Title prefixes to strip during normalization
TITLE_PREFIX_RE = re.compile(
    r"^(?:BREAKING\s*[:\\-]\s*|"
    r"BREAKING(?:\s+NEWS)?\s*[:\\-]\s*|"
    r"BREAKING\s*:\s*|"
    r"JUST\s+IN\s*[:\\-]\s*|"
    r"UPDATE\s*[:\\-]\s*|"
    r"URGENT\s*[:\\-]\s*)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_source_policy(path: Path | None = None) -> dict[str, Any]:
    """Load the source-trust tier policy from JSON config."""
    policy_path = Path(path) if path else DEFAULT_POLICY_PATH
    if not policy_path.exists():
        raise FileNotFoundError(f"Source trust policy not found: {policy_path}")
    return json.loads(policy_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Source classification
# ---------------------------------------------------------------------------

def normalize_source_name(name: str) -> str:
    """Normalize a source name: lowercase, strip, collapse internal whitespace."""
    return " ".join(str(name or "").strip().lower().split())


def classify_source_tier(
    source_name: str,
    policy: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Classify a source string into ("official", reason), ("mainstream", reason), or ("unknown", reason).

    Uses case-insensitive substring matching against tier patterns in order:
    official first, then mainstream, fallback to unknown.
    """
    if not source_name or not source_name.strip():
        return ("unknown", "empty_or_missing_source_name")

    policy = policy or load_source_policy()
    normalized = normalize_source_name(source_name)

    tiers = policy.get("tiers") or {}
    for tier_name in ("official", "mainstream"):
        tier_cfg = tiers.get(tier_name) or {}
        for pattern in tier_cfg.get("patterns") or []:
            if normalize_source_name(pattern) in normalized:
                return (tier_name, f"matched_{tier_name}_pattern_{normalize_source_name(pattern)}")

    return ("unknown", "no_tier_pattern_matched")


# ---------------------------------------------------------------------------
# Title / event normalization
# ---------------------------------------------------------------------------

def normalize_event_title(title: str) -> str:
    """Normalize an article title for deterministic deduplication.

    - Strips common news prefixes (Breaking:, BREAKING NEWS:, etc.)
    - Lowercases and collapses whitespace
    - Removes excessive punctuation that doesn't affect meaning
    """
    cleaned = str(title or "").strip()
    cleaned = TITLE_PREFIX_RE.sub("", cleaned).strip()
    cleaned = cleaned.lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Remove trailing source annotations like " - ESPN" or " | BBC Sport"
    cleaned = re.sub(r"\s*[\\|\-]\s*$", "", cleaned)
    return cleaned.strip()


def event_id_from_title(normalized_title: str, team: str) -> str:
    """Generate a deterministic event_id from normalized title and team name."""
    seed = f"{normalized_title}|{team.strip().lower()}"
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------

def is_article_stale(
    published: str | None,
    threshold_hours: float,
    now: datetime | None = None,
) -> bool:
    """Return True if the article is older than threshold_hours relative to now."""
    if not published:
        return True  # no publish date = treat as stale (unverifiable)
    now = now or datetime.now(timezone.utc)
    try:
        pub_dt = datetime.fromisoformat(str(published))
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=timezone.utc)
        age_hours = (now - pub_dt).total_seconds() / 3600.0
        return age_hours > threshold_hours
    except (ValueError, TypeError):
        return True  # unparseable date = treat as stale


# ---------------------------------------------------------------------------
# Event type classification
# ---------------------------------------------------------------------------

def classify_event_type(labels: list[str]) -> str:
    """Determine primary event type from labels list.

    Priority: injury > suspension > absence > lineup > rotation > preview.
    """
    if not labels:
        return "preview"
    label_set = {str(label).strip().lower() for label in labels}
    for event_type in EVENT_TYPE_PRIORITY:
        if event_type in label_set:
            return event_type
    return "preview"


def is_high_impact_event(event_type: str, policy: dict[str, Any] | None = None) -> bool:
    """Check if event_type is in the high_impact_event_types from policy."""
    policy = policy or load_source_policy()
    high_impact = policy.get("high_impact_event_types") or []
    return str(event_type).strip().lower() in {str(t).strip().lower() for t in high_impact}


# ---------------------------------------------------------------------------
# Verification status
# ---------------------------------------------------------------------------

def compute_verification_status(
    unique_source_tiers: list[str],
    is_stale_event: bool,
) -> str:
    """Compute verification_status from aggregated unique source tiers.

    Rules:
    - official in tiers (non-stale) -> "confirmed"
    - >= 2 mainstream in tiers (non-stale) -> "confirmed"
    - 1 mainstream in tiers (non-stale) -> "probable"
    - otherwise -> "unverified"
    - stale events can never be "confirmed" (cap at "probable" if they
      would otherwise qualify)
    """
    tier_counts: dict[str, int] = {}
    for tier in unique_source_tiers:
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    official_count = tier_counts.get("official", 0)
    mainstream_count = tier_counts.get("mainstream", 0)

    # Determine base status ignoring staleness
    if official_count >= 1:
        base_status = "confirmed"
    elif mainstream_count >= 2:
        base_status = "confirmed"
    elif mainstream_count == 1:
        base_status = "probable"
    else:
        base_status = "unverified"

    # Stale downgrade: confirmed -> probable (never fully confirmed if stale)
    if is_stale_event and base_status == "confirmed":
        return "probable"

    return base_status


# ---------------------------------------------------------------------------
# Team matching
# ---------------------------------------------------------------------------

def team_hit_from_evidence(article: dict[str, Any], team: str) -> bool:
    """Check if article evidence mentions a given team."""
    text = " ".join([
        str(article.get("title") or ""),
        str(article.get("summary") or ""),
    ]).lower()
    return str(team).strip().lower() in text


# ---------------------------------------------------------------------------
# Core pipeline: build trusted events
# ---------------------------------------------------------------------------

def build_trusted_events(
    all_evidence: list[dict[str, Any]],
    home: str,
    away: str,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert all_evidence into a deduplicated trusted-news shadow audit block.

    Steps:
    1. Classify each article's source tier
    2. Determine team (home/away) from title+summary matching
    3. Normalize title, compute deterministic event_id
    4. Group by event_id; within a group, same source counts as ONE source
    5. Compute verification_status per event
    6. Build counts by source_tier and verification_status
    7. Build high_impact indicators list
    8. Return full shadow audit block

    The returned block follows the fotmob_xg_shadow pattern:
    applied_to_model=False, model_weight=0.0, mode="shadow".
    """
    policy = policy or load_source_policy()
    stale_hours = float(policy.get("stale_threshold_hours", 48))
    now = datetime.now(timezone.utc)

    # ---- Step 1-3: classify, team-match, normalize, assign event_id ----
    classified: list[dict[str, Any]] = []
    for article in all_evidence:
        title = str(article.get("title") or "")
        source = str(article.get("source") or "")
        published = article.get("published")
        summary = str(article.get("summary") or "")
        labels = list(article.get("labels") or [])

        tier, reason = classify_source_tier(source, policy)

        # Determine team
        team = ""
        for candidate in (home, away):
            if team_hit_from_evidence(article, candidate):
                team = str(candidate).strip()
                break

        normalized_title = normalize_event_title(title)
        event_id = event_id_from_title(normalized_title, team) if team and normalized_title else ""

        classified.append({
            "title": title,
            "source": source,
            "source_normalized": normalize_source_name(source),
            "source_tier": tier,
            "source_trust_reason": reason,
            "published": published,
            "summary": summary,
            "labels": labels,
            "team": team,
            "normalized_title": normalized_title,
            "event_id": event_id,
            "stale": is_article_stale(published, stale_hours, now),
        })

    # ---- Step 4: group by event_id ----
    events_by_id: dict[str, dict[str, Any]] = {}
    for item in classified:
        eid = item["event_id"]
        if not eid:
            continue  # skip articles that couldn't generate an event_id

        if eid not in events_by_id:
            events_by_id[eid] = {
                "event_id": eid,
                "team": item["team"],
                "normalized_title": item["normalized_title"],
                "articles": [],
                "sources_seen": set(),
                "unique_source_tiers": [],
                "source_tier_best": "unknown",
                "any_stale": False,
            }

        event = events_by_id[eid]
        event["articles"].append(item)
        event["any_stale"] = event["any_stale"] or item["stale"]

        # Same-source dedup: count each normalized source name only once
        src_norm = item["source_normalized"]
        if src_norm not in event["sources_seen"]:
            event["sources_seen"].add(src_norm)
            event["unique_source_tiers"].append(item["source_tier"])

    # ---- Step 5: build event dicts with verification ----
    events_list: list[dict[str, Any]] = []
    counts_by_tier: dict[str, int] = {"official": 0, "mainstream": 0, "unknown": 0}
    counts_by_verification: dict[str, int] = {"confirmed": 0, "probable": 0, "unverified": 0}

    for eid, event in sorted(events_by_id.items()):
        # Best source tier (highest priority)
        tiers = event["unique_source_tiers"]
        if "official" in tiers:
            best_tier = "official"
        elif "mainstream" in tiers:
            best_tier = "mainstream"
        else:
            best_tier = "unknown"

        verification = compute_verification_status(tiers, event["any_stale"])

        # Pick representative title
        articles_sorted = sorted(
            event["articles"],
            key=lambda a: (0 if a["source_tier"] == "official" else 1 if a["source_tier"] == "mainstream" else 2,
                           not a["stale"],
                           a.get("published") or ""),
        )
        rep_article = articles_sorted[0] if articles_sorted else event["articles"][0]
        rep_title = rep_article["title"]

        # Timestamps
        published_dates = sorted(
            [a.get("published") for a in event["articles"] if a.get("published")],
            reverse=True,
        )
        first_published = published_dates[-1] if published_dates else None
        last_published = published_dates[0] if published_dates else None

        # Event type from aggregated labels
        all_labels: set[str] = set()
        for a in event["articles"]:
            all_labels.update(str(l).strip().lower() for l in a.get("labels", []))
        event_type = classify_event_type(sorted(all_labels))

        events_list.append({
            "event_id": eid,
            "team": event["team"],
            "event_type": event_type,
            "verification_status": verification,
            "source_tier": best_tier,
            "sources": sorted(set(a["source"] for a in event["articles"])),
            "unique_source_count": len(event["sources_seen"]),
            "article_count": len(event["articles"]),
            "first_published_at": first_published,
            "last_published_at": last_published,
            "stale": event["any_stale"],
            "summary": rep_title,
            "title": rep_title,
            "applied_to_model": False,
        })

        counts_by_tier[best_tier] = counts_by_tier.get(best_tier, 0) + 1
        counts_by_verification[verification] = counts_by_verification.get(verification, 0) + 1

    # ---- Step 7: high impact indicators ----
    high_impact_indicators: list[dict[str, Any]] = []
    for event in events_list:
        if (
            is_high_impact_event(event["event_type"], policy)
            and event["verification_status"] in ("confirmed", "probable")
            and not event["stale"]
        ):
            high_impact_indicators.append({
                "event_id": event["event_id"],
                "team": event["team"],
                "event_type": event["event_type"],
                "verification_status": event["verification_status"],
                "source_tier": event["source_tier"],
                "unique_source_count": event["unique_source_count"],
                "summary": event["summary"],
            })

    # ---- Step 8: shadow numeric candidate ----
    shadow_by_team: dict[str, dict[str, float]] = {}
    for indicator in high_impact_indicators:
        team = indicator["team"]
        if team not in shadow_by_team:
            shadow_by_team[team] = {"elo_delta": 0.0, "xg_delta": 0.0}
        if indicator["verification_status"] == "confirmed":
            shadow_by_team[team]["elo_delta"] -= 8.0
            shadow_by_team[team]["xg_delta"] -= 0.04
        elif indicator["verification_status"] == "probable":
            shadow_by_team[team]["elo_delta"] -= 4.0
            shadow_by_team[team]["xg_delta"] -= 0.02

    # Conservative hard caps
    max_total_elo = -25.0
    max_total_xg = -0.12
    for team in shadow_by_team:
        shadow_by_team[team]["elo_delta"] = round(
            max(max_total_elo, shadow_by_team[team]["elo_delta"]), 2
        )
        shadow_by_team[team]["xg_delta"] = round(
            max(max_total_xg, shadow_by_team[team]["xg_delta"]), 3
        )

    return {
        "status": "active",
        "applied_to_model": False,
        "model_weight": 0.0,
        "mode": "shadow",
        "source_policy": str(DEFAULT_POLICY_PATH),
        "stale_threshold_hours": stale_hours,
        "generated_at": now.isoformat(),
        "counts": {
            "total_articles": len(all_evidence),
            "trusted_articles": sum(
                1 for a in classified
                if a["source_tier"] in ("official", "mainstream")
            ),
            "by_source_tier": counts_by_tier,
            "by_verification_status": counts_by_verification,
        },
        "events": events_list,
        "high_impact_indicators": high_impact_indicators,
        "shadow_numeric_candidate": shadow_by_team,
        "limitations": (
            "Title-based deduplication is deterministic but may fail to merge "
            "the same story with very different headlines. Player-level certainty "
            "is not claimed when no player is reliably extracted from titles."
        ),
    }


# ---------------------------------------------------------------------------
# Risk gate (for one_click_predict.py post-prediction)
# ---------------------------------------------------------------------------

def apply_trusted_news_risk_gate(result: dict[str, Any], context: dict[str, Any]) -> None:
    """Production risk gate: check trusted-news events and adjust publication status.

    Rules:
    - Must NOT alter any probability, xG, expected_goals, or score fields.
    - confirmed high-impact event:
        add "confirmed_trusted_news_event" to publication_reasons;
        downgrade to "review_required" if previously "publishable".
    - probable high-impact event:
        add "probable_trusted_news_event" to publication_reasons;
        downgrade to "review_required" only if previously "publishable".
    - "draft_only" remains "draft_only".
    - Attach event summaries to result["trusted_news_events"].
    """
    trusted = (context.get("match") or {}).get("trusted_news")
    if not trusted or trusted.get("status") != "active":
        return

    indicators = trusted.get("high_impact_indicators") or []
    confirmed = [i for i in indicators if i.get("verification_status") == "confirmed"]
    probable = [i for i in indicators if i.get("verification_status") == "probable"]

    quality = result.setdefault("data_quality", {})
    current_status = str(quality.get("publication_status", "draft_only"))
    reasons = quality.setdefault("publication_reasons", [])

    # Never escalate beyond draft_only if it"s already draft_only
    if current_status == "draft_only":
        # Still record the event for audit
        pass
    else:
        if confirmed:
            if "confirmed_trusted_news_event" not in reasons:
                reasons.append("confirmed_trusted_news_event")
            if current_status == "publishable":
                quality["publication_status"] = "review_required"

        if probable:
            if "probable_trusted_news_event" not in reasons:
                reasons.append("probable_trusted_news_event")
            if current_status == "publishable":
                quality["publication_status"] = "review_required"

    # Attach relevant event summaries for traceability (never changes probabilities)
    relevant_fields = {
        "event_id", "team", "event_type", "verification_status",
        "source_tier", "summary", "title",
    }
    result["trusted_news_events"] = [
        {k: v for k, v in i.items() if k in relevant_fields}
        for i in (confirmed + probable)
    ]