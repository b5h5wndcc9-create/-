#!/usr/bin/env python3
"""Async match-news collector with optional Gemini injury extraction.

This is an optional replacement for football_news_context.py. It keeps the same
context JSON shape but fetches Google News RSS concurrently. If Gemini is
enabled, it asks the model to extract concrete player absences from article
titles and summaries. If aiohttp or Gemini fails, callers can fall back safely.
"""

from __future__ import annotations

import argparse
import asyncio
import email.utils
import html
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus
from xml.etree import ElementTree as ET

from http_cache import ASYNC_NEWS_HEADERS, read_text_cache, write_text_cache
import trusted_news

try:
    import aiohttp
except ImportError:  # pragma: no cover - handled at runtime.
    aiohttp = None


DEFAULT_CACHE_DIR = Path.home() / ".cache" / "worldcup_predictor" / "news"
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

INJURY_TERMS = (
    "injury",
    "injured",
    "out",
    "doubt",
    "doubtful",
    "suspended",
    "suspension",
    "absence",
    "absent",
    "fitness",
    "ruled out",
    "伤",
    "伤停",
    "缺阵",
    "停赛",
    "出战成疑",
)
LINEUP_TERMS = (
    "lineup",
    "line-up",
    "starting xi",
    "predicted xi",
    "probable xi",
    "team news",
    "squad",
    "roster",
    "首发",
    "阵容",
    "名单",
    "大名单",
)
ROTATION_TERMS = (
    "rotate",
    "rotation",
    "rest",
    "rested",
    "bench",
    "轮换",
    "替补",
    "休息",
)


@dataclass(frozen=True)
class Article:
    title: str
    link: str
    source: str
    published: str | None
    summary: str
    query: str


def require_aiohttp() -> None:
    if aiohttp is None:
        raise RuntimeError(
            "Missing aiohttp. Install it with: "
            "python -m pip install aiohttp"
        )


def cache_name_for_query(query: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", query)[:120] + ".xml"


async def fetch_text_async(session: aiohttp.ClientSession, url: str, cache_name: str, cache_minutes: float) -> str:
    cache_path = DEFAULT_CACHE_DIR / cache_name
    cached = read_text_cache(cache_path, cache_minutes * 60)
    if cached is not None:
        return cached

    async with session.get(url, timeout=25) as response:
        response.raise_for_status()
        data = await response.text(encoding="utf-8", errors="replace")
    write_text_cache(cache_path, data)
    return data


async def google_news_rss_async(session: aiohttp.ClientSession, query: str, cache_minutes: float) -> list[Article]:
    url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-US&gl=US&ceid=US:en"
    xml_text = await fetch_text_async(session, url, cache_name_for_query(query), cache_minutes)
    root = ET.fromstring(xml_text)
    articles: list[Article] = []
    for item in root.findall("./channel/item"):
        source_el = item.find("source")
        articles.append(
            Article(
                title=text_of(item, "title"),
                link=text_of(item, "link"),
                source=source_el.text if source_el is not None and source_el.text else "",
                published=parse_pub_date(text_of(item, "pubDate")),
                summary=clean_summary(text_of(item, "description")),
                query=query,
            )
        )
    return articles


def text_of(item: ET.Element, tag: str) -> str:
    child = item.find(tag)
    return child.text or "" if child is not None else ""


def clean_summary(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def parse_pub_date(value: str) -> str | None:
    if not value:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return value


def article_key(article: Article) -> tuple[str, str]:
    return (article.title.strip().lower(), article.source.strip().lower())


def match_queries(home: str, away: str) -> list[str]:
    return [
        f'"{home}" "{away}" injuries lineup football',
        f'"{home}" "{away}" team news predicted lineup',
        f'"{home}" football injuries squad latest',
        f'"{away}" football injuries squad latest',
        f'"{home}" "{away}" preview team news',
    ]


async def collect_articles_async(
    session: aiohttp.ClientSession,
    home: str,
    away: str,
    cache_minutes: float,
    max_articles: int,
) -> list[Article]:
    queries = match_queries(home, away)
    results = await asyncio.gather(
        *(google_news_rss_async(session, query, cache_minutes) for query in queries),
        return_exceptions=True,
    )
    seen = set()
    articles: list[Article] = []
    for query, result in zip(queries, results):
        if isinstance(result, Exception):
            articles.append(
                Article(
                    title=f"FETCH_ERROR: {query}",
                    link="",
                    source="local",
                    published=datetime.now(timezone.utc).isoformat(),
                    summary=str(result),
                    query=query,
                )
            )
            continue
        for article in result:
            key = article_key(article)
            if key in seen:
                continue
            seen.add(key)
            articles.append(article)
    return trusted_news.prioritize_articles(articles)[:max_articles]


def contains_any(text: str, terms: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def team_hit(article: Article, team: str) -> bool:
    return team.lower() in f"{article.title} {article.summary}".lower()


def classify(article: Article) -> list[str]:
    text = f"{article.title} {article.summary}"
    labels = []
    if contains_any(text, INJURY_TERMS):
        labels.append("injury")
    if contains_any(text, LINEUP_TERMS):
        labels.append("lineup")
    if contains_any(text, ROTATION_TERMS):
        labels.append("rotation")
    if not labels:
        labels.append("preview")
    return labels


def article_to_dict(article: Article) -> dict:
    return {
        "title": article.title,
        "source": article.source,
        "published": article.published,
        "link": article.link,
        "summary": article.summary,
        "query": article.query,
        "labels": classify(article),
    }


def score_empty_team(team: str, note: str = "No articles found.") -> dict:
    return {
        "team": team,
        "elo_delta": 0.0,
        "xg_delta": 0.0,
        "xg_multiplier": 1.0,
        "news_risk": {
            "injury_article_count": 0,
            "lineup_article_count": 0,
            "rotation_article_count": 0,
            "note": note,
        },
        "absences": [],
        "evidence": [],
    }


def score_team_news_legacy(team_articles: list[Article], team: str, note: str = "Keyword fallback model used.") -> dict:
    if not team_articles:
        return score_empty_team(team)
    injury_articles = [a for a in team_articles if "injury" in classify(a)]
    lineup_articles = [a for a in team_articles if "lineup" in classify(a)]
    rotation_articles = [a for a in team_articles if "rotation" in classify(a)]
    injury_risk = min(4, len(injury_articles))
    rotation_risk = min(2, len(rotation_articles))
    return {
        "team": team,
        "elo_delta": round(-(3.0 * injury_risk + 2.0 * rotation_risk), 2),
        "xg_delta": round(-(0.02 * injury_risk + 0.015 * rotation_risk), 3),
        "xg_multiplier": 1.0,
        "news_risk": {
            "injury_article_count": len(injury_articles),
            "lineup_article_count": len(lineup_articles),
            "rotation_article_count": len(rotation_articles),
            "note": note,
        },
        "absences": [],
        "evidence": [article_to_dict(a) for a in team_articles[:8]],
    }


def extract_json_object(text: str) -> dict:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM response")
    return json.loads(stripped[start : end + 1])


def normalize_llm_score(parsed: dict, team: str, team_articles: list[Article]) -> dict:
    absences = parsed.get("absences") if isinstance(parsed.get("absences"), list) else []
    clean_absences = []
    elo_delta = 0.0
    xg_delta = 0.0
    for item in absences:
        if not isinstance(item, dict):
            continue
        impact_elo = clamp_float(item.get("impact_elo"), -35.0, 5.0, -8.0)
        impact_xg = clamp_float(item.get("impact_xg"), -0.15, 0.03, -0.02)
        elo_delta += impact_elo
        xg_delta += impact_xg
        clean_absences.append(
            {
                "player": str(item.get("player", "unknown")),
                "reason": str(item.get("reason", "unknown")),
                "status": str(item.get("status", "doubtful")),
                "role": str(item.get("role", "unknown")),
                "impact_elo": round(impact_elo, 2),
                "impact_xg": round(impact_xg, 3),
            }
        )

    risk = parsed.get("news_risk") if isinstance(parsed.get("news_risk"), dict) else {}
    motivation_status = str(parsed.get("motivation_status", "normal")).strip().lower()
    if motivation_status not in {"normal", "must_win", "already_qualified", "eliminated"}:
        motivation_status = "normal"
    playstyle = str(parsed.get("playstyle", "balanced")).strip().lower()
    if playstyle not in {"possession", "counter_attack", "high_press", "low_block", "balanced"}:
        playstyle = "balanced"
    playstyle_confidence = str(parsed.get("playstyle_confidence", "low")).strip().lower()
    if playstyle_confidence not in {"low", "medium", "high"}:
        playstyle_confidence = "low"
    playstyle_evidence = parsed.get("playstyle_evidence")
    if not isinstance(playstyle_evidence, (str, list, dict)):
        playstyle_evidence = ""
    legacy = score_team_news_legacy(team_articles, team, "LLM extraction used; keyword counts retained for risk labels.")
    return {
        "team": team,
        "elo_delta": round(max(-80.0, float(parsed.get("elo_delta", elo_delta))), 2),
        "xg_delta": round(max(-0.45, float(parsed.get("xg_delta", xg_delta))), 3),
        "xg_multiplier": 1.0,
        "motivation_status": motivation_status,
        "playstyle": playstyle,
        "playstyle_confidence": playstyle_confidence,
        "playstyle_evidence": playstyle_evidence,
        "news_risk": {
            "injury_article_count": int(risk.get("injury_article_count", legacy["news_risk"]["injury_article_count"])),
            "lineup_article_count": int(risk.get("lineup_article_count", legacy["news_risk"]["lineup_article_count"])),
            "rotation_article_count": int(risk.get("rotation_article_count", legacy["news_risk"]["rotation_article_count"])),
            "note": str(risk.get("note", "Gemini extracted concrete absence candidates. Review links before publishing.")),
        },
        "absences": clean_absences,
        "evidence": [article_to_dict(a) for a in team_articles[:8]],
        "llm_used": True,
    }


def clamp_float(value: object, low: float, high: float, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


def build_llm_prompt(team: str, team_articles: list[Article]) -> str:
    rows = [
        {"id": idx + 1, "title": article.title, "summary": article.summary, "source": article.source}
        for idx, article in enumerate(team_articles[:12])
    ]
    return f"""
You are a careful football team-news analyst. Extract only concrete, current player absences for "{team}".

Rules:
- Use only the article titles/summaries below.
- Ignore historical injuries, unrelated teams, recovered players, and betting-only speculation.
- If evidence is weak, return no absence and explain uncertainty in news_risk.note.
- Return JSON only.

Perform the following tasks:
1. Identify concrete current player absences, doubtful players, suspensions, and rest/rotation signals.
2. Estimate conservative Elo and xG deltas only when the evidence directly concerns "{team}".
3. Count injury, lineup, and rotation article signals for news_risk.
4. Keep uncertainty in news_risk.note and avoid treating weak rumors as facts.
5. Assess the team's tournament situation and motivation based on the news. Assign a 'motivation_status' choosing exactly from: ['normal', 'must_win', 'already_qualified', 'eliminated'].
   - 'already_qualified': Mentioned as resting players, rotating the squad, or having secured advancement.
   - 'must_win': Facing elimination if they don't get a result, do-or-die match.
   - 'eliminated': Already out of the tournament, playing for pride.
   - 'normal': Default state for early group matches or knockout stages.
6. Identify the team's primary tactical playstyle based on the news. Assign a 'playstyle' choosing exactly from: ['possession', 'counter_attack', 'high_press', 'low_block', 'balanced'].
   - 'possession': Dominates the ball, slow buildup.
   - 'counter_attack': Relies on fast breaks, absorbs pressure.
   - 'high_press': Aggressive pressing high up the pitch.
   - 'low_block': Deep defensive line, parking the bus.
   - 'balanced': Default if no clear specific style is mentioned.
   Also assign 'playstyle_confidence' choosing exactly from ['low', 'medium', 'high'] and include 'playstyle_evidence' with short title/summary snippets that justify the label. If there is no concrete evidence, use playstyle='balanced', playstyle_confidence='low', and playstyle_evidence=''.

Articles:
{json.dumps(rows, ensure_ascii=False)}

Return this exact JSON shape:
{{
  "elo_delta": -0.0,
  "xg_delta": -0.0,
  "motivation_status": "string",
  "playstyle": "string",
  "playstyle_confidence": "string",
  "playstyle_evidence": "short evidence string or list",
  "news_risk": {{
    "injury_article_count": 0,
    "lineup_article_count": 0,
    "rotation_article_count": 0,
    "note": "short evidence summary"
  }},
  "absences": [
    {{
      "player": "name",
      "reason": "injury/suspension/rest detail",
      "status": "out or doubtful",
      "role": "forward/midfielder/defender/goalkeeper",
      "impact_elo": -8.0,
      "impact_xg": -0.02
    }}
  ]
}}
"""


async def call_gemini_llm_async(
    session: aiohttp.ClientSession,
    prompt: str,
    api_key: str,
    model: str,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    async with session.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=35) as response:
        text = await response.text()
        if response.status != 200:
            raise ValueError(f"Gemini returned {response.status}: {text[:500]}")
        result = json.loads(text)
    try:
        return result["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise ValueError(f"Unexpected Gemini response shape: {json.dumps(result)[:500]}") from exc


async def score_team_news_with_llm_async(
    session: aiohttp.ClientSession,
    team_articles: list[Article],
    team: str,
    api_key: str,
    model: str,
) -> dict:
    if not team_articles:
        return score_empty_team(team)
    try:
        response_text = await call_gemini_llm_async(session, build_llm_prompt(team, team_articles), api_key, model)
        return normalize_llm_score(extract_json_object(response_text), team, team_articles)
    except Exception as exc:
        return score_team_news_legacy(team_articles, team, f"LLM extraction failed; keyword fallback used. Reason: {exc}")


async def build_context_async(
    session: aiohttp.ClientSession,
    home: str,
    away: str,
    articles: list[Article],
    use_llm: bool,
    gemini_api_key: str | None,
    gemini_model: str,
) -> dict:
    home_articles = [article for article in articles if team_hit(article, home)]
    away_articles = [article for article in articles if team_hit(article, away)]
    api_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
    if use_llm and api_key:
        home_score, away_score = await asyncio.gather(
            score_team_news_with_llm_async(session, home_articles, home, api_key, gemini_model),
            score_team_news_with_llm_async(session, away_articles, away, api_key, gemini_model),
        )
        source = f"Google News RSS + Gemini extraction ({gemini_model})"
    else:
        note = "Async keyword model used. Set GEMINI_API_KEY and --use-llm for player extraction."
        home_score = score_team_news_legacy(home_articles, home, note)
        away_score = score_team_news_legacy(away_articles, away, note)
        source = "Google News RSS async keyword search"

    context = {
        "match": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "total_goals_multiplier": 1.0,
            "review_note": "Trusted-source verification is automated; inspect only flagged high-impact or ambiguous events.",
            "async_enabled": True,
            "llm_enabled": bool(use_llm and api_key),
        },
        "home": home_score,
        "away": away_score,
        "all_evidence": [article_to_dict(article) for article in articles],
    }
    return trusted_news.enrich_context(context, home, away)


async def collect_context_async(
    home: str,
    away: str,
    cache_minutes: float,
    max_articles: int,
    use_llm: bool = False,
    gemini_api_key: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[dict, list[Article]]:
    require_aiohttp()
    async with aiohttp.ClientSession(headers=ASYNC_NEWS_HEADERS) as session:
        articles = await collect_articles_async(session, home, away, cache_minutes, max_articles)
        context = await build_context_async(session, home, away, articles, use_llm, gemini_api_key, gemini_model)
    return context, articles


def collect_context(
    home: str,
    away: str,
    cache_minutes: float,
    max_articles: int,
    use_llm: bool = False,
    gemini_api_key: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
) -> tuple[dict, list[Article]]:
    return asyncio.run(
        collect_context_async(home, away, cache_minutes, max_articles, use_llm, gemini_api_key, gemini_model)
    )


def write_report(path: Path, home: str, away: str, context: dict) -> None:
    lines = [
        f"# Match Intelligence: {home} vs {away}",
        "",
        f"Generated: {context['match']['generated_at']}",
        f"Source: {context['match'].get('source')}",
        "",
        "## Computed Context",
        "",
        f"- {home}: elo_delta {context['home']['elo_delta']}, xg_delta {context['home']['xg_delta']}",
        f"- {away}: elo_delta {context['away']['elo_delta']}, xg_delta {context['away']['xg_delta']}",
        "",
        "## Extracted Absences",
        "",
    ]
    for side in ("home", "away"):
        team = context[side]["team"]
        lines.extend([f"### {team}", ""])
        absences = context[side].get("absences") or []
        if not absences:
            lines.extend(["- No concrete player absences extracted.", ""])
            continue
        for absence in absences:
            lines.append(
                f"- **{absence.get('player')}** ({absence.get('role')}) - {absence.get('status')} | "
                f"{absence.get('reason')} | Elo {absence.get('impact_elo')} | xG {absence.get('impact_xg')}"
            )
        lines.append("")

    lines.extend(["## Evidence", ""])
    for idx, item in enumerate(context.get("all_evidence", []), 1):
        labels = ", ".join(item.get("labels", []))
        lines.extend(
            [
                f"{idx}. [{item.get('title')}]({item.get('link')})",
                f"   - Source: {item.get('source')} | Published: {item.get('published')} | Labels: {labels}",
                f"   - Summary: {item.get('summary')}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect latest football news with async RSS and optional Gemini extraction.")
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--out", default="latest_match_context.json")
    parser.add_argument("--report", default="latest_match_report.md")
    parser.add_argument("--cache-minutes", type=float, default=30.0)
    parser.add_argument("--max-articles", type=int, default=25)
    parser.add_argument("--use-llm", action="store_true", help="Use Gemini to extract player absences when GEMINI_API_KEY is set")
    parser.add_argument("--gemini-api-key", default=os.getenv("GEMINI_API_KEY"))
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    start = time.time()
    context, articles = collect_context(
        args.home,
        args.away,
        args.cache_minutes,
        args.max_articles,
        use_llm=args.use_llm,
        gemini_api_key=args.gemini_api_key,
        gemini_model=args.gemini_model,
    )
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report_path, args.home, args.away, context)
    print(
        json.dumps(
            {
                "context": str(out_path.resolve()),
                "report": str(report_path.resolve()),
                "articles": len(articles),
                "execution_time_seconds": round(time.time() - start, 2),
                "llm_enabled": context["match"].get("llm_enabled", False),
                "home_adjustment": {
                    "elo_delta": context["home"]["elo_delta"],
                    "xg_delta": context["home"]["xg_delta"],
                    "absences": len(context["home"].get("absences") or []),
                },
                "away_adjustment": {
                    "elo_delta": context["away"]["elo_delta"],
                    "xg_delta": context["away"]["xg_delta"],
                    "absences": len(context["away"].get("absences") or []),
                },
            },
            ensure_ascii=False,
            indent=2 if args.pretty else None,
        )
    )


if __name__ == "__main__":
    main()
