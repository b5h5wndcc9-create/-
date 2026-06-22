#!/usr/bin/env python3
"""Collect free latest match intelligence and generate predictor context JSON.

Sources are RSS/news search results, so this produces a reviewable draft rather
than a paid-data-provider grade injury feed. Use the generated JSON with
worldcup_predictor.py --context-file.
"""

from __future__ import annotations

import argparse
import email.utils
import html
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus
from xml.etree import ElementTree as ET

from http_cache import NEWS_HEADERS, fetch_cached_text
import trusted_news

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "worldcup_predictor" / "news"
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


def google_news_rss(query: str, cache_minutes: float) -> list[Article]:
    url = (
        "https://news.google.com/rss/search?q="
        + quote_plus(query)
        + "&hl=en-US&gl=US&ceid=US:en"
    )
    cache_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", query)[:120] + ".xml"
    xml_text = fetch_cached_text(
        url,
        DEFAULT_CACHE_DIR / cache_name,
        max_age_seconds=cache_minutes * 60,
        headers=NEWS_HEADERS,
        timeout=25,
        errors="replace",
    )
    root = ET.fromstring(xml_text)
    articles: list[Article] = []
    for item in root.findall("./channel/item"):
        title = text_of(item, "title")
        link = text_of(item, "link")
        source_el = item.find("source")
        source = source_el.text if source_el is not None and source_el.text else ""
        pub = parse_pub_date(text_of(item, "pubDate"))
        summary = clean_summary(text_of(item, "description"))
        articles.append(Article(title, link, source, pub, summary, query))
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


def article_key(article: Article) -> str:
    return (article.title.strip().lower(), article.source.strip().lower())


def collect_articles(home: str, away: str, cache_minutes: float, max_articles: int) -> list[Article]:
    queries = [
        f'"{home}" "{away}" injuries lineup football',
        f'"{home}" "{away}" team news predicted lineup',
        f'"{home}" football injuries squad latest',
        f'"{away}" football injuries squad latest',
        f'"{home}" "{away}" preview team news',
    ]
    seen = set()
    articles: list[Article] = []
    for query in queries:
        try:
            for article in google_news_rss(query, cache_minutes):
                key = article_key(article)
                if key in seen:
                    continue
                seen.add(key)
                articles.append(article)
        except Exception as exc:
            articles.append(
                Article(
                    title=f"FETCH_ERROR: {query}",
                    link="",
                    source="local",
                    published=datetime.now(timezone.utc).isoformat(),
                    summary=str(exc),
                    query=query,
                )
            )
    return trusted_news.prioritize_articles(articles)[:max_articles]


def contains_any(text: str, terms: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def team_hit(article: Article, team: str) -> bool:
    text = f"{article.title} {article.summary}".lower()
    return team.lower() in text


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


def score_team_news(articles: list[Article], team: str) -> dict:
    team_articles = [a for a in articles if team_hit(a, team)]
    injury_articles = [a for a in team_articles if "injury" in classify(a)]
    lineup_articles = [a for a in team_articles if "lineup" in classify(a)]
    rotation_articles = [a for a in team_articles if "rotation" in classify(a)]

    # Conservative automatic adjustment. Review the evidence before publishing.
    injury_risk = min(4, len(injury_articles))
    rotation_risk = min(2, len(rotation_articles))
    elo_delta = -(3.0 * injury_risk + 2.0 * rotation_risk)
    xg_delta = -(0.02 * injury_risk + 0.015 * rotation_risk)

    return {
        "team": team,
        "elo_delta": round(elo_delta, 2),
        "xg_delta": round(xg_delta, 3),
        "xg_multiplier": 1.0,
        "news_risk": {
            "injury_article_count": len(injury_articles),
            "lineup_article_count": len(lineup_articles),
            "rotation_article_count": len(rotation_articles),
            "note": "Automatic impact is conservative. Edit absences with player-level impact when confirmed.",
        },
        "absences": [],
        "evidence": [article_to_dict(a) for a in team_articles[:8]],
    }


def build_context(home: str, away: str, articles: list[Article]) -> dict:
    context = {
        "match": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source": "Google News RSS free search",
            "total_goals_multiplier": 1.0,
            "review_note": "Trusted-source verification is automated; inspect only flagged high-impact or ambiguous events.",
        },
        "home": score_team_news(articles, home),
        "away": score_team_news(articles, away),
        "all_evidence": [article_to_dict(a) for a in articles],
    }
    return trusted_news.enrich_context(context, home, away)


def write_report(path: Path, home: str, away: str, context: dict) -> None:
    lines = [
        f"# Match Intelligence: {home} vs {away}",
        "",
        f"Generated: {context['match']['generated_at']}",
        "",
        "## Computed Context",
        "",
        f"- {home}: elo_delta {context['home']['elo_delta']}, xg_delta {context['home']['xg_delta']}",
        f"- {away}: elo_delta {context['away']['elo_delta']}, xg_delta {context['away']['xg_delta']}",
        f"- Trusted news: {context['match']['trusted_news']['counts']}",
        "- Trusted-news numerical candidates are shadow-only and not applied to the model.",
        "",
        "## Evidence",
        "",
    ]
    for idx, item in enumerate(context["all_evidence"], 1):
        labels = ", ".join(item["labels"])
        lines.extend(
            [
                f"{idx}. [{item['title']}]({item['link']})",
                f"   - Source: {item['source']} | Published: {item['published']} | Labels: {labels}",
                f"   - Summary: {item['summary']}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect latest free football news and generate context JSON.")
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--out", default="latest_match_context.json", help="Output context JSON path")
    parser.add_argument("--report", default="latest_match_report.md", help="Output Markdown report path")
    parser.add_argument("--cache-minutes", type=float, default=30.0)
    parser.add_argument("--max-articles", type=int, default=25)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    articles = collect_articles(args.home, args.away, args.cache_minutes, args.max_articles)
    context = build_context(args.home, args.away, articles)
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report_path, args.home, args.away, context)
    print(json.dumps({
        "context": str(out_path.resolve()),
        "report": str(report_path.resolve()),
        "articles": len(articles),
        "home_adjustment": {
            "elo_delta": context["home"]["elo_delta"],
            "xg_delta": context["home"]["xg_delta"],
        },
        "away_adjustment": {
            "elo_delta": context["away"]["elo_delta"],
            "xg_delta": context["away"]["xg_delta"],
        },
    }, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
