#!/usr/bin/env python3
"""Collect player, tactical, strength, and weakness context for two teams.

This module uses the same free Google News RSS path as football_news_context.py.
It intentionally stores evidence snippets instead of inventing scouting claims.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import football_news_context as news


PLAYER_TERMS = (
    "key player",
    "star",
    "captain",
    "squad",
    "lineup",
    "starting xi",
    "player to watch",
    "球员",
    "核心",
    "队长",
    "首发",
)
TACTIC_TERMS = (
    "tactical",
    "tactics",
    "analysis",
    "preview",
    "prediction",
    "predicted lineup",
    "projected lineup",
    "lineups",
    "formation",
    "pressing",
    "possession",
    "counter attack",
    "defensive block",
    "战术",
    "阵型",
    "控球",
    "反击",
    "压迫",
    "防守",
)
STRENGTH_TERMS = (
    "strength",
    "advantage",
    "key stats",
    "key player",
    "player to watch",
    "guide",
    "dangerous",
    "attack",
    "creative",
    "set piece",
    "优势",
    "强点",
    "进攻",
    "定位球",
)
WEAKNESS_TERMS = (
    "weakness",
    "concern",
    "vulnerable",
    "injury",
    "doubt",
    "absence",
    "suspension",
    "防线",
    "隐患",
    "弱点",
    "伤",
    "缺阵",
)


def contains_any(text: str, terms: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(term.lower() in lower for term in terms)


def classify_profile_item(item: dict) -> list[str]:
    text = f"{item.get('title', '')} {item.get('summary', '')}"
    labels = []
    if contains_any(text, PLAYER_TERMS):
        labels.append("players")
    if contains_any(text, TACTIC_TERMS):
        labels.append("tactics")
    if contains_any(text, STRENGTH_TERMS):
        labels.append("strengths")
    if contains_any(text, WEAKNESS_TERMS):
        labels.append("weaknesses")
    if not labels:
        labels.append("general")
    return labels


def article_dict(article: news.Article) -> dict:
    item = news.article_to_dict(article)
    item["profile_labels"] = classify_profile_item(item)
    return item


def collect_team_articles(team: str, opponent: str, cache_minutes: float, max_articles: int) -> list[news.Article]:
    queries = [
        f'"{team}" football key players World Cup',
        f'"{team}" tactical analysis strengths weaknesses football',
        f'"{team}" "{opponent}" tactical analysis team news',
        f'"{team}" squad player to watch World Cup',
        f'"{team}" weakness injury concern football',
    ]
    seen = set()
    articles: list[news.Article] = []
    for query in queries:
        try:
            for article in news.google_news_rss(query, cache_minutes):
                if not news.team_hit(article, team):
                    continue
                key = news.article_key(article)
                if key in seen:
                    continue
                seen.add(key)
                articles.append(article)
        except Exception as exc:
            articles.append(
                news.Article(
                    title=f"FETCH_ERROR: {query}",
                    link="",
                    source="local",
                    published=datetime.now(timezone.utc).isoformat(),
                    summary=str(exc),
                    query=query,
                )
            )
    return articles[:max_articles]


def summarize_bucket(items: list[dict], label: str, limit: int = 3) -> list[dict]:
    rows = [item for item in items if label in item.get("profile_labels", [])]
    return [
        {
            "title": item.get("title"),
            "source": item.get("source"),
            "published": item.get("published"),
            "link": item.get("link"),
            "summary": item.get("summary"),
        }
        for item in rows[:limit]
    ]


def build_team_profile(team: str, opponent: str, articles: list[news.Article]) -> dict:
    items = [article_dict(article) for article in articles]
    return {
        "team": team,
        "opponent": opponent,
        "review_note": "Evidence only. Open links before turning these into factual player/tactical claims.",
        "counts": {
            "articles": len(items),
            "players": sum("players" in item["profile_labels"] for item in items),
            "tactics": sum("tactics" in item["profile_labels"] for item in items),
            "strengths": sum("strengths" in item["profile_labels"] for item in items),
            "weaknesses": sum("weaknesses" in item["profile_labels"] for item in items),
        },
        "player_evidence": summarize_bucket(items, "players"),
        "tactical_evidence": summarize_bucket(items, "tactics"),
        "strength_evidence": summarize_bucket(items, "strengths"),
        "weakness_evidence": summarize_bucket(items, "weaknesses"),
        "all_evidence": items,
    }


def build_profiles(home: str, away: str, cache_minutes: float, max_articles_per_team: int) -> dict:
    home_articles = collect_team_articles(home, away, cache_minutes, max_articles_per_team)
    away_articles = collect_team_articles(away, home, cache_minutes, max_articles_per_team)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "Google News RSS free search",
        "home": build_team_profile(home, away, home_articles),
        "away": build_team_profile(away, home, away_articles),
    }


def evidence_line(profile: dict, bucket: str) -> str:
    key = f"{bucket}_evidence"
    rows = profile.get(key) or []
    if not rows:
        return f"{profile.get('team')}：暂无可直接引用的{bucket}证据，发布前需人工补。"
    titles = "；".join(row.get("title", "") for row in rows[:2] if row.get("title"))
    return f"{profile.get('team')}：{titles}"


def write_report(path: Path, profiles: dict) -> None:
    lines = [
        f"# Team Profiles: {profiles['home']['team']} vs {profiles['away']['team']}",
        "",
        f"Generated: {profiles['generated_at']}",
        "",
        "These are evidence links, not final factual claims. Open sources before publishing.",
        "",
    ]
    for side in ("home", "away"):
        profile = profiles[side]
        lines.extend(
            [
                f"## {profile['team']}",
                "",
                f"- Articles: {profile['counts']['articles']}",
                f"- Player signals: {profile['counts']['players']}",
                f"- Tactical signals: {profile['counts']['tactics']}",
                f"- Strength signals: {profile['counts']['strengths']}",
                f"- Weakness signals: {profile['counts']['weaknesses']}",
                "",
            ]
        )
        for title, key in (
            ("Player Evidence", "player_evidence"),
            ("Tactical Evidence", "tactical_evidence"),
            ("Strength Evidence", "strength_evidence"),
            ("Weakness Evidence", "weakness_evidence"),
        ):
            lines.extend([f"### {title}", ""])
            rows = profile.get(key) or []
            if not rows:
                lines.extend(["- No evidence found in this run.", ""])
                continue
            for item in rows:
                lines.extend(
                    [
                        f"- [{item.get('title')}]({item.get('link')})",
                        f"  - Source: {item.get('source')} | Published: {item.get('published')}",
                        f"  - Summary: {item.get('summary')}",
                    ]
                )
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect player/tactical profile evidence for two football teams.")
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--out", default="latest_team_profiles.json")
    parser.add_argument("--report", default="latest_team_profiles.md")
    parser.add_argument("--cache-minutes", type=float, default=30.0)
    parser.add_argument("--max-articles-per-team", type=int, default=18)
    parser.add_argument("--pretty", action="store_true")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    profiles = build_profiles(args.home, args.away, args.cache_minutes, args.max_articles_per_team)
    out_path = Path(args.out)
    report_path = Path(args.report)
    out_path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(report_path, profiles)
    print(
        json.dumps(
            {
                "profiles": str(out_path.resolve()),
                "report": str(report_path.resolve()),
                "home_counts": profiles["home"]["counts"],
                "away_counts": profiles["away"]["counts"],
            },
            ensure_ascii=False,
            indent=2 if args.pretty else None,
        )
    )


if __name__ == "__main__":
    main()
