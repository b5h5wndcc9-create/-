#!/usr/bin/env python3
"""Presentation-only safety policy for Xiaohongshu football content."""

from __future__ import annotations

from prediction_contract import preferred_probabilities


DISCLAIMER_LINES = (
    "模型估计 ≠ 比赛结果",
    "仅做赛前数据观察，不构成任何建议",
    "临场首发、伤停、市场数据变化会影响判断",
)

PROHIBITED_OUTPUT_TERMS = (
    "预测",
    "稳",
    "重点防平",
    "接近盘",
    "防冷",
    "悬念指数",
    "强弱差明显",
    "赔率变化",
    "模型最可能的三个比分",
    "投注技巧",
    "盘口分析",
    "稳单",
    "红单",
    "推荐",
    "跟单",
    "买入",
    "下注",
    "价值投注",
    "赔率漏洞",
    "赔率",
    "包中",
    "必中",
    "稳赢",
    "竞彩",
    "足彩",
    "买球",
    "盘口",
    "今日方向",
    "直接抄",
    "命中率",
    "准确率",
    "稳胆",
    "建议方向",
    "重点买",
    "可以博",
    "可追",
    "明显看好",
    "大概率拿下",
    "基本没问题",
    "可以重点关注",
    "你们买哪场",
    "跟不跟",
    "能不能上",
    "有没有同路",
    "红不红",
)

TERM_REPLACEMENTS = {
    "重点防平": "平局权重较高",
    "接近盘": "双方差距较小",
    "防冷": "低概率路径",
    "悬念指数": "比赛不确定性",
    "强弱差明显": "模型差距明显",
    "赔率变化": "市场数据变化",
    "模型最可能的三个比分": "高概率比分区间",
    "赛果预测": "赛前数据观察",
    "足球预测": "足球观察",
    "比分预测": "比分区间",
    "实盘": "市场数据",
}


def publish_level(confidence_grade: object) -> str:
    grade = str(confidence_grade or "D").strip().upper()
    if grade in {"A", "B"}:
        return "normal"
    if grade == "C":
        return "caution"
    return "safe_only"


def publication_copy(level: str, lean: str, probability: str) -> tuple[str, str]:
    if level == "normal":
        return f"模型倾向：{lean}（{probability}）。", f"模型倾向：{lean} {probability}"
    if level == "caution":
        return (
            f"模型倾向：{lean}（{probability}）。数据完整度一般，需结合临场首发，结论需保守。",
            f"模型倾向：{lean}（数据完整度一般）",
        )
    return (
        "模型仅作参考。关键数据缺失，不输出强倾向，仅作赛前信息整理。",
        "赛前信息整理（关键数据缺失）",
    )


def uncertainty_copy(prediction: dict) -> tuple[str, str]:
    probabilities = preferred_probabilities(prediction)
    values = []
    for key in ("home_win", "draw", "away_win"):
        value = probabilities.get(key, 0)
        try:
            numeric = float(str(value).replace("%", ""))
            values.append(numeric * 100 if numeric <= 1 else numeric)
        except (TypeError, ValueError):
            values.append(0.0)
    strongest = max(values) if values else 0.0
    quality = prediction.get("data_quality") or {}
    level = publish_level(quality.get("confidence_grade"))
    incomplete = quality.get("recent_xg_status") != "available" or quality.get("lineup_status") != "confirmed"

    if strongest >= 75:
        stars = "★★☆☆☆"
        tags = ["模型差距明显", "需关注临场首发"]
    elif strongest >= 55:
        stars = "★★★☆☆"
        tags = ["模型倾向存在差异", "需关注临场首发"]
    else:
        stars = "★★★★☆"
        tags = ["双方差距较小", "平局权重较高"]

    if level == "safe_only":
        tags = ["关键数据缺失", "仅作赛前信息整理"]
    elif level == "caution" or incomplete:
        tags.append("数据完整度一般")
    else:
        tags.append("数据完整度较好")
    return stars, " · ".join(tags)


def sanitize_publication_text(text: str) -> str:
    for source, target in TERM_REPLACEMENTS.items():
        text = text.replace(source, target)
    for term in PROHIBITED_OUTPUT_TERMS:
        text = text.replace(term, "")
    return text


def assert_safe_publication_text(text: str) -> None:
    found = [term for term in PROHIBITED_OUTPUT_TERMS if term in text]
    if found:
        raise ValueError(f"Risk terms found in publication output: {', '.join(found)}")
