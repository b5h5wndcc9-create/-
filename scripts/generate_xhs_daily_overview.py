#!/usr/bin/env python3
"""Generate one Xiaohongshu-safe overview image for a daily prediction batch."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from xhs_publish_safety import DISCLAIMER_LINES, assert_safe_publication_text, sanitize_publication_text


CANVAS = (1080, 1440)
COLORS = {
    "bg": "#f7f3ea",
    "panel": "#fffaf1",
    "ink": "#172026",
    "muted": "#69757b",
    "line": "#d7cdbd",
    "home": "#2878c8",
    "draw": "#9da3a8",
    "away": "#e34b40",
    "accent": "#0f766e",
}
FONT_PATHS = ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arial.ttf"]
BOLD_PATHS = ["C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/arialbd.ttf"]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for value in BOLD_PATHS if bold else FONT_PATHS:
        if Path(value).exists():
            return ImageFont.truetype(value, size=size)
    return ImageFont.load_default()


def pct(value: object) -> float:
    try:
        return float(str(value).replace("%", ""))
    except (TypeError, ValueError):
        return 0.0


def safe_team(fixture: dict, side: str) -> str:
    raw = fixture.get(f"raw_{side}")
    return str(raw or fixture.get(side) or "-")


def observation_tag(home: float, draw: float, away: float, quality: dict) -> str:
    top = max(home, away)
    gap = abs(home - away)
    if gap < 18 or draw >= 28:
        base = "双方差距较小 · 平局权重较高"
    elif top >= 78:
        base = "模型差距明显 · 需关注临场首发"
    elif home > away:
        base = "主队模型倾向 · 保留平局路径"
    else:
        base = "客队模型倾向 · 保留平局路径"
    if quality.get("confidence_grade") in {"C", "D"}:
        base += " · 数据完整度一般"
    return base


def draw_match(draw: ImageDraw.ImageDraw, row: dict, y: int) -> None:
    fixture = row.get("fixture") or {}
    output = row.get("output") or {}
    probabilities = output.get("blended_probabilities") or output.get("calibrated_probabilities") or {}
    home_name, away_name = safe_team(fixture, "home"), safe_team(fixture, "away")
    home = pct(probabilities.get("home_win"))
    draw_p = pct(probabilities.get("draw"))
    away = pct(probabilities.get("away_win"))
    xg = output.get("expected_goals") or {}
    scores = output.get("top_scores") or []
    quality = output.get("data_quality") or {}

    x1, x2, bottom = 64, 1016, y + 245
    draw.rounded_rectangle((x1, y, x2, bottom), radius=24, fill=COLORS["panel"], outline=COLORS["line"], width=2)
    draw.text((88, y + 22), str(fixture.get("kickoff_label") or "--:--"), font=font(27, True), fill=COLORS["accent"])
    title = f"{home_name}  vs  {away_name}"
    title_box = draw.textbbox((0, 0), title, font=font(38, True))
    draw.text(((1080 - (title_box[2] - title_box[0])) / 2, y + 18), title, font=font(38, True), fill=COLORS["ink"])

    labels = [(home_name, home, COLORS["home"]), ("平", draw_p, COLORS["draw"]), (away_name, away, COLORS["away"])]
    xs = (210, 540, 870)
    for x, (label, value, color) in zip(xs, labels):
        value_text = f"{value:.1f}%"
        box = draw.textbbox((0, 0), value_text, font=font(34, True))
        draw.text((x - (box[2] - box[0]) / 2, y + 72), value_text, font=font(34, True), fill=color)
        label_box = draw.textbbox((0, 0), label, font=font(21))
        draw.text((x - (label_box[2] - label_box[0]) / 2, y + 114), label, font=font(21), fill=COLORS["muted"])

    bar_x, bar_y, bar_w = 105, y + 150, 870
    total = max(1.0, home + draw_p + away)
    widths = [round(bar_w * home / total), round(bar_w * draw_p / total)]
    widths.append(bar_w - sum(widths))
    cursor = bar_x
    for width, color in zip(widths, (COLORS["home"], COLORS["draw"], COLORS["away"])):
        draw.rectangle((cursor, bar_y, cursor + width, bar_y + 18), fill=color)
        cursor += width

    score_text = " / ".join(str(item.get("score")) for item in scores[:3] if item.get("score")) or "-"
    detail = f"模型预期进球 {float(xg.get('home') or 0):.2f}-{float(xg.get('away') or 0):.2f}  ·  比分区间 {score_text}"
    draw.text((88, y + 181), detail, font=font(22), fill=COLORS["ink"])
    tag = observation_tag(home, draw_p, away, quality)
    draw.text((88, y + 214), tag, font=font(20), fill=COLORS["muted"])


def build_caption(payload: dict) -> str:
    lines = ["世界杯 6/21 赛前数据观察。", "", "这张图整理了四场比赛的模型概率、预期进球和高概率比分区间。", "模型只是基于当前数据做估计，不等于最终赛果。", "", "简单看下来："]
    summaries = [
        "荷兰 vs 瑞典：荷兰模型概率略高，但瑞典的近期比赛与球员榜信号需要保留。",
        "德国 vs 科特迪瓦：德国模型概率较高，1-1仍是重要比分路径。",
        "厄瓜多尔 vs 库拉索：模型差距明显，但首发未确认，结论需保守。",
        "突尼斯 vs 日本：日本模型概率较高，同时市场概率更谨慎。",
    ]
    lines.extend(summaries)
    lines.extend(["", "临场首发、伤停和状态变化都会影响结果。", "", *DISCLAIMER_LINES, "", "你觉得哪场最容易出意外？", "", "#世界杯 #足球 #赛前分析 #足球数据 #足球观察 #数据分析 #体育内容 #世界杯赛程"])
    return sanitize_publication_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one daily XHS football overview image.")
    parser.add_argument("--input", required=True, help="Daily predictions JSON")
    parser.add_argument("--out-dir", required=True)
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    rows = payload.get("rows") or []
    if not rows:
        raise SystemExit("No prediction rows found")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / "00_daily_overview.png"
    caption_path = out_dir / "caption.md"

    image = Image.new("RGB", CANVAS, COLORS["bg"])
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1080, 16), fill=COLORS["accent"])
    draw.text((64, 48), "世界杯 · 赛前数据观察", font=font(50, True), fill=COLORS["ink"])
    draw.text((64, 108), "6/21 · 四场模型估计", font=font(27), fill=COLORS["muted"])
    draw.text((905, 68), "九十九代目", font=font(22, True), fill=COLORS["accent"])

    for index, row in enumerate(rows[:4]):
        draw_match(draw, row, 165 + index * 258)

    draw.line((64, 1215, 1016, 1215), fill=COLORS["line"], width=2)
    footer = ["模型估计 ≠ 比赛结果", "仅做赛前数据观察，不构成任何建议", "临场首发、伤停、市场数据变化会影响判断"]
    for index, line in enumerate(footer):
        box = draw.textbbox((0, 0), line, font=font(22))
        draw.text(((1080 - (box[2] - box[0])) / 2, 1242 + index * 34), line, font=font(22), fill=COLORS["muted"])
    brand = "@九十九代目"
    box = draw.textbbox((0, 0), brand, font=font(29, True))
    draw.text(((1080 - (box[2] - box[0])) / 2, 1350), brand, font=font(29, True), fill=COLORS["accent"])

    image.save(image_path, quality=95)
    caption = build_caption(payload)
    assert_safe_publication_text(caption)
    caption_path.write_text(caption, encoding="utf-8")
    print(json.dumps({"image": str(image_path.resolve()), "caption": str(caption_path.resolve()), "matches": min(4, len(rows))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
