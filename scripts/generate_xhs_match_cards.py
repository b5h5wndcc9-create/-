#!/usr/bin/env python3
"""Generate Xiaohongshu card packs from one-click prediction runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import worldcup_predictor as predictor
from prediction_contract import preferred_probabilities
from xhs_publish_safety import (
    DISCLAIMER_LINES,
    PROHIBITED_OUTPUT_TERMS,
    assert_safe_publication_text,
    publication_copy,
    publish_level,
    sanitize_publication_text,
    uncertainty_copy,
)


CANVAS = (1080, 1440)
MARGIN = 72
CARD_RADIUS = 26
COLORS = {
    "bg": "#f7f3ea",
    "ink": "#172026",
    "muted": "#5f6c72",
    "line": "#d7cdbd",
    "panel": "#fffaf1",
    "accent": "#0f766e",
    "accent2": "#b45309",
    "warn": "#9f1239",
}
FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
BOLD_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]
OUTCOME_LABELS = {
    "home_win": "主胜",
    "draw": "平局",
    "away_win": "客胜",
}
BANNED_WORDS = PROHIBITED_OUTPUT_TERMS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate 1080x1440 Xiaohongshu football cards.")
    parser.add_argument("--predictions-dir", default=str(Path(__file__).resolve().parent / "predictions"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "xhs_match_posts"))
    parser.add_argument("--match-keys", nargs="*", help="Match key filters used when --run-dirs is omitted.")
    parser.add_argument("--run-dirs", nargs="*", help="Explicit one-click run directories.")
    return parser.parse_args()


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in BOLD_FONT_CANDIDATES if bold else FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def text_width(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont) -> int:
    box = draw.textbbox((0, 0), text, font=fnt)
    return box[2] - box[0]


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.ImageFont, width: int) -> list[str]:
    lines: list[str] = []
    for raw in str(text).splitlines() or [""]:
        line = ""
        for ch in raw:
            candidate = line + ch
            if line and text_width(draw, candidate, fnt) > width:
                lines.append(line)
                line = ch
            else:
                line = candidate
        lines.append(line)
    return lines


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    fnt: ImageFont.ImageFont,
    fill: str,
    width: int,
    line_gap: int = 10,
) -> int:
    x, y = xy
    line_h = fnt.size + line_gap if hasattr(fnt, "size") else 32
    for line in wrap_text(draw, text, fnt, width):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += line_h
    return y


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = COLORS["panel"]) -> None:
    draw.rounded_rectangle(box, radius=CARD_RADIUS, fill=fill, outline=COLORS["line"], width=2)


def base_card(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", CANVAS, COLORS["bg"])
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, CANVAS[0], 18), fill=COLORS["accent"])
    draw.text((MARGIN, 58), title, font=font(58), fill=COLORS["ink"])
    draw_wrapped(draw, (MARGIN, 136), subtitle, font(30), COLORS["muted"], CANVAS[0] - 2 * MARGIN)
    return img, draw


def slugify(value: str) -> str:
    slug = re.sub(r"[^\w\u4e00-\u9fff]+", "_", value.strip(), flags=re.UNICODE)
    return re.sub(r"_+", "_", slug).strip("_") or "match"


def load_metadata() -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    for row in predictor.load_team_metadata().get("teams", []):
        for value in [
            row.get("code"),
            row.get("english_name"),
            row.get("chinese_name"),
            row.get("news_search_name"),
            *(row.get("aliases") or []),
        ]:
            if value:
                lookup[str(value).strip().lower()] = row
    return lookup


def display_team(name: str, metadata: dict[str, dict]) -> str:
    row = metadata.get(str(name).strip().lower())
    return row.get("chinese_name") if row and row.get("chinese_name") else name


def pct_value(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value) * 100 if value <= 1 else float(value)
    try:
        return float(str(value).replace("%", ""))
    except Exception:
        return 0.0


def probability_rows(prediction: dict) -> list[tuple[str, str, float]]:
    probs = preferred_probabilities(prediction)
    rows = []
    for key in ("home_win", "draw", "away_win"):
        value = probs.get(key, "N/A")
        rows.append((key, str(value), pct_value(value)))
    return rows


def top_outcome(prediction: dict, home: str, away: str) -> tuple[str, str]:
    rows = probability_rows(prediction)
    if not rows:
        return "模型倾向待定", "N/A"
    key, label_value, _ = max(rows, key=lambda item: item[2])
    label = {"home_win": home, "draw": "平局", "away_win": away}.get(key, "待定")
    return label, label_value


def load_run(run_dir: Path) -> dict:
    prediction_path = run_dir / "prediction.json"
    if not prediction_path.exists():
        raise FileNotFoundError(f"prediction.json not found in {run_dir}")
    prediction = json.loads(prediction_path.read_text(encoding="utf-8-sig"))
    return {"run_dir": run_dir, "prediction": prediction}


def latest_runs(predictions_dir: Path, match_keys: list[str] | None) -> list[Path]:
    if not predictions_dir.exists():
        return []
    dirs = [path for path in predictions_dir.iterdir() if path.is_dir() and (path / "prediction.json").exists()]
    dirs.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    if not match_keys:
        return dirs[:6]
    selected: list[Path] = []
    lowered = [item.lower() for item in match_keys]
    for path in dirs:
        haystack = path.name.lower()
        if any(key in haystack for key in lowered):
            selected.append(path)
    return selected


def team_names(prediction: dict, metadata: dict[str, dict]) -> tuple[str, str]:
    teams = prediction.get("teams") if isinstance(prediction.get("teams"), dict) else {}
    home = str(teams.get("home") or "")
    away = str(teams.get("away") or "")
    if (not home or not away) and isinstance(prediction.get("match"), str):
        parts = re.split(r"\s+vs\s+", prediction["match"], flags=re.IGNORECASE, maxsplit=1)
        if len(parts) == 2:
            home, away = parts[0].strip(), parts[1].strip()
    home = home or "主队"
    away = away or "客队"
    return display_team(home, metadata), display_team(away, metadata)


def centered_text(draw: ImageDraw.ImageDraw, y: int, text: str, fnt: ImageFont.ImageFont, fill: str) -> None:
    draw.text(((CANVAS[0] - text_width(draw, text, fnt)) / 2, y), text, font=fnt, fill=fill)


def display_match_date(prediction: dict) -> str:
    context = prediction.get("context_adjustments") or {}
    manual = context.get("manual_context") or {}
    match = manual.get("match") or {}
    raw = str(match.get("xhs_date") or "").strip()
    if re.fullmatch(r"\d{8}", raw):
        return f"{int(raw[4:6])}/{int(raw[6:8])}"
    return "赛前"


def team_evidence(prediction: dict, side: str, team: str) -> list[tuple[str, str]]:
    inputs = prediction.get("inputs") or {}
    expected = prediction.get("expected_goals") or {}
    context = prediction.get("context_adjustments") or {}
    table = (context.get("competition_table_context") or {}).get(side) or {}
    standings = (table.get("details") or {}).get("standings") or {}
    elo = inputs.get(f"{side}_elo")
    xg = expected.get(side)
    position = standings.get("position")
    points = standings.get("points")
    goal_difference = standings.get("goal_difference")
    first = f"小组第{position or '?'}，{points if points is not None else '?'}分，净胜球{goal_difference:+g}" if isinstance(goal_difference, (int, float)) else f"小组第{position or '?'}，积分{points if points is not None else '?'}"
    second = f"Elo {elo:.0f}；模型预期进球 {xg:.2f}" if isinstance(elo, (int, float)) and isinstance(xg, (int, float)) else "基础实力与进攻效率进入模型"
    return [(team, first), (team, second)]


def risk_copy(prediction: dict) -> tuple[str, str]:
    return uncertainty_copy(prediction)


def card_reference_summary(pack_dir: Path, prediction: dict, home: str, away: str) -> None:
    img = Image.new("RGB", CANVAS, "#f8f7f3")
    draw = ImageDraw.Draw(img)
    blue, grey, red = "#2878d0", "#9da1a6", "#e04b3f"
    workflow = prediction.get("workflow") or {}
    wc = workflow.get("worldcup_team_data") or {}
    group = ((wc.get("home") or {}).get("group") or "-")

    draw.text((72, 66), "世界杯 · 赛前数据观察", font=font(34, True), fill="#1769aa")
    right = f"{group}组 · {display_match_date(prediction)}"
    draw.text((CANVAS[0] - 72 - text_width(draw, right, font(25)), 73), right, font=font(25), fill="#8a8d91")
    draw.line((72, 126, CANVAS[0] - 72, 126), fill="#deddd8", width=2)

    centered_text(draw, 185, f"{home}  vs  {away}", font(54, True), "#111315")
    probs = probability_rows(prediction)
    labels = [home, "平", away]
    colors = [blue, grey, red]
    centers = [225, 540, 855]
    for center, (_, _, value), label, color in zip(centers, probs, labels, colors):
        pct = f"{round(value):.0f}%"
        draw.text((center - text_width(draw, pct, font(46, True)) / 2, 300), pct, font=font(46, True), fill=color)
        shown = label if len(label) <= 7 else label[:7] + "…"
        draw.text((center - text_width(draw, shown, font(26)) / 2, 364), shown, font=font(26), fill="#54575a")

    bar_x, bar_y, bar_w, bar_h = 126, 420, 828, 35
    cursor = bar_x
    for (_, _, value), color in zip(probs, colors):
        segment = round(bar_w * value / 100)
        draw.rectangle((cursor, bar_y, cursor + segment, bar_y + bar_h), fill=color)
        cursor += segment

    centered_text(draw, 475, "概率仅代表当前数据下的模型估计", font(22), "#a0a0a0")
    centered_text(draw, 510, "高概率比分区间", font(24), "#888b8d")
    scores = (prediction.get("top_scores") or [])[:3]
    for index in range(3):
        x1 = 215 + index * 235
        x2 = x1 + 200
        row = scores[index] if index < len(scores) else {"score": "-", "probability": "-"}
        draw.rectangle((x1, 540, x2, 608), fill="#fffefa", outline="#d8d7d2", width=2)
        score = str(row.get("score", "-"))
        draw.text(((x1 + x2 - text_width(draw, score, font(31, True))) / 2, 555), score, font=font(31, True), fill="#111315")
        prob = str(row.get("probability", ""))
        draw.text(((x1 + x2 - text_width(draw, prob, font(22))) / 2, 620), prob, font=font(22), fill="#999999")

    centered_text(draw, 692, "——  积分 · 实力 · 榜单信号  ——", font(24), "#888b8d")
    evidence = team_evidence(prediction, "home", home) + team_evidence(prediction, "away", away)
    y = 760
    for team, text_value in evidence:
        color = blue if team == home else red
        draw.text((138, y), team, font=font(25, True), fill=color)
        draw_wrapped(draw, (320, y), text_value, font(24), "#3c3f41", 620, 8)
        y += 76

    stars, risk = risk_copy(prediction)
    centered_text(draw, 1055, f"比赛不确定性：{stars}", font(29, True), "#e7a62b")
    centered_text(draw, 1105, f"比赛标签：{risk}", font(24), "#777a7d")
    quality = prediction.get("data_quality") or {}
    level = publish_level(quality.get("confidence_grade"))
    centered_text(draw, 1150, f"数据等级 {quality.get('confidence_grade', 'C')} · publish_level={level}", font(22), "#8c8c8c")

    draw.line((105, 1250, CANVAS[0] - 105, 1250), fill="#deddd8", width=2)
    centered_text(draw, 1275, DISCLAIMER_LINES[0], font(23), "#8e8e8e")
    centered_text(draw, 1310, DISCLAIMER_LINES[1], font(23), "#8e8e8e")
    centered_text(draw, 1345, DISCLAIMER_LINES[2], font(23), "#8e8e8e")
    centered_text(draw, 1365, "@九十九代目", font(27, True), "#2b75b7")
    img.save(pack_dir / "00_reference_summary.png")


def draw_probability_bars(draw: ImageDraw.ImageDraw, prediction: dict, x: int, y: int, width: int) -> int:
    label_font = font(30)
    value_font = font(30)
    bar_h = 38
    for key, label_value, value in probability_rows(prediction):
        label = OUTCOME_LABELS[key]
        draw.text((x, y), label, font=label_font, fill=COLORS["ink"])
        draw.text((x + width - 110, y), label_value, font=value_font, fill=COLORS["ink"])
        y += 48
        draw.rounded_rectangle((x, y, x + width, y + bar_h), radius=18, fill="#eadfce")
        fill_w = int(width * max(0, min(value, 100)) / 100)
        draw.rounded_rectangle((x, y, x + fill_w, y + bar_h), radius=18, fill=COLORS["accent"])
        y += 68
    return y


def card_cover(pack_dir: Path, prediction: dict, home: str, away: str) -> None:
    lead, prob = top_outcome(prediction, home, away)
    quality = prediction.get("data_quality") or {}
    level = publish_level(quality.get("confidence_grade"))
    _, cover_line = publication_copy(level, lead, prob)
    top_score = (prediction.get("top_scores") or [{}])[0].get("score", "待定")
    img, draw = base_card("赛前数据观察", f"{home} vs {away}")
    draw.text((MARGIN, 272), "模型估计", font=font(36), fill=COLORS["muted"])
    draw_wrapped(draw, (MARGIN, 330), cover_line, font(62), COLORS["ink"], CANVAS[0] - 2 * MARGIN)
    panel(draw, (MARGIN, 560, CANVAS[0] - MARGIN, 800))
    draw.text((MARGIN + 36, 610), "比分区间", font=font(36), fill=COLORS["muted"])
    draw.text((MARGIN + 36, 672), str(top_score), font=font(88), fill=COLORS["accent"])
    draw_wrapped(
        draw,
        (MARGIN, 940),
        "\n".join(DISCLAIMER_LINES),
        font(34),
        COLORS["muted"],
        CANVAS[0] - 2 * MARGIN,
        14,
    )
    img.save(pack_dir / "01_cover.png")


def card_model(pack_dir: Path, prediction: dict, home: str, away: str) -> None:
    img, draw = base_card("模型概率展示", f"{home} vs {away}")
    y = draw_probability_bars(draw, prediction, MARGIN, 260, CANVAS[0] - 2 * MARGIN)
    xg = prediction.get("expected_goals") or {}
    panel(draw, (MARGIN, y + 30, CANVAS[0] - MARGIN, y + 260))
    draw.text((MARGIN + 36, y + 78), "预期进球", font=font(34), fill=COLORS["muted"])
    draw.text((MARGIN + 36, y + 138), f"{xg.get('home', 'N/A')} - {xg.get('away', 'N/A')}", font=font(64), fill=COLORS["ink"])
    top_scores = " / ".join(f"{row.get('score')} {row.get('probability')}" for row in (prediction.get("top_scores") or [])[:4])
    draw_wrapped(draw, (MARGIN, y + 340), f"高概率比分区间：{top_scores or '待定'}", font(32), COLORS["muted"], CANVAS[0] - 2 * MARGIN)
    draw_wrapped(draw, (MARGIN, y + 430), DISCLAIMER_LINES[0], font(28), COLORS["muted"], CANVAS[0] - 2 * MARGIN)
    img.save(pack_dir / "02_model.png")


def card_live_data(pack_dir: Path, prediction: dict, home: str, away: str) -> None:
    img, draw = base_card("数据完整度", f"{home} vs {away}")
    quality = prediction.get("data_quality") or {}
    rows = [
        ("recent xG", quality.get("recent_xg_status", "missing")),
        ("params", quality.get("params_status", "default")),
        ("probability", quality.get("probability_status", "raw")),
        ("news", quality.get("news_status", prediction.get("news_status", "missing"))),
        ("grade", quality.get("confidence_grade", "C")),
    ]
    y = 270
    for label, value in rows:
        panel(draw, (MARGIN, y, CANVAS[0] - MARGIN, y + 108), "#fffdf8")
        draw.text((MARGIN + 30, y + 34), label, font=font(30), fill=COLORS["muted"])
        draw.text((CANVAS[0] - MARGIN - 320, y + 30), str(value), font=font(34), fill=COLORS["ink"])
        y += 128
    market = prediction.get("market_implied_probabilities")
    if market:
        draw_wrapped(
            draw,
            (MARGIN, y + 40),
            f"市场数据隐含概率：主胜 {market.get('home_win')} / 平局 {market.get('draw')} / 客胜 {market.get('away_win')}",
            font(32),
            COLORS["muted"],
            CANVAS[0] - 2 * MARGIN,
        )
        y += 130
    draw_wrapped(draw, (MARGIN, y + 30), "市场数据与模型存在分歧时，仅作比赛不确定性观察。", font(34), COLORS["accent2"], CANVAS[0] - 2 * MARGIN)
    img.save(pack_dir / "03_live_data.png")


def card_risk(pack_dir: Path, prediction: dict, home: str, away: str) -> None:
    img, draw = base_card("低概率路径", f"{home} vs {away}")
    multi = prediction.get("multi_factor_view") or {}
    paths = multi.get("upset_or_resistance_paths") or []
    y = 270
    if not paths:
        paths = [{"score": "低比分", "probability": "待定"}, {"score": "平局", "probability": "待定"}]
    for row in paths[:4]:
        panel(draw, (MARGIN, y, CANVAS[0] - MARGIN, y + 124), "#fffdf8")
        draw.text((MARGIN + 34, y + 36), str(row.get("score", "路径")), font=font(42), fill=COLORS["ink"])
        draw.text((CANVAS[0] - MARGIN - 180, y + 42), str(row.get("probability", "")), font=font(32), fill=COLORS["muted"])
        y += 150
    draw_wrapped(
        draw,
        (MARGIN, y + 40),
        "临场阵容、体能和赛制动机会影响比分区间。发布前需要复核首发、伤停和市场数据变化。",
        font(34),
        COLORS["muted"],
        CANVAS[0] - 2 * MARGIN,
    )
    img.save(pack_dir / "04_risk.png")


def safe_caption(text: str) -> str:
    cleaned = sanitize_publication_text(text)
    assert_safe_publication_text(cleaned)
    return cleaned


def build_caption(prediction: dict, home: str, away: str) -> str:
    lead, prob = top_outcome(prediction, home, away)
    top_scores = " / ".join(f"{row.get('score')}({row.get('probability')})" for row in (prediction.get("top_scores") or [])[:4])
    quality = prediction.get("data_quality") or {}
    level = publish_level(quality.get("confidence_grade"))
    lead_line, _ = publication_copy(level, lead, prob)
    probs = preferred_probabilities(prediction)
    caption = f"""世界杯赛前数据观察。

这组图整理了 {home} vs {away} 的模型概率、预期进球和高概率比分区间。
需要注意的是，模型只是基于现有数据做估计，不等于最终赛果。

简单看下来：
{home} vs {away}：{lead_line}
概率展示：主胜 {probs.get('home_win', 'N/A')} / 平局 {probs.get('draw', 'N/A')} / 客胜 {probs.get('away_win', 'N/A')}
高概率比分区间：{top_scores or '待定'}
数据完整度：{quality.get('confidence_grade', 'C')}，publish_level={level}

这类图更适合当作赛前信息整理来看。
临场首发、伤停、状态变化都会影响结果。

{DISCLAIMER_LINES[0]}
{DISCLAIMER_LINES[1]}
{DISCLAIMER_LINES[2]}

你觉得哪场最容易出意外？

#世界杯 #足球 #赛前分析 #足球数据 #足球观察 #数据分析 #体育内容 #世界杯赛程
"""
    return safe_caption(caption)


def validate_safe_outputs(pack_dir: Path) -> None:
    caption_path = pack_dir / "caption.md"
    if not caption_path.exists():
        return
    text = caption_path.read_text(encoding="utf-8")
    assert_safe_publication_text(text)


def build_pack(run: dict, out_dir: Path, metadata: dict[str, dict]) -> dict:
    prediction = run["prediction"]
    home, away = team_names(prediction, metadata)
    pack_dir = out_dir / slugify(f"{home}_vs_{away}")
    pack_dir.mkdir(parents=True, exist_ok=True)
    for obsolete_name in ("01_cover.png", "02_model.png", "03_live_data.png", "04_risk.png"):
        obsolete_path = pack_dir / obsolete_name
        if obsolete_path.exists():
            obsolete_path.unlink()
    card_reference_summary(pack_dir, prediction, home, away)
    (pack_dir / "caption.md").write_text(build_caption(prediction, home, away), encoding="utf-8")
    level = publish_level((prediction.get("data_quality") or {}).get("confidence_grade"))
    (pack_dir / "publication.json").write_text(
        json.dumps({"publish_level": level}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (pack_dir / "source_run.txt").write_text(str(run["run_dir"].resolve()), encoding="utf-8")
    validate_safe_outputs(pack_dir)
    return {
        "match": f"{home} vs {away}",
        "run_dir": str(run["run_dir"].resolve()),
        "out_dir": str(pack_dir.resolve()),
        "publish_level": level,
        "files": [str((pack_dir / name).resolve()) for name in ("00_reference_summary.png", "caption.md", "publication.json")],
    }


def write_index(out_dir: Path, packs: list[dict]) -> None:
    lines = [f"# XHS Match Cards", "", f"- generated_at: {datetime.now().isoformat(timespec='seconds')}", ""]
    for pack in packs:
        lines.extend([f"## {pack['match']}", "", f"- dir: {pack['out_dir']}", ""])
        for file_path in pack["files"]:
            lines.append(f"- {file_path}")
        lines.append("")
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(path) for path in args.run_dirs] if args.run_dirs else latest_runs(Path(args.predictions_dir), args.match_keys)
    metadata = load_metadata()
    packs = [build_pack(load_run(path), out_dir, metadata) for path in run_dirs]
    write_index(out_dir, packs)
    print(json.dumps({"out_dir": str(out_dir.resolve()), "packs": packs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
