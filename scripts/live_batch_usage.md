# 今日比赛批量预测与小红书图文

推荐使用 bundled Python，避免 Windows Store alias 干扰：

```powershell
$py="C:\Users\DINGYAXIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
```

检查 API-Football 是否已接入：

```powershell
.\scripts\setup_api_football_key.ps1 -Key "your_api_football_key"
& $py scripts/predict_today_matches.py --date 2026-06-17 --source api-football --limit 3 --pretty
```

正式跑今日国家队比赛批量预测，并自动生成小红书图文：

```powershell
& $py scripts/predict_today_matches.py `
  --date 2026-06-17 `
  --source auto `
  --timezone Asia/Shanghai `
  --news-engine async `
  --recent-xg-file scripts/recent_xg.example.json `
  --generate-xhs `
  --pretty
```

输出重点：

- `api_football_key_status`: `configured` 表示 key 已被脚本读到。
- `fixture_source`: `api-football` 表示按 API-Football 今日 fixtures 批量跑；没有 key 或无可用国家队 fixture 时退回 `world-elo`。
- `report`: 今日批量预测 Markdown 汇总。
- `json`: 今日批量预测完整 JSON。
- `xhs_cards.out_dir`: 可发布小红书图片包目录，内含每场 4 张图和 `caption.md`。

也可以对已有单场预测目录手动生成小红书图片：

```powershell
& $py scripts/generate_xhs_match_cards.py --run-dirs scripts/predictions/20260617_180011_421582_Germany_vs_Brazil
```

## FotMob fallback

When `API_FOOTBALL_KEY` is missing or API-Football cannot match the fixture,
the scripts now try FotMob's free unofficial endpoints for lineups and injuries.

Key statuses:

- `api_football_status = fotmob_match`: FotMob matched the fixture.
- `api_football_status = missing_key_fotmob_not_found`: no API-Football key and FotMob did not match the fixture.
- `data_quality.lineup_status = predicted`: FotMob returned predicted lineups, not confirmed official lineups.
- `data_quality.lineup_status = confirmed`: the source indicates confirmed lineups.

Disable FotMob fallback:

```powershell
& $py scripts/predict_today_matches.py --date 2026-06-17 --no-fotmob --pretty
```
