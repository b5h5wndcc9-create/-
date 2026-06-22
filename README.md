# Football Prediction Project

国家队足球比分预测和小红书赛前内容生成项目。核心流程包括 World Football Elo、Poisson/Dixon-Coles 比分矩阵、赛制/战意、体能、战术风格、近期 xG、实时赔率、新闻证据审查、回测和自动调参。

## 安装

```powershell
python -m pip install -r requirements.txt
scrapling install
```

第二条命令安装 Scrapling 动态页面采集所需的浏览器组件；只使用静态 HTTP 页面时可以暂不执行。

可选环境变量：

```powershell
$env:GEMINI_API_KEY="your_gemini_key"
$env:THE_ODDS_API_KEY="your_the_odds_api_key"
$env:API_FOOTBALL_KEY="your_api_football_key"
```

## 单场预测

```powershell
python scripts/worldcup_predictor.py Germany Brazil --neutral --pretty
```

如果 World Football Elo 找不到球队，默认直接报错，不会静默使用 1600。可手动输入 Elo：

```powershell
python scripts/worldcup_predictor.py TeamA TeamB --home-elo 1750 --away-elo 1680 --neutral --pretty
```

只有显式允许时才使用默认 Elo：

```powershell
python scripts/worldcup_predictor.py UnknownTeam Brazil --neutral --allow-default-elo --pretty
```

## 一键生成预测和小红书草稿

```powershell
python scripts/one_click_predict.py Germany Brazil --neutral --news-engine async-llm --pretty
```

新闻/Gemini 只写入 report、可信事件审计和 shadow 数值候选，不直接修改正式 Elo/xG。`--news-impact conservative` 仅为 CLI 兼容保留，当前同样按 shadow-only 执行。

## 接入最新首发、伤停、近期 xG 和实时赔率

实时赔率：设置 `THE_ODDS_API_KEY` 后会自动读取 The-Odds-API 的欧赔，并输出：

- `market_implied_probabilities`
- `blended_probabilities`
- `market_value_analysis`
- `data_quality.odds_status`

官方首发/伤停：设置 `API_FOOTBALL_KEY` 后，一键脚本会尝试按比赛日期自动匹配 API-Football fixture；也可以手动传 fixture id。

```powershell
python scripts/one_click_predict.py Germany Brazil --neutral --news-engine async-llm --api-football-date 2026-06-17 --pretty
```

```powershell
python scripts/one_click_predict.py Germany Brazil --neutral --api-football-fixture 123456 --pretty
```

近期 xG：使用 `scripts/recent_xg.example.json` 的格式维护滚动 xG 文件。

```powershell
python scripts/one_click_predict.py Germany Brazil --neutral --recent-xg-file scripts/recent_xg.example.json --pretty
```

也可以让 Scrapling 从经过授权和字段复核的公开 xG 页面生成同一格式。先复制
`scripts/scrapling_xg_source.example.json`，填写真实来源、CSS selectors，并在检查 robots.txt、服务条款和字段定义后将
`authorized` 改为 `true`：

```powershell
python scripts/scrape_recent_xg.py `
  --config scripts/scrapling_xg_source.json `
  --output scripts/recent_xg.scrapling.json `
  --pretty
```

一键预测可在运行前自动采集，并把生成文件保存在本次运行目录：

```powershell
python scripts/one_click_predict.py Germany Brazil --neutral `
  --scrapling-xg-config scripts/scrapling_xg_source.json `
  --recent-xg-file scripts/recent_xg.latest.json `
  --pretty
```

`--recent-xg-file` 在这里是采集失败时的回退。Scrapling 不会推测缺失 xG；来源无效、selector 失效、球队别名无法匹配时，
会记录 `scrapling_xg.status` 和错误，并保留原有文件或标记为缺失。动态页面将 `fetcher` 设为 `dynamic`；只有确认授权后才可
同时设置 `fetcher: "stealthy"` 和 `allow_stealthy: true`。

采集当前世界杯 12 个小组、48 支球队的排名、赛果和进失球数据：

```powershell
python scripts/scrape_worldcup_team_data.py --pretty
```

该命令先检查来源的 `robots.txt`，然后使用 Scrapling 抓取并生成：

- `scripts/worldcup_team_data.latest.json`
- `scripts/worldcup_team_data.latest.csv`
- `scripts/worldcup_team_data.latest.md`

当前来源不提供 xG，因此产物中的 `xg_for/xg_against` 保持 `null`，不能作为 `recent_xg` 输入；小组排名、比赛场次、胜平负和
进失球可作为赛制与战意复核信息。

`one_click_predict.py` 和 `predict_today_matches.py` 现在默认会在每场预测前钻取主客队数据。缓存超过 15 分钟时自动刷新，
只把匹配到的两队积分榜信息送入保守的 `competition_table_context` 调整层，并在 `worldcup_team_data` 中记录来源、命中状态和
刷新错误。手工 context 仍拥有最高优先级。

```powershell
python scripts/one_click_predict.py Germany Brazil --worldcup-team-data-cache-hours 1 --pretty
python scripts/predict_today_matches.py --no-worldcup-team-data
```

也可以临时手输：

```powershell
python scripts/one_click_predict.py Germany Brazil --neutral `
  --home-recent-xg-for 2.05 --home-recent-xg-against 0.92 --home-recent-xg-matches 6 --home-recent-xg-source "manual last 6" `
  --away-recent-xg-for 1.88 --away-recent-xg-against 0.84 --away-recent-xg-matches 6 --away-recent-xg-source "manual last 6" `
  --pretty
```

输出里重点看：

- `api_football_status`: `missing_key` / `fixture_not_found` / `auto_fixture` / `explicit_fixture`
- `api_football_fixture`: 匹配到的 fixture id
- `recent_xg_input_status`: `missing` / `loaded` / `file_error` / `scrapling` / `scrapling_partial` / `scrapling_no_match` / `cli`
- `scrapling_xg.status`: `not_requested` / `loaded` / `error_fallback` / `error`
- `data_quality.lineup_status`
- `data_quality.injury_status`
- `data_quality.recent_xg_status`
- `data_quality.odds_status`

## Context File

校验 context：

```powershell
python scripts/validate_context.py scripts/match_context.example.json --pretty
```

支持字段：

- `rest_days`: 休息天数，数字。
- `playstyle`: `balanced` / `possession` / `low_block` / `high_press` / `counter_attack`。
- `playstyle_confidence`: `low` / `medium` / `high`。
- `playstyle_evidence`: 战术证据。缺少证据时，战术修正会降权或退回 `balanced`。
- `recent_xg_for`: 近期场均进攻 xG。
- `recent_xg_against`: 近期场均被创造 xG。
- `recent_xg_matches`: 近期 xG 样本场次，正整数。
- `recent_xg_source`: 近期 xG 来源说明。
- `motivation` / `motivation_status`: `normal`、`must_win`、`draw_enough`、`already_qualified`、`rotation`、`heavy_rotation`、`eliminated`、`low_motivation` 等。
- `market_value_eur` / `squad_market_value_eur` / `player_status[].market_value_eur`: 欧元身价数字。

旧字段 `recent_true_xg` 仍兼容，但新输入建议使用 `recent_xg_for/recent_xg_against/recent_xg_matches/recent_xg_source`。

## API-Football 预测闭环

窗口服务只使用 API-Football，不读取或刷新小红书。重复执行时，它只在 T-15 窗口且双方首发均确认后重跑一次；比赛完赛后写入赛果、单场 xG、红牌和双概率评估账本。

```powershell
python scripts/api_football_workflow_service.py --date 2026-06-22 --pretty
```

也可以只执行完赛采集：

```powershell
python scripts/api_football_postmatch.py --date 2026-06-22 --pretty
```

输出：

- `scripts/api_football_postmatch.latest.json`：不会用赛后结果重算赛前预测，只评估已有不可变快照。
- `scripts/api_football_recent_xg.latest.json`：按球队聚合最近 6 场已完赛 API-Football xG。
- 评估分别报告纯模型校准概率和有市场赔率时的混合概率。
- 分别报告 T-1、T-75、T-15 快照表现、热门置信区间校准，以及近期 xG、首发和赔率覆盖分层。
- 少于 30 场仅观察；少于 100 场不进入调参审查；永不自动调参。

## 回测和调参

```powershell
python scripts/backtest_predictor.py --source latest --limit 100 --pretty
python scripts/backtest_predictor.py --source latest --limit 100 --ablation --pretty
python scripts/tune_model_params.py --source latest --pretty
```

体能修正当前为影子候选，生产预测保留候选 Elo 变化但权重为 `0.0`。`--ablation` 会显式比较无体能生产基线和体能候选；实验调参只有传入 `--include-fatigue-shadow` 才会使用体能候选。

调参默认要求至少 300 场、其中至少 60 场作为时间顺序验证集。小样本只允许实验：

```powershell
python scripts/tune_model_params.py --source latest --limit 100 --allow-small-sample --pretty
```

调参会输出 `best_params.json`。小样本输出会保留 `promotion_eligible: false`，不能直接替换生产参数。

## 输出结构

正式预测 JSON 至少包含：

- `raw_probabilities`
- `calibrated_probabilities`
- `market_implied_probabilities`
- `blended_probabilities`
- `data_quality`
- `score_recommendation`

所有结果统一使用以下比分格式：

- `primary_score`：概率最高的一个首选比分。
- `alternative_scores`：按概率排序的三个次选比分。
- `special_attention`：自动标注重点防平、比分扩大路径以及首发、近期 xG、赔率缺失。
- `attention_level`：`常规`、`注意` 或 `重点`。

`data_quality` 示例：

```json
{
  "elo_status": "resolved",
  "recent_xg_status": "available",
  "lineup_status": "confirmed",
  "injury_status": "available",
  "odds_status": "available",
  "news_status": "review_only",
  "confidence_grade": "A"
}
```

当模型与市场的最高概率方向不一致时，`confidence_grade` 最高为 `C`；这只降低审查等级，不修改模型概率或最终倾向。

每次预测同时输出 `publication_status`：

- `publishable`：数据覆盖和方向一致性达到发布门槛。
- `review_required`：必须人工复核。
- `draft_only`：实时数据层缺失，只保留内部草稿。

`parameter_audit` 会记录实际参数来源和 SHA-256，确保一键、批量和直接预测使用同一套配置。

## 小红书风控

小红书草稿避免使用“稳、必出、包中、价值投注、值得买、赔率漏洞”等表达。推荐使用：

- 模型倾向
- 防冷路径
- 赔率与模型存在分歧
- 仅做赛前数据复盘，不构成任何建议
