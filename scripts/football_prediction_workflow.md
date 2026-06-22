# Football Prediction Workflow

## Install

```bash
python -m pip install -r requirements.txt
```

## Single Match

```bash
python scripts/worldcup_predictor.py Germany Brazil --neutral --pretty
```

Use a model parameter file:

```bash
python scripts/worldcup_predictor.py Germany Brazil --neutral --params-file configs/model_params_default.json --pretty
```

If Elo cannot resolve a team, provide manual Elo:

```bash
python scripts/worldcup_predictor.py UnknownTeam Brazil --neutral --home-elo 1600 --away-elo 1900 --pretty
```

Only when explicitly accepted, allow default Elo:

```bash
python scripts/worldcup_predictor.py UnknownTeam Brazil --neutral --allow-default-elo --pretty
```

## One-Click Xiaohongshu Draft

```bash
python scripts/one_click_predict.py Germany Brazil --neutral --news-engine async --pretty
```

Gemini extraction:

```bash
python scripts/one_click_predict.py Germany Brazil --neutral --news-engine async-llm --pretty
```

By default, `--news-impact review-only` keeps news and Gemini output as evidence only. Use `--news-impact conservative` only after accepting headline-level automatic adjustments.

## Context Validation

```bash
python scripts/validate_context.py scripts/match_context.example.json --pretty
```

Supported context fields include:

- `rest_days`
- `playstyle`
- `recent_xg_for`
- `recent_xg_against`
- `recent_xg_matches`
- `recent_xg_source`
- `motivation` / `motivation_status`
- `squad_market_value_eur`
- `player_status[].market_value_eur`

Legacy `recent_true_xg` remains supported, but new inputs should use the richer recent xG fields.

## Daily Fixtures

```bash
python scripts/predict_tomorrow_matches.py --date 2026-06-17 --news-engine async --news-impact review-only --pretty
```

## Backtest

```bash
python scripts/backtest_predictor.py --source latest --limit 100 --pretty
```

## FotMob World Cup xG Shadow Pipeline

Collect current tournament xG/xGA and completed match-level history:

```bash
python scripts/fotmob_worldcup_xg.py --history-out scripts/fotmob_worldcup_match_xg.latest.json --pretty
```

The current snapshot is written to `scripts/fotmob_worldcup_xg.latest.json`.
It uses canonical team codes from `scripts/worldcup_team_provider_ids.json` and
is attached to prediction artifacts as `fotmob_xg_shadow`. Shadow data has
`applied_to_model=false` and `model_weight=0.0`; it does not replace rolling
`recent_xg` or alter production probabilities.

Daily prediction runs create immutable checkpoint files under
`scripts/prediction_snapshots/<date>/<match>/<stage>/`. Automatic stages are
T-1, T-75, and T-15; an explicit stage can be used for controlled reruns:

```bash
python scripts/predict_today_matches.py --date 2026-06-21 --snapshot-stage t_minus_75 --pretty
```

Run the chronological no-leakage shadow ablation:

```bash
python scripts/backtest_fotmob_xg_shadow.py --minimum-samples 60 --pretty
```

The production weight remains zero unless the untouched validation segment
improves both Log Loss and Brier and the minimum sample gate is satisfied.

## Publishing Notes

Use cautious wording:

- 模型倾向
- 防冷路径
- 赔率与模型存在分歧
- 仅做赛前数据复盘，不构成任何建议

Avoid absolute claims such as 稳、必出、包中、价值投注、值得买、赔率漏洞.
