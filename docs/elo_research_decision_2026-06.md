# Elo 路径研究结论与生产冻结决策

## 一、研究范围

- `replay_elo_v1`
- 历史 Tier A `replay_elo_only` cohort
- 静态 Elo overlap audit
- 不包含赔率、首发概率、近期 xG、球员影响等特征

## 二、关键结果

- 有效 Tier A 独立样本数：340
- walk-forward fold 数：327
- 赛事类型与样本量：
  - `nations_league`: 124
  - `world_cup_qualifier`: 97
  - `euro`: 92
  - `national_team_competition`: 27
- Elo-only 基线：
  - Log Loss: 1.05598
  - Brier: 0.63793
  - 命中率: 48.01%
- extra Elo comparator 差异：
  - conservative: Log Loss -0.00122，Brier -0.00098，命中率 +0.00
  - strong: Log Loss -0.00354，Brier -0.00283，命中率 +0.00
- bootstrap 结论：比较器差异很小，区间重叠，不能证明额外 Elo 强化稳定恶化。

## 三、静态路径归类

- 1 条核心 Elo 主干：
  `Elo input -> elo_diff -> xG share -> W/D/L`
- 可能叠加支路：
  - `mismatch_boost`
  - `favorite_late_goal_boost`
  - `home_advantage_elo`
  - `market_value_context_delta`
  - `standings/scorer/assist_context_adjustments`
- 调参网格仅标记为参数风险，不计入运行时路径。

## 四、正式决定

- 生产模型保持不动
- 不修改 `expected_goals()`
- 不修改 `mismatch_boost`
- 不执行 `mismatch_boost` shadow-disable
- 不关闭 favorite late-goal boost
- 不调整 `home_advantage_elo`
- 不接入或调整 market value、standings、scorer rank、assist rank 等代理变量
- 不修改 `best_params.json`
- 不修改冻结 snapshot
- 不执行 shadow-disable
- 暂停 Phase 4-9
- 不自动调参或生产晋级

## 五、未来重新评估条件

只有积累到包含同一生产特征路径的、可证明赛前时点的冻结 snapshot 样本后，才重新评估：

- `mismatch_boost` 的总进球路径；
- favorite late-goal boost；
- Elo 与 context proxy 的重叠。

## 六、禁止事项

- 不将本轮研究结论解释为“重复计权已被证实”
- 不将本轮研究结论解释为“重复计权不存在”
- 不据此修改生产参数或生产逻辑
