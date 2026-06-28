# 足球模型架构冻结决策

## 当前结论

- `football_model_core.py` 是生产数学核心，保持纯函数边界；
- `worldcup_predictor.py` 是当前预测总线，职责过多，但暂不做拆分重构；
- 生产模型、快照和参数保持不动；
- 当前架构风险以“未来变更约束”方式管理，不以大重构方式处理。

## 当前已知架构风险

1. `worldcup_predictor.py` 同时承担模型、采集、上下文、CLI、API helper、输出解释等职责；
2. `build_match_context()` 与 `predict()` 过长，混合数值输入、审计字段和解释字段；
3. Elo、市场价值、积分榜、射手榜、助攻榜、动机等代理变量可能存在同向叠加；
4. `api_football_postmatch.py` 当前复用 predictor 内 API helper，存在依赖绑定；
5. live-data 边界测试偏集成，未来 API/cache bug 定位成本较高。

## 正式冻结规则

生产冻结期间：

- 不重构 `worldcup_predictor.py`；
- 不新增 live-data 或 provider helper 到 `worldcup_predictor.py`；
- 不修改 `football_model_core.py` 的纯函数边界；
- 新 API 读取优先放入独立 adapter；
- 新上下文字段必须先标注 production、shadow 或 audit-only；
- 不得把 shadow/audit 字段直接写入生产数值输入；
- 只有真实 bug、外部 API 故障或已验证研究结论，才允许小切口修改；
- 禁止以“代码更漂亮”为理由单独发起生产重构。

## 未来允许的最小切口

仅在真实需求触发时允许：

1. API-Football 读取或缓存问题：
   - 新建独立 `api_football_client.py`；
   - predictor 与 postmatch 都改为依赖该 adapter；
   - 不改变预测数学与输出语义。
2. 新赛前因素确有验证证据：
   - 先拆分 numeric model context 与 explanation/audit summary；
   - 不修改 `expected_goals()`，除非另有正式研究审批。

## 当前禁止事项

- 不启动 `worldcup_predictor.py` 大重构；
- 不拆分 predictor 仅为降低文件行数；
- 不基于当前 `replay_elo_only` 研究修改 Elo、mismatch boost、late-goal boost；
- 不将“可能重复计权”写成“已经证实重复计权”。

## 重新评估条件

只有满足至少一项时才重新打开架构修改：

- 生产 API/helper 真实故障；
- postmatch 因 predictor 依赖出现回归；
- 冻结 snapshot 样本已覆盖同一生产特征路径；
- 单点 shadow 研究有稳定、可重复证据；
- 现有测试无法隔离某个 live-data bug。
