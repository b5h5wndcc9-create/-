# Test Hook Policy

## 定向测试 Hook（PostToolUse + Edit|Write）

每次 Claude Code 执行 Edit 或 Write 操作后，自动运行 `.claude/scripts/run_targeted_tests.py --stdin --json`。

### 触发规则

| 改动文件 | 运行测试 | full_test_recommended |
|----------|----------|----------------------|
| `scripts/replay_elo_v1.py` | `test_replay_elo_v1.py`, `test_backtest_replay_elo_research.py` | false |
| `scripts/football_model_core.py` | `test_model_characterization.py` | **true** |
| `scripts/worldcup_predictor.py` | 6 个关联测试 | **true** |
| `scripts/one_click_predict.py` | 8 个关联测试 | false |
| 未映射 `.py` / `.json` 文件 | 无定向测试 | **true** |
| `docs/**`, `README.md` | 跳过 | false |

### 未映射文件处理

任何不在 TEST_MAP 中的 `.py` 文件或 `configs/` 下的 `.json` 文件，视为未映射源文件：
- 输出 `status: "unmapped_changed_file"`
- 输出 `full_test_recommended: true`
- 不静默跳过

## 提交前保护（.githooks/pre-commit）

`scripts/run_precommit_tests.py` 在 `git commit` 时自动调用。

### 全量测试触发条件

以下任一条件满足时，追加 `pytest -q` 全量测试：

1. **生产模型**：`football_model_core.py`, `worldcup_predictor.py`, `prediction_contract.py`, `football_context_signals.py`
2. **快照**：`prediction_snapshots.py`, `backtest_production_snapshots.py`
3. **赛后采集**：`api_football_postmatch.py`, `api_football_workflow_service.py`
4. **生产回测**：`backtest_predictor.py`
5. **模型配置**：`configs/model_params_*.json`
6. **未映射源文件**：任何不在 TEST_MAP 中的 Python 或 JSON 配置文件
7. **删除/重命名**：任何被删除或重命名的文件

### docs-only 跳过

全部 staged files 都是 `docs/**`、`README.md` 或 `*.md` 时，跳过所有测试，输出 `skipped_docs_only`。

### 测试失败行为

任一测试失败 → pre-commit 返回非零 → 提交被阻止。

## 启用方式

**不自动启用**。手动运行：

```powershell
.\scripts\setup_test_hook.ps1
```

如果已有 `core.hooksPath` 设置，脚本会退出并提示，不覆盖。

## 禁止行为

- 不修改全局 Git 配置
- 不覆盖现有 hooksPath
- 不自动启用
- 不修改生产逻辑、模型、参数、快照、历史数据或研究报告
