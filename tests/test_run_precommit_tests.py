"""Tests for the test hook infrastructure (pre-commit, targeted runner, backtest skill).

Covers:
  1. PostToolUse hook is configured correctly (not PreToolUse)
  2. Unmapped Python files trigger full_test_recommended
  3. Docs-only changes skip tests
  4. Core model files staged → targeted + full tests
  5. Test failure → pre-commit non-zero
  6. Setup script doesn't modify global git config
  7. /backtest Skill run_id directory non-overwritable
  8. /backtest Skill doesn't allow tune script trigger
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / ".claude" / "scripts" / "run_targeted_tests.py"
PRECOMMIT = ROOT / "scripts" / "run_precommit_tests.py"
BACKTEST_SKILL = ROOT / ".claude" / "skills" / "backtest" / "SKILL.md"
SETTINGS = ROOT / ".claude" / "settings.json"
GITHOOKS = ROOT / ".githooks" / "pre-commit"
SETUP_PS1 = ROOT / "scripts" / "setup_test_hook.ps1"
VENV_PYTHON = str(ROOT / ".venv-deepseek-gateway" / "Scripts" / "python.exe")


def _run_py(script: str, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [VENV_PYTHON, script] + list(args),
        capture_output=True, text=True, cwd=str(ROOT), timeout=timeout,
    )


class TestPostToolUseHookConfig(unittest.TestCase):
    """1. PostToolUse hook is configured correctly (not PreToolUse)."""

    def test_settings_json_exists(self) -> None:
        self.assertTrue(SETTINGS.exists(), f"Missing {SETTINGS}")

    def test_hook_uses_post_tool_use_not_pre(self) -> None:
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        hooks = settings.get("hooks", {})
        self.assertIn("PostToolUse", hooks, "Hook must use PostToolUse")
        self.assertNotIn("PreToolUse", hooks, "Hook must NOT use PreToolUse")

        post_hooks = hooks["PostToolUse"]
        self.assertIsInstance(post_hooks, list)
        self.assertGreater(len(post_hooks), 0)

        found_edit_write = False
        for entry in post_hooks:
            matcher = entry.get("matcher", "")
            if "Edit" in matcher and "Write" in matcher:
                found_edit_write = True
                # Verify the command does NOT run full pytest -q
                for h in entry.get("hooks", []):
                    cmd = h.get("command", "")
                    self.assertNotIn("pytest -q", cmd,
                                     "Hook must NOT auto-run full pytest -q")
                    self.assertIn("run_targeted_tests.py", cmd,
                                  "Hook must call run_targeted_tests.py")
        self.assertTrue(found_edit_write, "Hook must match Edit|Write")

    def test_hook_does_not_run_before_write(self) -> None:
        """PostToolUse fires AFTER tool use, not before."""
        settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
        hooks = settings.get("hooks", {})
        # PreToolUse should either not exist or not match Edit|Write
        pre = hooks.get("PreToolUse", [])
        for entry in pre:
            matcher = entry.get("matcher", "")
            self.assertNotIn("Edit", matcher,
                             "PreToolUse must not match Edit — hook should fire AFTER write")
            self.assertNotIn("Write", matcher,
                             "PreToolUse must not match Write — hook should fire AFTER write")


class TestUnmappedPythonFiles(unittest.TestCase):
    """2. Unmapped Python files trigger full_test_recommended."""

    def test_unmapped_py_file_triggers_full(self) -> None:
        result = _run_py(str(RUNNER), "--file", "scripts/generate_xhs_cat_food_images.py",
                         "--dry-run", "--json")
        data = json.loads(result.stdout)
        self.assertEqual(data["status"], "unmapped_changed_file",
                         f"Expected unmapped_changed_file, got {data['status']}")
        self.assertTrue(data["full_test_recommended"],
                        "Unmapped .py file must set full_test_recommended: true")
        self.assertTrue(data["unmapped_changed_file"],
                        "Unmapped .py file must set unmapped_changed_file: true")

    def test_unmapped_json_config_triggers_full(self) -> None:
        # Create a temp JSON config file under configs/
        tmp_config = ROOT / "configs" / "_test_unmapped_temp.json"
        try:
            tmp_config.write_text('{"test": true}', encoding="utf-8")
            result = _run_py(str(RUNNER), "--file", "configs/_test_unmapped_temp.json",
                             "--dry-run", "--json")
            data = json.loads(result.stdout)
            self.assertTrue(data["full_test_recommended"],
                            "Unmapped JSON config must set full_test_recommended: true")
            self.assertTrue(data["unmapped_changed_file"],
                            "Unmapped JSON config must set unmapped_changed_file: true")
        finally:
            if tmp_config.exists():
                tmp_config.unlink()

    def test_mapped_py_file_does_not_flag_unmapped(self) -> None:
        result = _run_py(str(RUNNER), "--file", "scripts/replay_elo_v1.py",
                         "--dry-run", "--json")
        data = json.loads(result.stdout)
        self.assertFalse(data.get("unmapped_changed_file", False),
                         "Mapped file must not be flagged as unmapped")
        # In dry-run mode, top-level status may be "dry_run" or "ok"
        self.assertIn(data["status"], ("ok", "dry_run"),
                      f"Expected ok or dry_run, got {data['status']}")


class TestDocsOnlySkipsTests(unittest.TestCase):
    """3. Docs-only changes skip tests."""

    def test_docs_only_skips(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "docs/test_hook_policy.md",
                         "--json")
        data = json.loads(result.stdout)
        self.assertEqual(data["status"], "skipped_docs_only",
                         f"Expected skipped_docs_only, got {data['status']}")
        self.assertEqual(data["exit_code"], 0)

    def test_docs_and_readme_only_skips(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "docs/a.md,README.md",
                         "--json")
        data = json.loads(result.stdout)
        self.assertEqual(data["status"], "skipped_docs_only")

    def test_docs_plus_source_does_not_skip(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "docs/a.md,scripts/replay_elo_v1.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertNotEqual(data["status"], "skipped_docs_only",
                            "Docs + source must NOT skip tests")


class TestCoreModelPrecommitFullTests(unittest.TestCase):
    """4. Core model files staged → targeted + full tests."""

    def test_football_model_core_triggers_full(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "scripts/football_model_core.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertTrue(data["full_tests_triggered"],
                        "Core model file must trigger full tests")
        self.assertEqual(data["exit_code"], 0, "Dry run must exit 0")

    def test_worldcup_predictor_triggers_full(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "scripts/worldcup_predictor.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertTrue(data["full_tests_triggered"],
                        "worldcup_predictor.py must trigger full tests")

    def test_snapshot_triggers_full(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "scripts/prediction_snapshots.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertTrue(data["full_tests_triggered"],
                        "prediction_snapshots.py must trigger full tests")

    def test_postmatch_triggers_full(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "scripts/api_football_postmatch.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertTrue(data["full_tests_triggered"],
                        "api_football_postmatch.py must trigger full tests")

    def test_model_config_triggers_full(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "configs/model_params_default.json",
                         "--json")
        data = json.loads(result.stdout)
        self.assertTrue(data["full_tests_triggered"],
                        "model_params_default.json must trigger full tests")

    def test_replay_elo_does_not_trigger_full(self) -> None:
        """A mapped, non-core file should run targeted but not trigger full."""
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "scripts/replay_elo_v1.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertFalse(data["full_tests_triggered"],
                         "replay_elo_v1.py must NOT trigger full tests")


class TestTestFailureNonZero(unittest.TestCase):
    """5. Test failure → pre-commit non-zero exit."""

    def test_test_failure_causes_nonzero_exit(self) -> None:
        """Verify that pytest returns non-zero when a test fails.

        This is the mechanism pre-commit relies on: if pytest -q exits non-zero,
        the git hook blocks the commit."""
        fail_test = ROOT / "tests" / "_test_precommit_temp_fail.py"
        try:
            fail_test.write_text("""import unittest
class TempFailTest(unittest.TestCase):
    def test_will_fail(self):
        self.assertTrue(False, "Intentional failure for pre-commit test")
""", encoding="utf-8")
            result = subprocess.run(
                [VENV_PYTHON, "-m", "pytest", str(fail_test), "-q"],
                capture_output=True, text=True, cwd=str(ROOT), timeout=60,
            )
            self.assertNotEqual(result.returncode, 0,
                                "Failing test must cause non-zero pytest exit")
        finally:
            if fail_test.exists():
                fail_test.unlink()
            pycache = ROOT / "tests" / "__pycache__"
            for f in list(pycache.glob("_test_precommit_temp_fail*")):
                f.unlink(missing_ok=True)


class TestSetupScriptGlobalConfig(unittest.TestCase):
    """6. Setup script doesn't modify global git config."""

    def test_setup_script_exists(self) -> None:
        self.assertTrue(SETUP_PS1.exists(), f"Missing {SETUP_PS1}")

    def test_setup_script_uses_local_config_only(self) -> None:
        content = SETUP_PS1.read_text(encoding="utf-8")
        # Must use local config (no --global flag)
        self.assertNotIn("--global", content,
                         "setup_test_hook.ps1 must NOT use --global")
        self.assertIn("git config core.hooksPath", content,
                      "setup_test_hook.ps1 must set core.hooksPath")
        # Must check existing hooksPath before setting
        self.assertIn("currentHooksPath", content,
                      "setup_test_hook.ps1 must read existing hooksPath first")
        self.assertIn("already set", content.lower(),
                      "setup_test_hook.ps1 must reject overwrite")

    def test_setup_script_rejects_existing_hookspath(self) -> None:
        content = SETUP_PS1.read_text(encoding="utf-8")
        self.assertIn("already set", content.lower(),
                      "Must detect existing hooksPath and exit")
        self.assertIn("exit 1", content.lower() or "exit 1",
                      # check for exit 1 somewhere in the rejection path
                      "")
        # There should be a conditional exit when hooksPath is set
        has_exit_on_existing = ("exit 1" in content.lower() and
                                "currentHooksPath" in content)
        self.assertTrue(has_exit_on_existing,
                        "setup script must exit with error when hooksPath already set")


class TestBacktestSkillConstraints(unittest.TestCase):
    """7-8. /backtest Skill safety constraints."""

    def test_backtest_skill_exists(self) -> None:
        self.assertTrue(BACKTEST_SKILL.exists(), f"Missing {BACKTEST_SKILL}")

    def _skill_content(self) -> str:
        return BACKTEST_SKILL.read_text(encoding="utf-8")

    def test_skill_prohibits_tune_model_params(self) -> None:
        content = self._skill_content()
        # Must mention tune_model_params.py as prohibited
        self.assertIn("tune_model_params", content.lower(),
                      "Skill must reference tune_model_params.py")
        # Check for prohibition language
        prohibited = (
            "不调用" in content
            or "不运行" in content
            or "禁止" in content
            or "prohibited" in content.lower()
            or "must not" in content.lower()
        )
        self.assertTrue(prohibited,
                        "Skill must explicitly prohibit tune_model_params.py")

    def test_skill_prohibits_writing_best_params(self) -> None:
        content = self._skill_content()
        self.assertIn("best_params.json", content,
                      "Skill must mention best_params.json as read-only")
        # Must NOT write best_params
        no_write = (
            "不写 best_params" in content
            or "不写 best_params.json" in content
            or "不修改 best_params" in content
            or "not write best_params" in content.lower()
            or "不覆盖 best_params" in content
        )
        self.assertTrue(no_write,
                        "Skill must explicitly say it does NOT write best_params.json")

    def test_skill_generates_unique_run_id(self) -> None:
        content = self._skill_content()
        self.assertIn("run_id", content.lower(),
                      "Skill must generate a unique run_id per execution")
        self.assertIn("YYYYMMDD", content,
                      "run_id must include timestamp for uniqueness")

    def test_skill_rejects_overwriting_existing_output_dir(self) -> None:
        content = self._skill_content()
        no_overwrite = (
            "拒绝覆盖" in content
            or "不可覆盖" in content
            or "不覆盖" in content
            or "already exists" in content.lower()
            or "refuse" in content.lower()
            or "exit" in content.lower()
        )
        self.assertTrue(no_overwrite,
                        "Skill must reject overwriting existing output directory")

    def test_skill_output_includes_required_fields(self) -> None:
        content = self._skill_content()
        required_fields = [
            "run_id",
            "报告路径",
            "hash",
        ]
        for field in required_fields:
            self.assertIn(field.lower(), content.lower(),
                          f"Skill output must include: {field}")

    def test_skill_is_read_only(self) -> None:
        content = self._skill_content()
        self.assertIn("只读", content,
                      "Skill must be explicitly marked as read-only")
        no_modify = (
            "不修改生产" in content
            or "不修改快照" in content
            or "不修改参数" in content
            or "不写快照" in content
            or "不覆盖历史" in content
        )
        self.assertTrue(no_modify,
                        "Skill must state it does not modify production artifacts")

    def test_precommit_script_exists(self) -> None:
        self.assertTrue(GITHOOKS.exists(), f"Missing {GITHOOKS}")


class TestDryRunMode(unittest.TestCase):
    """Additional: verify --dry-run does not execute tests."""

    def test_dry_run_does_not_execute(self) -> None:
        result = _run_py(str(RUNNER), "--file", "scripts/replay_elo_v1.py",
                         "--dry-run", "--json")
        data = json.loads(result.stdout)
        self.assertEqual(data["result"]["status"], "dry_run")
        self.assertIn("Would run", data["result"]["output"])

    def test_dry_run_precommit(self) -> None:
        result = _run_py(str(PRECOMMIT), "--dry-run",
                         "--files", "scripts/worldcup_predictor.py",
                         "--json")
        data = json.loads(result.stdout)
        self.assertIn("dry_run", str(data["full_tests"]).lower()
                      or data["full_tests"].get("status", ""),
                      "Full tests in dry-run must show dry_run status")


if __name__ == "__main__":
    unittest.main()
