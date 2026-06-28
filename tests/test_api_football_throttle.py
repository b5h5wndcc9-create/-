from pathlib import Path
import sys

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import worldcup_predictor as predictor


def test_replace_throttle_state_retries_permission_error(monkeypatch, tmp_path):
    source = tmp_path / "last.tmp"
    target = tmp_path / "last"
    source.write_text("1.0", encoding="utf-8")
    attempts = []

    def flaky_replace(src: Path, dst: Path) -> None:
        attempts.append((src, dst))
        if len(attempts) == 1:
            raise PermissionError("locked")
        Path(dst).write_text(Path(src).read_text(encoding="utf-8"), encoding="utf-8")
        Path(src).unlink()

    monkeypatch.setattr(predictor.os, "replace", flaky_replace)
    monkeypatch.setattr(predictor.time, "sleep", lambda _: None)

    predictor.replace_throttle_state(source, target)

    assert len(attempts) == 2
    assert target.read_text(encoding="utf-8") == "1.0"


def test_replace_throttle_state_reraises_after_retries(monkeypatch, tmp_path):
    source = tmp_path / "last.tmp"
    target = tmp_path / "last"
    source.write_text("1.0", encoding="utf-8")
    attempts = []

    def locked_replace(src: Path, dst: Path) -> None:
        attempts.append((src, dst))
        raise PermissionError("locked")

    monkeypatch.setattr(predictor.os, "replace", locked_replace)
    monkeypatch.setattr(predictor.time, "sleep", lambda _: None)

    with pytest.raises(PermissionError):
        predictor.replace_throttle_state(source, target)

    assert len(attempts) == predictor.THROTTLE_STATE_REPLACE_RETRIES
