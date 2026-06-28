"""Immutable T-1/T-75/T-15 prediction snapshots for chronological evaluation."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from feature_contracts import (
    EXCLUSION_AFTER_KICKOFF,
    EXCLUSION_STAGE_OUTSIDE_WINDOW,
    EXCLUSION_UNVERIFIABLE,
    SNAPSHOT_SCHEMA_VERSION,
    SNAPSHOT_STAGE_WINDOWS_MINUTES,
    VALID_SNAPSHOT_STAGES,
)
from lineup_probabilities import build_lineup_projection_inputs
from lineup_shadow import build_shadow_predictions, lineup_projection_coverage

VALID_STAGES = VALID_SNAPSHOT_STAGES
T_MINUS_1_MINUTES = SNAPSHOT_STAGE_WINDOWS_MINUTES["t_minus_1"]
T_MINUS_75_MINUTES = SNAPSHOT_STAGE_WINDOWS_MINUTES["t_minus_75"]
T_MINUS_15_MINUTES = SNAPSHOT_STAGE_WINDOWS_MINUTES["t_minus_15"]


def fixture_kickoff(fixture: dict, target_date: str, timezone_name: str) -> datetime | None:
    zone = ZoneInfo(timezone_name)
    candidates = [
        fixture.get("kickoff_utc"),
        fixture.get("utcDate"),
        (fixture.get("status") or {}).get("utcTime") if isinstance(fixture.get("status"), dict) else None,
    ]
    for value in candidates:
        if not value:
            continue
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(zone)
        except ValueError:
            continue
    label = str(fixture.get("kickoff_label") or "").strip()
    if label:
        try:
            return datetime.strptime(f"{target_date} {label}", "%Y-%m-%d %H:%M").replace(tzinfo=zone)
        except ValueError:
            pass
    return None


def classify_snapshot_stage(
    fixture: dict,
    target_date: str,
    timezone_name: str,
    *,
    now: datetime | None = None,
    override: str = "auto",
) -> dict:
    if override == "off":
        return {"stage": "off", "minutes_to_kickoff": None, "kickoff": None, "reason": "disabled"}
    kickoff = fixture_kickoff(fixture, target_date, timezone_name)
    if kickoff is None:
        return {"stage": "outside_window", "minutes_to_kickoff": None, "kickoff": None, "reason": "kickoff_time_missing"}
    current = now or datetime.now(ZoneInfo(timezone_name))
    if current.tzinfo is None:
        current = current.replace(tzinfo=ZoneInfo(timezone_name))
    minutes = (kickoff - current.astimezone(kickoff.tzinfo)).total_seconds() / 60.0
    if minutes <= 0:
        return {
            "stage": "outside_window",
            "minutes_to_kickoff": round(minutes, 2),
            "kickoff": kickoff.isoformat(),
            "reason": "kickoff_started",
        }
    if override in VALID_STAGES:
        return {
            "stage": override,
            "minutes_to_kickoff": round(minutes, 2),
            "kickoff": kickoff.isoformat(),
            "reason": "explicit_override",
        }
    if T_MINUS_15_MINUTES[0] < minutes <= T_MINUS_15_MINUTES[1]:
        stage = "t_minus_15"
    elif T_MINUS_75_MINUTES[0] <= minutes <= T_MINUS_75_MINUTES[1]:
        stage = "t_minus_75"
    elif T_MINUS_1_MINUTES[0] <= minutes <= T_MINUS_1_MINUTES[1]:
        stage = "t_minus_1"
    else:
        stage = "outside_window"
    return {
        "stage": stage,
        "minutes_to_kickoff": round(minutes, 2),
        "kickoff": kickoff.isoformat(),
        "reason": "automatic_window",
    }


def safe_slug(value: object) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value or "").strip()).strip("_") or "team"


def _parse_aware_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def validate_snapshot_stage(
    snapshot_stage: str,
    captured_at: str | None,
    kickoff_at: str | None,
) -> dict:
    captured = _parse_aware_utc(captured_at)
    kickoff = _parse_aware_utc(kickoff_at)
    target_stage = str(snapshot_stage or "")
    if captured is None or kickoff is None:
        return {
            "status": "unverifiable",
            "observed_offset_minutes": None,
            "target_stage": target_stage,
            "validated_at": captured.isoformat() if captured else None,
        }
    observed = int(round((kickoff - captured).total_seconds() / 60.0))
    if observed < 0:
        status = "after_kickoff"
    else:
        window = SNAPSHOT_STAGE_WINDOWS_MINUTES.get(target_stage)
        status = "valid" if window and window[0] <= observed <= window[1] else "outside_window"
    return {
        "status": status,
        "observed_offset_minutes": observed,
        "target_stage": target_stage,
        "validated_at": captured.isoformat(),
    }


def exclusion_reason_for_stage_validation(stage_validation: dict) -> str | None:
    status = stage_validation.get("status")
    if status == "valid":
        return None
    if status == "outside_window":
        return EXCLUSION_STAGE_OUTSIDE_WINDOW
    if status == "after_kickoff":
        return EXCLUSION_AFTER_KICKOFF
    return EXCLUSION_UNVERIFIABLE


def existing_stage_snapshot(root: Path, target_date: str, fixture: dict, stage: str) -> Path | None:
    match_slug = f"{safe_slug(fixture.get('home'))}_vs_{safe_slug(fixture.get('away'))}"
    directory = root / target_date / match_slug / str(stage)
    if not directory.exists():
        return None
    return next(iter(sorted(directory.glob("*.json"))), None)


def snapshot_path(root: Path, target_date: str, fixture: dict, stage: str) -> Path:
    match_slug = f"{safe_slug(fixture.get('home'))}_vs_{safe_slug(fixture.get('away'))}"
    return root / target_date / match_slug / str(stage) / "snapshot.json"


def cleanup_stale_tmp(path: Path) -> list[Path]:
    if path.exists() or Path(str(path) + ".lock").exists() or not path.parent.exists():
        return []
    removed: list[Path] = []
    prefix = path.name + "."
    for tmp_path in path.parent.glob(f"{path.name}.*.tmp"):
        if not tmp_path.name.startswith(prefix) or not tmp_path.name.endswith(".tmp"):
            continue
        token = tmp_path.name[len(prefix) : -4]
        try:
            uuid.UUID(token)
        except ValueError:
            continue
        try:
            tmp_path.unlink()
            removed.append(tmp_path)
        except OSError:
            continue
    return removed


def _fsync_parent(path: Path) -> None:
    if os.name == "nt":
        return
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_snapshot(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(str(path) + ".lock")
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    lock_fd: int | None = None
    try:
        try:
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise FileExistsError("snapshot_lock_exists") from exc
        os.write(lock_fd, str(os.getpid()).encode("ascii", errors="ignore"))
        if path.exists():
            raise FileExistsError("snapshot_exists")
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        json.loads(payload)
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError("snapshot_exists")
        os.replace(tmp_path, path)
        try:
            _fsync_parent(path)
        except OSError:
            pass
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if lock_fd is not None:
            os.close(lock_fd)
            lock_path.unlink(missing_ok=True)


def _scheduled_offset_minutes(stage_info: dict) -> int | None:
    value = stage_info.get("minutes_to_kickoff")
    if not isinstance(value, (int, float)):
        return None
    return int(round(float(value)))


def _lineup_inputs(prediction: dict, fixture: dict, captured_at: str) -> tuple[dict, dict]:
    context = prediction.get("context_adjustments") or {}
    api_context = context.get("api_context") if isinstance(context, dict) else {}
    projection = build_lineup_projection_inputs(
        api_context=api_context if isinstance(api_context, dict) else {},
        fixture=fixture,
        captured_at=captured_at,
    )
    return projection, lineup_projection_coverage(projection)


def write_snapshot(
    root: Path,
    *,
    target_date: str,
    fixture: dict,
    row: dict,
    stage_info: dict,
    source_status: dict,
) -> dict:
    stage = stage_info.get("stage")
    if stage not in VALID_STAGES:
        return {"status": "skipped", **stage_info}
    existing = existing_stage_snapshot(root, target_date, fixture, str(stage))
    if existing is not None:
        return {"status": "skipped_existing_snapshot", "stage": stage, "path": str(existing.resolve()), **stage_info}
    output = row.get("output") or {}
    prediction_path = Path(str(output.get("prediction") or ""))
    if not prediction_path.exists():
        return {"status": "missing_prediction_artifact", **stage_info}
    prediction = json.loads(prediction_path.read_text(encoding="utf-8-sig"))
    generated_at = datetime.now(timezone.utc)
    captured_at = generated_at.isoformat()
    lineup_projection, lineup_projection_coverage = _lineup_inputs(prediction, fixture, captured_at)
    shadow_predictions = build_shadow_predictions(prediction, lineup_projection)
    path = snapshot_path(root, target_date, fixture, str(stage))
    stage_validation = validate_snapshot_stage(str(stage), captured_at, stage_info.get("kickoff"))
    exclusion_reason = exclusion_reason_for_stage_validation(stage_validation)
    payload = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "generated_at": captured_at,
        "captured_at": captured_at,
        "stage": stage,
        "scheduled_offset_minutes": _scheduled_offset_minutes(stage_info),
        "data_as_of": captured_at,
        "stage_validation": stage_validation,
        "excluded_from_backtest": exclusion_reason is not None,
        "exclusion_reason": exclusion_reason,
        "stage_info": stage_info,
        "fixture": fixture,
        "source_status": source_status,
        "inputs": {
            "lineup_projection": lineup_projection,
            "lineup_projection_coverage": lineup_projection_coverage,
        },
        "shadow_predictions": shadow_predictions,
        "prediction_artifact": str(prediction_path.resolve()),
        "probability_family": "final_output_probability",
        "prediction": prediction,
        "fotmob_xg_shadow": prediction.get("fotmob_xg_shadow"),
    }
    try:
        cleanup_stale_tmp(path)
        _atomic_write_snapshot(path, payload)
    except FileExistsError as exc:
        current = existing_stage_snapshot(root, target_date, fixture, str(stage))
        if current is not None:
            return {"status": "skipped_existing_snapshot", "stage": stage, "path": str(current.resolve()), **stage_info}
        return {"status": "snapshot_write_locked", "stage": stage, "error": str(exc), **stage_info}
    return {"status": "written", "stage": stage, "path": str(path.resolve()), **stage_info}
