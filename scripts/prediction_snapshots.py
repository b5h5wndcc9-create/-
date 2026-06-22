"""Immutable T-1/T-75/T-15 prediction snapshots for chronological evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


VALID_STAGES = {"t_minus_1", "t_minus_75", "t_minus_15"}
T_MINUS_1_MINUTES = (12 * 60, 36 * 60)
T_MINUS_75_MINUTES = (45, 105)
T_MINUS_15_MINUTES = (0, 30)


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
    output = row.get("output") or {}
    prediction_path = Path(str(output.get("prediction") or ""))
    if not prediction_path.exists():
        return {"status": "missing_prediction_artifact", **stage_info}
    prediction = json.loads(prediction_path.read_text(encoding="utf-8-sig"))
    generated_at = datetime.now(timezone.utc)
    match_slug = f"{safe_slug(fixture.get('home'))}_vs_{safe_slug(fixture.get('away'))}"
    directory = root / target_date / match_slug / str(stage)
    directory.mkdir(parents=True, exist_ok=True)
    filename = generated_at.strftime("%Y%m%dT%H%M%S_%fZ.json")
    path = directory / filename
    payload = {
        "schema_version": 1,
        "generated_at": generated_at.isoformat(),
        "stage": stage,
        "stage_info": stage_info,
        "fixture": fixture,
        "source_status": source_status,
        "prediction_artifact": str(prediction_path.resolve()),
        "probability_family": "final_output_probability",
        "prediction": prediction,
        "fotmob_xg_shadow": prediction.get("fotmob_xg_shadow"),
    }
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return {"status": "written", "stage": stage, "path": str(path.resolve()), **stage_info}
