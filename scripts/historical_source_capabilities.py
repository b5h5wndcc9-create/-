"""Source capability checks for historical replay imports."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path("configs/historical_replay_sources.json")


def load_source_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_source(source: str, *, config_path: Path = DEFAULT_CONFIG, source_file: Path | None = None) -> dict[str, Any]:
    config = load_source_config(config_path).get("sources", {})
    entry = config.get(source)
    if not entry:
        return {"source": source, "available": False, "reason": "unsupported_source", "permission_status": "unsupported"}
    key_env = entry.get("requires_api_key_env")
    if key_env and not os.environ.get(key_env):
        return {"source": source, "available": False, "reason": f"missing_{key_env.lower()}", "permission_status": "missing_key"}
    if source.endswith("_local") and source_file is not None and not source_file.exists():
        return {"source": source, "available": False, "reason": "source_file_not_found", "permission_status": "local_file_missing"}
    if source.endswith("_local") and source_file is None:
        return {"source": source, "available": False, "reason": "missing_source_file", "permission_status": "local_file_required"}
    return {
        "source": source,
        "available": True,
        "reason": None,
        "permission_status": "key_present" if key_env else "available",
        "supports_historical_query": bool(entry.get("supports_historical_results")),
    }
