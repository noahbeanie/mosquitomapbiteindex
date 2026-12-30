"""Cache June-September Culex and temperature means so ArboNET reruns stay cheap."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

FOLDER = Path(__file__).resolve().parent / "cache" / "signals"


def path_for(key: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
    return FOLDER / f"{safe}.json"


def load(key: str) -> Optional[Dict[int, Dict[str, float]]]:
    path = path_for(key)
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    return {int(year): values for year, values in raw.items()}


def save(key: str, scored: Dict[int, Dict[str, float]]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    path_for(key).write_text(json.dumps({str(k): v for k, v in scored.items()}) + "\n")
