from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SECRETS_FILE = PROJECT_ROOT / ".secrets.json"

# Base paths
BASE = Path.home() / "catcam"
DATA = BASE / "data"
CAPTURES = DATA / "captures"
DB_PATH = DATA / "catlog.sqlite"

# Video / camera
MAIN_SIZE = (1280, 720)
LORES_SIZE = (416, 312)
USE_PREVIEW = True

# Detection
YOLO_MODEL = os.getenv("CATCAM_YOLO_MODEL", "yolov8n.pt")
YOLO_CONF = float(os.getenv("CATCAM_YOLO_CONF", "0.45"))
YOLO_IMGSZ = int(os.getenv("CATCAM_YOLO_IMGSZ", "416"))

# Motion
MOTION_MIN_PCT = float(os.getenv("CATCAM_MOTION_MIN_PCT", "0.015"))

# Re-ID / smoothing
EMBED_DIM = 960
THRESH_SAME = 0.82
EMA_ALPHA = 0.20
TEMP_BOOST = 0.03
RECENT_MIN = 5
STICKY_SEC = 5.0
STICKY_MARGIN = 0.02
REID_LOOSE_FLOOR = 0.80
NEW_CONFIRM_WINDOW = 2.0
NEW_CREATE_CONFIRM = 2
NEW_CREATE_MAX_SIM = 0.88

# Snapshots
SAVE_COOLDOWN_S = 10


def _load_secrets() -> dict[str, Any]:
    if not SECRETS_FILE.exists():
        return {}
    try:
        return json.loads(SECRETS_FILE.read_text())
    except json.JSONDecodeError as exc:
        print(f"Warning: unable to parse {SECRETS_FILE}: {exc}")
        return {}


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


_SECRETS = _load_secrets()


def _env_bool(name: str, fallback: Any) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return _truthy(fallback)
    return _truthy(raw)


ENABLE_PUSH = _env_bool("CATCAM_ENABLE_PUSH", _SECRETS.get("enable_push", True))
PO_USER = os.getenv("CATCAM_PUSHOVER_USER") or _SECRETS.get("pushover_user", "")
PO_TOKEN = os.getenv("CATCAM_PUSHOVER_TOKEN") or _SECRETS.get("pushover_token", "")

# Ensure directories exist
for path in (DATA, CAPTURES):
    path.mkdir(parents=True, exist_ok=True)
