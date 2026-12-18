from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
MODELS, DATA, RESULTS = ROOT / "models", ROOT / "data", ROOT / "results"
REGISTERED_DIR = DATA / "registered_vehicles"
PLATE_WEIGHTS = MODELS / "plate_pretrained.pt"
FINETUNED = MODELS / "plate_finetuned.pt"
IST = ZoneInfo("Asia/Kolkata")
TS_FMT = "%Y-%m-%d %H:%M:%S"

for d in (MODELS, DATA, RESULTS, REGISTERED_DIR):
    d.mkdir(exist_ok=True)


def now_ist():
    """Return current local datetime in Asia/Kolkata."""
    return datetime.now(IST)


def now_ist_str():
    """Return current Asia/Kolkata timestamp formatted as YYYY-MM-DD HH:MM:SS."""
    return now_ist().strftime(TS_FMT)


def clean_text(t):
    if t is None:
        return ""
    return re.sub(r"[^A-Z0-9]", "", str(t).upper())


def format_duration(seconds):
    """Format duration in seconds into a human-readable string."""
    if seconds is None:
        return "-"
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return "-"
    if total < 0:
        return "-"
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def match_vehicle(plate, vehicles):
    """Index of the smallest vehicle box containing the plate centre, else None."""
    cx, cy = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
    hits = [
        ((v[2] - v[0]) * (v[3] - v[1]), i)
        for i, v in enumerate(vehicles)
        if v[0] <= cx <= v[2] and v[1] <= cy <= v[3]
    ]
    return min(hits)[1] if hits else None

