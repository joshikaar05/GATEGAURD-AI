import sys
import cv2
from .pipeline import process
from .video import merge
from . import database


def run_webcam(index, models, conf, view, info, gate_direction="IN", cooldown_seconds=30):
    """Run live local camera stream for a designated Entry (IN) or Exit (OUT) gate."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    saved, events, best, n = set(), [], {}, 0
    gate_label = f"{'ENTRY' if gate_direction == 'IN' else 'EXIT'} GATE ({gate_direction}) - LIVE CAMERA"
    source_name = f"{'Entry' if gate_direction == 'IN' else 'Exit'} Gate - Live Camera #{index}"

    try:
        if not cap.isOpened():
            raise RuntimeError("Camera not available. Check index and permissions.")
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera stopped sending frames.")
            out, records = process(frame, *models, conf=conf, track=True, gate_label=gate_label)
            merge(best, records, n)
            n += 1
            view.image(out, channels="BGR", width="stretch")

            new_records = []
            for r in records:
                plate = r.get("plate")
                if not plate:
                    continue
                if plate not in saved:
                    saved.add(plate)
                    new_records.append(r)

            if new_records:
                outcomes = database.record_gate_events(
                    new_records,
                    direction=gate_direction,
                    source=source_name,
                    feed_mode="live_camera",
                    cooldown_seconds=cooldown_seconds,
                )
                for o in outcomes:
                    events.append(f"{o['plate']} [{o['action']}]")

            info.write(
                f"Live {gate_direction} Camera | Tracked vehicles: {len(best)} | "
                f"Events: {', '.join(events[-8:]) or 'none yet'}"
            )
    finally:
        cap.release()

