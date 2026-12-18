import cv2
from .pipeline import process


def merge(best, records, frame_no, fps=25.0):
    """
    Keep one best record per tracked vehicle and per unique plate text.
    - If the same tracked vehicle produces different OCR reads on different frames,
      only the highest-confidence read is retained for that track.
    - If tracking drops and re-acquires the same plate under a new track ID,
      the plate key merges them into one record.
    """
    offset_sec = round(frame_no / max(1.0, float(fps)), 2)

    for r in records:
        plate = r.get("plate") or ""
        track_id = r.get("track")

        if not plate and track_id is None:
            continue

        rec = dict(r)
        rec.setdefault("frame_offset_sec", offset_sec)
        new_rank = (rec.get("ocr_conf", 0.0), rec.get("plate_conf") or 0.0)

        # Check if this track_id already has an entry under any key
        existing_track_key = None
        if track_id is not None:
            for k, v in best.items():
                if v.get("track") == track_id:
                    existing_track_key = k
                    break

        target_key = f"plate:{plate}" if plate else f"track:{track_id}"
        existing_plate_entry = best.get(target_key) if plate else None
        existing_track_entry = best.get(existing_track_key) if existing_track_key else None

        # Compare against whichever existing entry matches track or plate
        old = existing_plate_entry or existing_track_entry
        if old is None:
            best[target_key] = rec
            continue

        old_rank = (old.get("ocr_conf", 0.0), old.get("plate_conf") or 0.0)
        first_seen = min(
            float(old.get("frame_offset_sec", offset_sec)),
            float(offset_sec),
        )
        if new_rank > old_rank:
            if existing_track_key and existing_track_key != target_key:
                best.pop(existing_track_key, None)
            rec["frame_offset_sec"] = first_seen
            best[target_key] = rec
        else:
            old["frame_offset_sec"] = first_seen


def process_video(src, dst, models, conf, skip, progress, gate_label=None, preview_list=None):
    """Process a prerecorded video file, write annotated output video, and return deduplicated records."""
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError("Cannot open this video. Try MP4 or AVI.")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0

    writer, best, n = None, {}, 0
    seen_preview_plates = set()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % skip == 0:
                out, records = process(frame, *models, conf=conf, track=True, gate_label=gate_label)
                merge(best, records, n, fps=fps)
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps / skip, (w, h))
                writer.write(out)

                if preview_list is not None and len(preview_list) < 6:
                    plates_here = tuple(sorted(r["plate"] for r in records if r.get("plate")))
                    if plates_here and plates_here not in seen_preview_plates:
                        seen_preview_plates.add(plates_here)
                        preview_list.append((round(n / fps, 1), out.copy()))
                    elif not preview_list and any(r.get("box") or r.get("vehicle") != "Unknown" for r in records):
                        preview_list.append((round(n / fps, 1), out.copy()))

            n += 1
            if progress:
                progress(min(n / total, 1.0))
    finally:
        cap.release()
        if writer:
            writer.release()

    if writer is None:
        raise ValueError("The video has no readable frames.")
    return list(best.values())

