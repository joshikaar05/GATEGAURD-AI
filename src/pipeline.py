import cv2
from .utils import match_vehicle


def process(frame, vd, pd_, reader, conf=0.3, track=False, gate_label=None):
    """Run vehicle detection, plate detection, and EasyOCR on a single BGR frame."""
    h, w = frame.shape[:2]
    vehicles = vd.detect(frame, conf, track)
    records, used = [], set()

    for p in pd_.detect(frame, conf):
        x1, y1, x2, y2 = p["box"]
        pad_x = max(2, int((x2 - x1) * 0.03))
        pad_y = max(2, int((y2 - y1) * 0.05))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = frame[cy1:cy2, cx1:cx2].copy()

        ocr_res = reader.read_detailed(crop) if hasattr(reader, "read_detailed") else None
        if ocr_res is not None:
            text = ocr_res["text"]
            raw_text = ocr_res["raw_text"]
            score = ocr_res["conf"]
            format_valid = ocr_res["format_valid"]
        else:
            text, score = reader.read(crop)
            raw_text = text
            format_valid = False

        i = match_vehicle(p["box"], [v["box"] for v in vehicles])
        v = vehicles[i] if i is not None else None
        if i is not None:
            used.add(i)

        records.append(
            {
                "vehicle": v["type"] if v else "Unknown",
                "vehicle_conf": v["conf"] if v else None,
                "plate": text,
                "raw_plate": raw_text,
                "plate_conf": p["conf"],
                "ocr_conf": score,
                "format_valid": format_valid,
                "track": v["id"] if v else None,
                "box": p["box"],
                "crop": crop,
            }
        )

    records += [
        {
            "vehicle": v["type"],
            "vehicle_conf": v["conf"],
            "plate": "",
            "raw_plate": "",
            "plate_conf": None,
            "ocr_conf": 0.0,
            "format_valid": False,
            "track": v["id"],
            "box": None,
            "crop": None,
        }
        for i, v in enumerate(vehicles)
        if i not in used
    ]

    out = frame.copy()

    def draw(box, label, color):
        bx1, by1, bx2, by2 = box
        cv2.rectangle(out, (bx1, by1), (bx2, by2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, by1 - 6)
        cv2.rectangle(out, (bx1, ty - th - 4), (bx1 + tw + 6, ty + 2), color, -1)
        cv2.putText(out, label, (bx1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)

    for v in vehicles:
        tid = f" #{v['id']}" if v.get("id") is not None else ""
        draw(v["box"], f"{v['type']}{tid} {v['conf']:.2f}", (80, 210, 120))

    for r in records:
        if r["box"]:
            plate_lbl = r["plate"] or "Unreadable"
            if r["plate"]:
                label = f"{plate_lbl} ({r['plate_conf']:.2f} | OCR {r['ocr_conf']:.2f})"
            else:
                label = f"Unreadable ({r['plate_conf']:.2f})"
            draw(r["box"], label, (0, 185, 255))

    if gate_label:
        cv2.rectangle(out, (8, 8), (16 + len(gate_label) * 12, 38), (20, 28, 38), -1)
        cv2.putText(out, gate_label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 185, 66), 2)

    return out, records

