import cv2
import numpy as np
from . import database


def _to_gray_resized(img, size):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _edge_map(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _ncc_similarity(a, b):
    if a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    score = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0][0])
    return max(0.0, min(1.0, score))


def _orb_similarity(img_a, img_b):
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if len(img_a.shape) == 3 else img_a
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if len(img_b.shape) == 3 else img_b

    def _fit(g):
        h, w = g.shape[:2]
        scale = min(1.5, 360.0 / max(1, max(h, w)))
        if abs(scale - 1.0) > 0.05:
            return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return g

    ga, gb = _fit(ga), _fit(gb)
    orb = cv2.ORB_create(nfeatures=600)
    kp1, des1 = orb.detectAndCompute(ga, None)
    kp2, des2 = orb.detectAndCompute(gb, None)
    if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
        return 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    denom = max(8.0, 0.35 * min(len(kp1), len(kp2)))
    return max(0.0, min(1.0, len(good) / denom))


def _hsv_hist_similarity(img_a, img_b):
    if len(img_a.shape) < 3 or len(img_b.shape) < 3:
        return 0.0
    hsv_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2HSV)
    hsv_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2HSV)
    ha = cv2.calcHist([hsv_a], [0, 1], None, [16, 16], [0, 180, 0, 256])
    hb = cv2.calcHist([hsv_b], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    return max(0.0, min(1.0, float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))))


def compare_images(img_a, img_b, is_plate=False):
    """Compute an OpenCV multi-signal similarity score in [0.0, 1.0]."""
    if img_a is None or img_b is None or img_a.size == 0 or img_b.size == 0:
        return 0.0

    size = (240, 80) if is_plate else (256, 192)
    ga = _to_gray_resized(img_a, size)
    gb = _to_gray_resized(img_b, size)
    ncc_raw = _ncc_similarity(ga, gb)
    ncc_edge = _ncc_similarity(_edge_map(ga), _edge_map(gb))
    orb = _orb_similarity(img_a, img_b)

    if is_plate:
        score = 0.45 * ncc_edge + 0.35 * ncc_raw + 0.20 * orb
    else:
        hist = _hsv_hist_similarity(img_a, img_b)
        score = 0.35 * orb + 0.30 * ncc_edge + 0.20 * ncc_raw + 0.15 * hist
    return round(max(0.0, min(1.0, score)), 4)


def match_registered_vehicle(query_full, query_plate=None, min_score=0.55):
    """
    Compare uploaded image (and optional YOLO plate crop) against all registered
    reference images in SQLite using OpenCV similarity and ORB feature matching.
    Never uses OCR text as identity proof and never selects an arbitrary match
    when similarity is below threshold or ambiguous.
    """
    refs = database.get_all_reference_records()
    if not refs:
        return {
            "matched": False,
            "reason": "No registered reference vehicles in database.",
            "best_score": 0.0,
            "vehicle": None,
            "candidates": [],
        }

    per_vehicle_best = {}
    for ref in refs:
        ref_img_path = database.resolve_project_path(ref["image_path"])
        ref_crop_path = database.resolve_project_path(ref["plate_crop_path"])
        ref_full = cv2.imread(str(ref_img_path)) if ref_img_path.exists() else None
        if ref_full is None:
            continue

        full_score = compare_images(query_full, ref_full, is_plate=False)

        plate_score = 0.0
        if query_plate is not None and query_plate.size > 0:
            ref_crop = (
                cv2.imread(str(ref_crop_path))
                if ref_crop_path.exists() and ref_crop_path != ref_img_path
                else ref_full
            )
            if ref_crop is not None:
                plate_score = compare_images(query_plate, ref_crop, is_plate=True)

        combined = max(full_score, plate_score)
        vid = ref["vehicle_id"]
        prev = per_vehicle_best.get(vid)
        if prev is None or combined > prev["score"]:
            per_vehicle_best[vid] = {
                "vehicle_id": vid,
                "registration_number": ref["registration_number"],
                "owner_name": ref["owner_name"],
                "vehicle_type": ref["vehicle_type"],
                "registration_date": ref["registration_date"],
                "matched_image_path": ref["image_path"],
                "score": round(float(combined), 4),
                "full_score": round(float(full_score), 4),
                "plate_score": round(float(plate_score), 4),
            }

    if not per_vehicle_best:
        return {
            "matched": False,
            "reason": "Registered reference image files could not be read from disk.",
            "best_score": 0.0,
            "vehicle": None,
            "candidates": [],
        }

    ranked = sorted(per_vehicle_best.values(), key=lambda x: x["score"], reverse=True)
    best = ranked[0]
    second_score = ranked[1]["score"] if len(ranked) > 1 else 0.0

    if best["score"] < float(min_score):
        return {
            "matched": False,
            "reason": "Vehicle not recognized – manual verification required",
            "best_score": best["score"],
            "vehicle": None,
            "candidates": ranked[:3],
        }

    if len(ranked) > 1 and best["score"] < 0.85 and (best["score"] - second_score) < 0.04:
        return {
            "matched": False,
            "reason": "Vehicle not recognized – manual verification required (ambiguous similarity)",
            "best_score": best["score"],
            "vehicle": None,
            "candidates": ranked[:3],
        }

    return {
        "matched": True,
        "reason": "Verified registered vehicle match found.",
        "best_score": best["score"],
        "vehicle": best,
        "candidates": ranked[:3],
    }
