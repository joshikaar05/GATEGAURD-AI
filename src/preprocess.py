import cv2
import numpy as np


def _upscale_and_pad(gray, target_w=360, target_h=96, pad=16, border_val=255):
    """Upscale small plate crops smoothly and add a clean margin for CRAFT."""
    h, w = gray.shape[:2]
    scale = min(4.0, max(1.0, target_w / max(1, w), target_h / max(1, h)))
    if scale > 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=int(border_val))


def _deskew_gray(gray):
    """Deskew slightly tilted plates using minAreaRect of dark foreground."""
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(inv)
    if coords is None or len(coords) < 20:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) < 1.5 or abs(angle) > 15:
        return gray
    h, w = gray.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def variants(crop):
    """Generate preprocessed grayscale/binary variants for robust plate OCR."""
    if len(crop.shape) == 3:
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        g = crop.copy()

    g = _deskew_gray(g)
    up_gray = _upscale_and_pad(g)

    # 1. Clean upscaled + normalized + unsharp mask (effective on crisp/medium plates)
    norm = cv2.normalize(up_gray, None, 0, 255, cv2.NORM_MINMAX)
    sharp = cv2.addWeighted(norm, 1.45, cv2.GaussianBlur(norm, (0, 0), 1.2), -0.45, 0)

    # 2. Bilateral filter + CLAHE (effective on uneven lighting / shadow)
    bilateral = cv2.bilateralFilter(up_gray, 7, 50, 50)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(bilateral)

    # 3. Otsu binary on smoothed CLAHE
    blur = cv2.GaussianBlur(clahe, (3, 3), 0)
    binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    out = [up_gray, sharp, clahe, binary]

    # 4. Inner-trimmed variant for bordered plates (excludes outer screws/frame)
    h, w = g.shape[:2]
    if w >= 60 and h >= 20 and (w / max(1, h)) >= 2.0:
        tx, ty = max(2, int(w * 0.05)), max(2, int(h * 0.08))
        inner = g[ty:h - ty, tx:w - tx]
        if inner.size > 0:
            inner_up = _upscale_and_pad(inner)
            inner_norm = cv2.normalize(inner_up, None, 0, 255, cv2.NORM_MINMAX)
            inner_sharp = cv2.addWeighted(inner_norm, 1.4, cv2.GaussianBlur(inner_norm, (0, 0), 1.2), -0.4, 0)
            out.append(inner_sharp)

    return out

