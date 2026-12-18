
import re
from collections import defaultdict
from .preprocess import variants
from .utils import clean_text


class PlateReader:
    """EasyOCR wrapper for license plate crops. Preserves raw OCR output."""

    def __init__(self):
        import easyocr
        import torch

        self.reader = easyocr.Reader(
            ["en"],
            gpu=torch.cuda.is_available(),
            verbose=False,
        )

    def validate_indian_plate(self, text):
        """
        Check common Indian vehicle registration format.
        Validates format only; never alters the OCR string.
        """
        text = clean_text(text)
        pattern = r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{1,4}$"
        return bool(re.fullmatch(pattern, text))

    def read_detailed(self, crop, min_conf=0.25):
        """
        Read plate text across preprocessed variants without modifying characters.
        Returns dict with text (cleaned uppercase alphanumeric), raw_text (raw OCR
        joined output), conf (float), and format_valid (bool).
        """
        empty = {"text": "", "raw_text": "", "conf": 0.0, "format_valid": False}
        if crop is None or crop.size == 0:
            return empty
        if len(crop.shape) < 2 or crop.shape[1] < 12 or crop.shape[0] < 8:
            return empty

        candidates = []
        counts = defaultdict(int)

        for img in variants(crop):
            found = self.reader.readtext(
                img,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                detail=1,
                paragraph=False,
            )
            if not found:
                continue

            row_h = max(1.0, img.shape[0] * 0.4)
            found.sort(key=lambda f: (round(f[0][0][1] / row_h), f[0][0][0]))

            raw_text = " ".join(str(f[1]).strip() for f in found if str(f[1]).strip())
            text = clean_text(raw_text)
            if not text:
                continue

            score = sum(float(f[2]) for f in found) / len(found)
            if score < min_conf:
                continue

            counts[text] += 1
            candidates.append((text, raw_text, score))

        if not candidates:
            return empty

        def rank_key(item):
            text, _raw, score = item
            # Prefer plausible plate lengths (>= 6 chars) and multi-variant agreement,
            # while choosing solely from raw EasyOCR candidates.
            length_ok = 1 if 6 <= len(text) <= 11 else 0
            consensus_bonus = min(counts[text] - 1, 3) * 0.05
            return (length_ok, score + consensus_bonus, len(text))

        best_text, best_raw, best_score = max(candidates, key=rank_key)
        return {
            "text": best_text,
            "raw_text": best_raw,
            "conf": float(best_score),
            "format_valid": self.validate_indian_plate(best_text),
        }

    def read(self, crop, min_conf=0.25):
        """Return (text, confidence) using the best raw OCR candidate."""
        res = self.read_detailed(crop, min_conf=min_conf)
        return res["text"], res["conf"]

