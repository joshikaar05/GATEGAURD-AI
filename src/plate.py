from pathlib import Path

class PlateDetector:
    def __init__(self, weights):
        if not Path(weights).exists():
            raise FileNotFoundError(f"Missing {weights}. Run: python download_models.py")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))

    def detect(self, img, conf=0.3):
        r = self.model(img, conf=conf, verbose=False)[0]
        return [{"box": [int(v) for v in b.xyxy[0]], "conf": float(b.conf)} for b in r.boxes]
