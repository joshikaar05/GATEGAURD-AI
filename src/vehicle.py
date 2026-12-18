from .utils import MODELS
CLASSES = {1: "Bicycle", 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

class VehicleDetector:
    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(MODELS/"yolo11n.pt"))  # auto-downloads if absent

    def detect(self, img, conf=0.35, track=False):
        args = dict(conf=conf, classes=list(CLASSES), verbose=False)
        r = (self.model.track(img, persist=True, **args) if track else self.model(img, **args))[0]
        return [{"box": [int(v) for v in b.xyxy[0]], "type": CLASSES[int(b.cls)],
                 "conf": float(b.conf), "id": int(b.id) if b.id is not None else None}
                for b in r.boxes]
