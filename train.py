import argparse, shutil
from ultralytics import YOLO
from src.utils import FINETUNED, RESULTS

if __name__ == "__main__":  # required on Windows
    a = argparse.ArgumentParser(); a.add_argument("--data", required=True)
    a.add_argument("--epochs", type=int, default=30); a.add_argument("--batch", type=int, default=8)
    o = a.parse_args()
    m = YOLO("yolo11n.pt")
    m.train(data=o.data, epochs=o.epochs, batch=o.batch, imgsz=640, project=str(RESULTS), name="train", exist_ok=True)
    shutil.copy(m.trainer.best, FINETUNED)
    print("Saved", FINETUNED)
