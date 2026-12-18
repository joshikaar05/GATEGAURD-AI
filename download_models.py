from urllib.request import urlretrieve
from src.utils import MODELS, PLATE_WEIGHTS
URL = "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt"

if __name__ == "__main__":
    try:
        tmp = PLATE_WEIGHTS.with_suffix(".part")
        urlretrieve(URL, tmp); tmp.replace(PLATE_WEIGHTS)
    except Exception as e:
        raise SystemExit(f"Download failed ({e}). Download manually from {URL} and save as {PLATE_WEIGHTS}")
    from ultralytics import YOLO
    YOLO(str(MODELS/"yolo11n.pt"))
    import easyocr; easyocr.Reader(["en"], gpu=False)
    print("Models ready.")
