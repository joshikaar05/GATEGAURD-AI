"""python -m src.evaluate detect --data data/plates/data.yaml --weights models/plate_pretrained.pt
   python -m src.evaluate ocr --csv data/ocr/labels.csv   (columns: image,text ; images are plate crops)"""
import argparse, json
from pathlib import Path
import pandas as pd
from .utils import RESULTS, clean_text

def edit_distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j]+1, row[j-1]+1, prev+(x != y))
    return row[-1]

def ocr_metrics(pairs):
    pairs = [(clean_text(t), clean_text(p)) for t, p in pairs if clean_text(t)]
    if not pairs: raise ValueError("No labelled samples.")
    cer = sum(edit_distance(t, p) for t, p in pairs) / sum(len(t) for t, _ in pairs)
    return {"samples": len(pairs), "character_accuracy": max(0, 1-cer),
            "exact_accuracy": sum(t == p for t, p in pairs)/len(pairs), "cer": cer}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["detect", "ocr"])
    a.add_argument("--data")
    a.add_argument("--weights")
    a.add_argument("--csv")
    a.add_argument("--split", default="test")
    o = a.parse_args()

    if o.mode == "detect":
        from ultralytics import YOLO

        m = YOLO(o.weights).val(data=o.data, split=o.split)
        name = Path(o.weights).stem

        res = {
            "model": name,
            "type": "fine-tuned (yours)" if "finetuned" in name else "pretrained",
            "split": o.split,
            "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "mAP50": float(m.box.map50),
            "mAP50_95": float(m.box.map)
        }

        out = RESULTS / f"detect_{name}.json"

    else:
        import cv2
        from .ocr import PlateReader

        reader = PlateReader()
        pairs = []
        predictions = []

        df_csv = pd.read_csv(o.csv, dtype=str, keep_default_na=False)
        for row in df_csv.itertuples():
            img = cv2.imread(str(Path(o.csv).parent / row.image))

            if img is None:
                raise SystemExit(f"Cannot read {row.image}")

            actual = clean_text(row.text)
            detail = reader.read_detailed(img)
            predicted = clean_text(detail["text"])

            pairs.append((actual, predicted))
            dist = edit_distance(actual, predicted)
            char_acc = max(0.0, 1.0 - (dist / max(1, len(actual))))
            predictions.append({
                "image": row.image,
                "actual": actual,
                "predicted": predicted,
                "raw_ocr": detail["raw_text"],
                "confidence": round(float(detail["conf"]), 4),
                "exact_match": actual == predicted,
                "char_accuracy": round(char_acc, 4),
            })

            print(f"\nImage: {row.image}")
            print(f"Actual:    {actual}")
            print(f"Predicted: {predicted} (conf: {detail['conf']:.3f})")
            print(f"Correct:   {actual == predicted}")

        res = ocr_metrics(pairs)
        res["dataset_note"] = (
            f"Evaluated on {res['samples']} labelled plate crop(s) from {o.csv}. "
            "Small sample size and cropped plate artifacts (borders, rivets, low resolution) "
            "limit statistical generalization; raw OCR outputs are reported without rule-based rewriting."
        )
        res["predictions"] = predictions
        out = RESULTS / "ocr.json"

    out.write_text(json.dumps(res, indent=2))
    print(res)

if __name__ == "__main__": main()
