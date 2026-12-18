# GateGuard AI: Vehicle Entry and Exit Monitoring System

## Setup (Windows, VS Code, Python 3.10-3.12)
    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python download_models.py
    streamlit run app.py

## Key Features
- **Vehicle & Plate Detection**: YOLO11 (`yolo11n.pt` + `models/plate_finetuned.pt` / `models/plate_pretrained.pt`) on uploaded images, prerecorded videos, and live local cameras.
- **Number Plate OCR**: OpenCV preprocessing + EasyOCR preserving raw OCR outputs without fabricating registration numbers.
- **Entry & Exit Management**: Separate Entry (IN) and Exit (OUT) gate feeds, parking duration calculation, unknown/unmatched exit handling, and duplicate suppression.
- **SQLite Persistence & Reports**: Vehicle registry (`Registered` / `Visitor`), gate session history, search/filtering, and CSV report export.
- **Evaluation**: Preserved YOLO11 detection metrics + OCR character accuracy, exact accuracy, CER, and per-sample actual vs predicted outputs.
If PowerShell blocks activation, choose "Command Prompt" as the VS Code terminal.
For an NVIDIA GPU, install the CUDA build of PyTorch from https://pytorch.org first.

## Model weights
- Vehicles: `yolo11n.pt` (Ultralytics, downloads automatically).
- Plates: https://huggingface.co/morsetechlab/yolov11-license-plate-detection
  (saved as `models/plate_pretrained.pt`). Check its license before reuse.

## Dataset
https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e
Sign in, download in **YOLOv11** format, unzip into `data/plates/`.
Check that the paths in `data.yaml` point to your train, valid and test folders.

## Train and evaluate
    python train.py --data data/plates/data.yaml --epochs 50
    python -m src.evaluate detect --data data/plates/data.yaml --weights models/plate_pretrained.pt
    python -m src.evaluate detect --data data/plates/data.yaml --weights models/plate_finetuned.pt
The pretrained model may have been trained on overlapping images, so its score on this set can be optimistic.

## OCR evaluation
The detection dataset has no plate text. Put cropped plates in `data/ocr/` with `labels.csv`:

    image,text
    plate1.jpg,TN33AB1234

Then run `python -m src.evaluate ocr --csv data/ocr/labels.csv`.

## Tests
    python -m unittest discover -s tests -t .

## Troubleshooting
- Webcam fails: close other camera apps, allow camera access in Windows, try index 1.
- Slow video: raise "Process every Nth frame".
