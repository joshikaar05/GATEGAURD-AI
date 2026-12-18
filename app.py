import json
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src import database, matcher, utils
from src.ocr import PlateReader
from src.pipeline import process
from src.plate import PlateDetector
from src.vehicle import VehicleDetector

st.set_page_config(
    page_title="GateGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .gg-banner {
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #B7791F;
        background-color: rgba(183, 121, 31, 0.10);
        margin-bottom: 1rem;
    }
    .gg-ok {
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2F855A;
        background-color: rgba(47, 133, 90, 0.12);
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading EasyOCR engine...")
def reader():
    return PlateReader()


@st.cache_resource(show_spinner="Loading YOLO11 detectors...")
def detectors(weights_path):
    return VehicleDetector(), PlateDetector(weights_path)


def load_models(weights_path):
    try:
        return (*detectors(weights_path), reader())
    except Exception as e:
        st.error(f"Could not load models: {e}")
        st.stop()


def _decode_image(uploaded_file):
    try:
        img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        return img, frame
    except Exception:
        return None, None


def _extract_plate_crop_bytes(frame, plate_detector, conf):
    plates = plate_detector.detect(frame, conf=conf)
    if not plates:
        return None, None
    best_plate = max(plates, key=lambda p: p["conf"])
    x1, y1, x2, y2 = best_plate["box"]
    h, w = frame.shape[:2]
    px, py = max(2, int((x2 - x1) * 0.03)), max(2, int((y2 - y1) * 0.05))
    crop = frame[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
    ok, buf = cv2.imencode(".png", crop)
    return crop, (buf.tobytes() if ok else None)


def dashboard_page():
    st.title("GateGuard AI — Dashboard")
    st.caption(f"Verified Vehicle Registration & IN/OUT Tracking (Local Time: {utils.now_ist_str()} IST)")

    m = database.verified_dashboard_metrics()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Registered Vehicles", m["total_registered"])
    k2.metric("Vehicles Currently Inside", m["currently_inside"])
    k3.metric("Total Entries (IN)", m["total_entries"])
    k4.metric("Total Exits (OUT)", m["total_exits"])

    st.subheader("Recent Vehicle Movements")
    q = st.text_input("Search by registration number", placeholder="e.g. MH14EH7958", key="dash_search")
    df = database.load_movement_history(search=q)
    if df.empty:
        st.info("No vehicle movements recorded yet. Register vehicles and mark ENTRY/EXIT in Vehicle Verification or Entry/Exit Management.")
        return

    display_cols = ["Registration Number", "Owner", "IN Time", "OUT Time", "Duration", "Status"]
    st.dataframe(df[display_cols].head(20), hide_index=True, width="stretch")


def register_vehicle_page(weights_path, conf):
    st.title("Register Vehicle")
    st.caption("Upload 3 vehicle/number plate images, enter the manually verified registration number for each, and save to SQLite.")

    with st.form("register_three_vehicles_form"):
        entries = []
        for idx in (1, 2, 3):
            st.subheader(f"Vehicle #{idx}")
            c1, c2, c3 = st.columns(3)
            reg_num = c1.text_input(f"Registration Number #{idx} *", placeholder="e.g. MH14EH7958", key=f"reg_num_{idx}")
            owner = c2.text_input(f"Owner Name #{idx} *", placeholder="e.g. Rahul Sharma", key=f"owner_{idx}")
            vtype = c3.selectbox(
                f"Vehicle Type #{idx}",
                ["Car", "Motorcycle", "SUV", "Truck", "Bus", "Van"],
                key=f"vtype_{idx}",
            )
            up = st.file_uploader(
                f"Upload Vehicle / Number Plate Image #{idx}",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                key=f"reg_file_{idx}",
            )
            entries.append((idx, reg_num, owner, vtype, up))
            st.divider()

        submitted = st.form_submit_button("Save Registered Vehicles to SQLite", type="primary")

    if submitted:
        to_save = []
        for idx, reg_num, owner, vtype, up in entries:
            if up is None and not reg_num.strip() and not owner.strip():
                continue
            if up is None or not reg_num.strip() or not owner.strip():
                st.error(f"Vehicle #{idx}: Please provide image, registration number, and owner name.")
                return
            to_save.append((idx, reg_num, owner, vtype, up))

        if not to_save:
            st.warning("Please fill in at least one vehicle (up to 3) to register.")
            return

        _vd, pd_, _rd = load_models(weights_path)
        saved_results = []
        for idx, reg_num, owner, vtype, up in to_save:
            _img, frame = _decode_image(up)
            if frame is None:
                st.error(f"Vehicle #{idx}: Could not decode uploaded image.")
                return
            _crop, crop_bytes = _extract_plate_crop_bytes(frame, pd_, conf)
            ext = "." + up.name.split(".")[-1].lower() if "." in up.name else ".jpg"
            res = database.register_verified_vehicle(
                registration_number=reg_num,
                owner_name=owner,
                vehicle_type=vtype,
                image_items=[{"bytes": up.getvalue(), "ext": ext, "crop_bytes": crop_bytes}],
            )
            saved_results.append(res)

        for res in saved_results:
            st.success(
                f"Registered Vehicle ID #{res['vehicle_id']} | "
                f"**{res['registration_number']}** | Owner: {res['owner_name']} | "
                f"Type: {res['vehicle_type']} | Saved at {res['registration_date']} IST"
            )

    st.subheader("Currently Registered Vehicles")
    reg_df = database.list_registered_vehicles()
    if reg_df.empty:
        st.info("No vehicles registered yet.")
    else:
        st.dataframe(reg_df, hide_index=True, width="stretch")


def vehicle_verification_page(weights_path, conf, min_match_score):
    st.title("Vehicle Verification")
    st.caption(
        "Upload a vehicle or number plate image. YOLO11 detects the plate, EasyOCR provides raw text for comparison, "
        "and OpenCV image similarity matches against registered reference images."
    )

    up = st.file_uploader(
        "Upload vehicle or number plate image for verification",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="verify_upload",
    )
    if not up:
        return

    img, frame = _decode_image(up)
    if frame is None:
        st.error("Uploaded file is not a readable image.")
        return

    if st.button("Identify & Verify Vehicle", type="primary", key="verify_btn"):
        vd, pd_, rd = load_models(weights_path)
        with st.spinner("Running YOLO11 detection, EasyOCR, and OpenCV reference matching..."):
            annotated, records = process(frame, vd, pd_, rd, conf=conf)
            plate_recs = [r for r in records if r.get("crop") is not None]
            best_plate_rec = max(plate_recs, key=lambda r: r.get("plate_conf") or 0.0) if plate_recs else None
            query_crop = best_plate_rec["crop"] if best_plate_rec else None
            raw_ocr = best_plate_rec["plate"] if best_plate_rec and best_plate_rec.get("plate") else "-"
            match_res = matcher.match_registered_vehicle(frame, query_plate=query_crop, min_score=min_match_score)
        st.session_state["verify_result"] = {
            "file_id": up.file_id,
            "annotated": annotated,
            "query_crop": query_crop,
            "raw_ocr": raw_ocr,
            "match_res": match_res,
        }

    res = st.session_state.get("verify_result")
    if not res or res["file_id"] != up.file_id:
        return

    c1, c2 = st.columns(2)
    c1.image(img, caption="Uploaded Image", width="stretch")
    c2.image(res["annotated"], channels="BGR", caption="YOLO11 Detection Output", width="stretch")

    if res["query_crop"] is not None:
        st.image(res["query_crop"], channels="BGR", caption="Detected Plate Crop", width=280)

    match_res = res["match_res"]
    raw_ocr = res["raw_ocr"]
    score_pct = f"{match_res['best_score'] * 100:.1f}%"

    st.info(f"**Raw EasyOCR Prediction (for comparison only):** `{raw_ocr}`")

    if not match_res["matched"]:
        st.error(
            f"**Vehicle not recognized – manual verification required**  \n"
            f"Best OpenCV Image Matching Score: `{score_pct}` (below threshold `{min_match_score * 100:.0f}%`)."
        )
        return

    veh = match_res["vehicle"]
    st.markdown(
        f'<div class="gg-ok"><strong>Verified Registered Vehicle Match Found</strong> '
        f'(OpenCV Image Matching Score: <strong>{score_pct}</strong> — matching score, not model accuracy)</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Vehicle ID", f"#{veh['vehicle_id']}")
    m2.metric("Verified Registration", veh["registration_number"])
    m3.metric("Owner Name", veh["owner_name"])
    m4.metric("Vehicle Type", veh["vehicle_type"])

    st.caption(f"Registered on: {veh['registration_date']} IST | Full-image score: {veh['full_score']:.3f} | Plate-crop score: {veh['plate_score']:.3f}")

    b1, b2 = st.columns(2)
    if b1.button("MARK ENTRY (IN)", type="primary", key="verify_mark_in"):
        out = database.mark_entry(veh["vehicle_id"], match_score=match_res["best_score"], raw_ocr_text=raw_ocr)
        if out["ok"]:
            st.success(out["message"])
        else:
            st.warning(out["message"])

    if b2.button("MARK EXIT (OUT)", type="secondary", key="verify_mark_out"):
        out = database.mark_exit(veh["vehicle_id"], match_score=match_res["best_score"], raw_ocr_text=raw_ocr)
        if out["ok"]:
            st.success(out["message"])
        else:
            st.warning(out["message"])


def entry_exit_management_page():
    st.title("Entry / Exit Management")
    st.caption(f"Manage IN/OUT status for registered vehicles (System Time: {utils.now_ist_str()} IST).")

    reg_df = database.list_registered_vehicles()
    if reg_df.empty:
        st.info("No registered vehicles found. Register vehicles first on the **Register Vehicle** page.")
        return

    options = {
        f"#{row.vehicle_id} — {row.registration_number} ({row.owner_name}, {row.current_status})": int(row.vehicle_id)
        for row in reg_df.itertuples()
    }
    selected_label = st.selectbox("Select Registered Vehicle", list(options.keys()))
    vid = options[selected_label]
    veh = database.get_registered_vehicle_by_id(vid)

    if veh:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vehicle ID", f"#{veh['vehicle_id']}")
        c2.metric("Registration Number", veh["registration_number"])
        c3.metric("Owner Name", veh["owner_name"])
        c4.metric("Current Status", veh["current_status"])

        b1, b2 = st.columns(2)
        if b1.button("MARK ENTRY (IN)", type="primary", key="mgmt_mark_in"):
            out = database.mark_entry(vid, match_score=1.0, raw_ocr_text="-")
            if out["ok"]:
                st.success(out["message"])
                st.rerun()
            else:
                st.warning(out["message"])

        if b2.button("MARK EXIT (OUT)", type="secondary", key="mgmt_mark_out"):
            out = database.mark_exit(vid, match_score=1.0, raw_ocr_text="-")
            if out["ok"]:
                st.success(out["message"])
                st.rerun()
            else:
                st.warning(out["message"])

    st.subheader("Vehicles Currently Inside")
    inside_df = database.load_movement_history(status="INSIDE")
    if inside_df.empty:
        st.info("No registered vehicles are currently inside.")
    else:
        st.dataframe(
            inside_df[["Registration Number", "Owner", "IN Time", "OUT Time", "Duration", "Status"]],
            hide_index=True,
            width="stretch",
        )


def vehicle_history_page():
    st.title("Vehicle History")
    c1, c2 = st.columns([2, 1])
    search_q = c1.text_input("Search by registration number or owner", key="vh_search")
    status_f = c2.selectbox("Status filter", ["All", "INSIDE", "OUTSIDE"], key="vh_status")

    df = database.load_movement_history(search=search_q, status=status_f)
    if df.empty:
        st.info("No matching movement records found.")
        return

    display_cols = ["Registration Number", "Owner", "IN Time", "OUT Time", "Duration", "Status"]
    st.dataframe(df[display_cols], hide_index=True, width="stretch")
    st.download_button(
        "Export Vehicle History (CSV)",
        df[display_cols].to_csv(index=False),
        file_name="gateguard_vehicle_history.csv",
        mime="text/csv",
    )


def model_evaluation_page():
    st.title("Model Evaluation")
    st.caption("Preserved YOLO11 plate detection metrics, training/validation losses, and EasyOCR evaluation.")

    st.subheader("1. YOLO11 Number Plate Detection Metrics")
    files = sorted(utils.RESULTS.glob("detect_*.json"))
    if files:
        rows = []
        for p in files:
            d = json.loads(p.read_text())
            prec = float(d.get("precision", 0.0))
            rec = float(d.get("recall", 0.0))
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            rows.append({
                "Model": d.get("model", p.stem),
                "Type": d.get("type", ""),
                "Split": d.get("split", "test"),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-Score": round(f1, 4),
                "IoU Evaluation": "0.50 / 0.50–0.95",
                "mAP@50": round(float(d.get("mAP50", 0.0)), 4),
                "mAP@50-95": round(float(d.get("mAP50_95", 0.0)), 4),
            })
        df = pd.DataFrame(rows).set_index("Model")

        # Highlight primary fine-tuned model (or first available) in KPI cards
        primary = df.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("F1-Score", f"{primary['F1-Score']:.4f}")
        k2.metric("IoU Thresholds", "0.50 / 0.50–0.95")
        k3.metric("mAP@50", f"{primary['mAP@50']:.4f}")
        k4.metric("mAP@50-95", f"{primary['mAP@50-95']:.4f}")

        st.dataframe(df, width="stretch")
        st.bar_chart(df[["Precision", "Recall", "F1-Score", "mAP@50", "mAP@50-95"]].T, stack=False)
        st.caption(
            "Preserved test-split evaluation on `data/plates/` (1,177 train / 336 valid / 169 test images). "
            "mAP@50 uses IoU ≥ 0.50; mAP@50-95 averages AP across IoU 0.50 to 0.95 (step 0.05)."
        )
    else:
        st.info("No detection evaluation JSON files found in `results/`.")

    st.subheader("2. Training / Validation Loss (Fine-Tuning)")
    train_csv = utils.RESULTS / "train" / "results.csv"
    if train_csv.exists():
        t = pd.read_csv(train_csv)
        t.columns = t.columns.str.strip()
        last = t.iloc[-1]
        l1, l2, l3 = st.columns(3)
        l1.metric("Final Box Loss (Train / Val)", f"{last['train/box_loss']:.3f} / {last['val/box_loss']:.3f}")
        l2.metric("Final Cls Loss (Train / Val)", f"{last['train/cls_loss']:.3f} / {last['val/cls_loss']:.3f}")
        l3.metric("Final DFL Loss (Train / Val)", f"{last['train/dfl_loss']:.3f} / {last['val/dfl_loss']:.3f}")

        cols = st.columns(3)
        for idx, k in enumerate(("box", "cls", "dfl")):
            with cols[idx]:
                st.caption(f"{k.upper()} Training vs Validation Loss")
                st.line_chart(t.set_index("epoch")[[f"train/{k}_loss", f"val/{k}_loss"]])
    else:
        st.info("No training loss log found.")

    st.subheader("3. EasyOCR Recognition Evaluation")
    ocr_path = utils.RESULTS / "ocr.json"
    if ocr_path.exists():
        m = json.loads(ocr_path.read_text())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Evaluated Samples", int(m.get("samples", 0)))
        k2.metric("Character Accuracy", f"{m.get('character_accuracy', 0.0):.3f}")
        k3.metric("Exact Match Accuracy", f"{m.get('exact_accuracy', 0.0):.3f}")
        k4.metric("Character Error Rate (CER)", f"{m.get('cer', 0.0):.3f}")

        if m.get("dataset_note"):
            st.warning(f"**Dataset Size & Limitations:** {m['dataset_note']}")

        preds = m.get("predictions", [])
        if preds:
            st.markdown("**Actual vs Predicted Plate Text**")
            st.dataframe(pd.DataFrame(preds), hide_index=True, width="stretch")

        fig, ax = plt.subplots(figsize=(5, 2.8))
        metric_series = pd.Series({
            "Char Accuracy": m.get("character_accuracy", 0.0),
            "Exact Match Accuracy": m.get("exact_accuracy", 0.0),
            "Character Error Rate": m.get("cer", 0.0),
        })
        metric_series.plot.bar(ax=ax, color=["#2F855A", "#B7791F", "#C53030"])
        ax.set_ylim(0, 1.05)
        ax.set_title("OCR Evaluation Metrics")
        plt.xticks(rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No OCR evaluation found. Run `python -m src.evaluate ocr --csv data/ocr/labels.csv`.")


def main():
    st.sidebar.title("🛡️ GateGuard AI")
    st.sidebar.caption("Verified Vehicle Entry & Exit")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Register Vehicle",
            "Vehicle Verification",
            "Entry/Exit Management",
            "Vehicle History",
            "Model Evaluation",
        ],
    )

    st.sidebar.divider()
    conf = st.sidebar.slider("YOLO detection confidence", 0.1, 0.9, 0.3, 0.05)
    min_match = st.sidebar.slider("Image match threshold", 0.30, 0.95, 0.55, 0.05)

    options = {}
    if utils.FINETUNED.exists():
        options["Fine-tuned (yours)"] = utils.FINETUNED
    options["Pretrained"] = utils.PLATE_WEIGHTS
    selected_model = st.sidebar.selectbox("Plate model", list(options))
    weights_path = str(options[selected_model])

    if page == "Dashboard":
        dashboard_page()
    elif page == "Register Vehicle":
        register_vehicle_page(weights_path, conf)
    elif page == "Vehicle Verification":
        vehicle_verification_page(weights_path, conf, min_match)
    elif page == "Entry/Exit Management":
        entry_exit_management_page()
    elif page == "Vehicle History":
        vehicle_history_page()
    else:
        model_evaluation_page()


if __name__ == "__main__":
    main()
