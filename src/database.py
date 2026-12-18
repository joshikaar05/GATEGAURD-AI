import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from .utils import DATA, IST, REGISTERED_DIR, ROOT, clean_text, format_duration, now_ist, now_ist_str

DB = DATA / "history.db"
TS_FMT = "%Y-%m-%d %H:%M:%S"


def _parse_ts(ts_str):
    if not ts_str:
        return None
    for fmt in (TS_FMT, "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(str(ts_str)[:19], fmt)
        except ValueError:
            continue
    return None


def _fmt_ts(dt=None):
    if dt is None:
        dt = datetime.now()
    if isinstance(dt, str):
        parsed = _parse_ts(dt)
        return parsed.strftime(TS_FMT) if parsed else dt
    return dt.strftime(TS_FMT)


def _ensure_columns(conn, table, expected):
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col, col_type in expected.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")


def _con():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.execute(
        """CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY,
            time TEXT,
            source TEXT,
            vehicle TEXT,
            plate TEXT,
            vehicle_conf REAL,
            plate_conf REAL,
            ocr_conf REAL,
            gate_direction TEXT DEFAULT 'DETECTION',
            feed_mode TEXT DEFAULT 'image',
            raw_plate TEXT DEFAULT ''
        )"""
    )
    _ensure_columns(
        c,
        "history",
        {
            "gate_direction": "TEXT DEFAULT 'DETECTION'",
            "feed_mode": "TEXT DEFAULT 'image'",
            "raw_plate": "TEXT DEFAULT ''",
        },
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS vehicles(
            plate TEXT PRIMARY KEY,
            vehicle_type TEXT DEFAULT 'Unknown',
            category TEXT DEFAULT 'Visitor',
            owner_name TEXT DEFAULT '',
            label TEXT DEFAULT '',
            notes TEXT DEFAULT '',
            created_at TEXT,
            updated_at TEXT
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS gate_sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT,
            raw_plate TEXT DEFAULT '',
            vehicle_type TEXT DEFAULT 'Unknown',
            vehicle_category TEXT DEFAULT 'Visitor',
            entry_time TEXT,
            exit_time TEXT,
            duration_seconds REAL,
            status TEXT NOT NULL,
            entry_source TEXT DEFAULT '',
            exit_source TEXT DEFAULT '',
            entry_conf REAL,
            exit_conf REAL,
            ocr_conf REAL DEFAULT 0.0,
            notes TEXT DEFAULT ''
        )"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_gate_sessions_plate_status ON gate_sessions(plate, status)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_history_plate_time ON history(plate, time)")
    c.execute(
        """CREATE TABLE IF NOT EXISTS registered_vehicles(
            vehicle_id INTEGER PRIMARY KEY AUTOINCREMENT,
            registration_number TEXT UNIQUE NOT NULL,
            owner_name TEXT NOT NULL,
            vehicle_type TEXT NOT NULL,
            registration_date TEXT NOT NULL
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS vehicle_reference_images(
            image_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER NOT NULL,
            image_path TEXT NOT NULL,
            plate_crop_path TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(vehicle_id) REFERENCES registered_vehicles(vehicle_id) ON DELETE CASCADE
        )"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS vehicle_movement_history(
            movement_id INTEGER PRIMARY KEY AUTOINCREMENT,
            vehicle_id INTEGER NOT NULL,
            registration_number TEXT NOT NULL,
            owner_name TEXT NOT NULL,
            vehicle_type TEXT NOT NULL,
            in_time TEXT NOT NULL,
            out_time TEXT NOT NULL DEFAULT '-',
            duration TEXT NOT NULL DEFAULT 'In Progress',
            duration_seconds INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            match_score REAL NOT NULL DEFAULT 0.0,
            raw_ocr_text TEXT NOT NULL DEFAULT '-',
            FOREIGN KEY(vehicle_id) REFERENCES registered_vehicles(vehicle_id) ON DELETE CASCADE
        )"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_ref_img_vehicle ON vehicle_reference_images(vehicle_id)")
    c.execute("CREATE INDEX IF NOT EXISTS idx_mov_hist_vehicle_status ON vehicle_movement_history(vehicle_id, status)")
    return c


def save(records, source, gate_direction="DETECTION", feed_mode="image", event_time=None):
    """Save detection records into raw history table."""
    if not records:
        return
    base_dt = _parse_ts(_fmt_ts(event_time)) if event_time is not None else datetime.now()
    rows = []
    for r in records:
        offset = float(r.get("frame_offset_sec") or 0.0)
        ts = (base_dt + timedelta(seconds=offset)).strftime(TS_FMT)
        rows.append(
            (
                ts,
                source,
                r.get("vehicle", "Unknown"),
                r.get("plate", ""),
                r.get("vehicle_conf"),
                r.get("plate_conf"),
                r.get("ocr_conf", 0.0),
                gate_direction,
                feed_mode,
                r.get("raw_plate", r.get("plate", "")),
            )
        )
    with closing(_con()) as c, c:
        c.executemany(
            """INSERT INTO history(
                time, source, vehicle, plate, vehicle_conf, plate_conf, ocr_conf,
                gate_direction, feed_mode, raw_plate
            ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )


def load():
    with closing(_con()) as c:
        return pd.read_sql("SELECT * FROM history ORDER BY id DESC", c)


def clear(include_vehicles=False):
    with closing(_con()) as c, c:
        c.execute("DELETE FROM history")
        c.execute("DELETE FROM gate_sessions")
        if include_vehicles:
            c.execute("DELETE FROM vehicles")


def upsert_vehicle(plate, vehicle_type="Car", category="Registered", owner_name="", label="", notes=""):
    """Create or update a vehicle record in the registry."""
    norm = clean_text(plate)
    if not norm:
        raise ValueError("Plate number is required.")
    if category not in ("Registered", "Visitor"):
        category = "Visitor"
    now = _fmt_ts()
    with closing(_con()) as c, c:
        existing = c.execute("SELECT plate FROM vehicles WHERE plate = ?", (norm,)).fetchone()
        if existing:
            c.execute(
                """UPDATE vehicles
                   SET vehicle_type=?, category=?, owner_name=?, label=?, notes=?, updated_at=?
                   WHERE plate=?""",
                (vehicle_type or "Unknown", category, owner_name.strip(), label.strip(), notes.strip(), now, norm),
            )
        else:
            c.execute(
                """INSERT INTO vehicles(plate, vehicle_type, category, owner_name, label, notes, created_at, updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (norm, vehicle_type or "Unknown", category, owner_name.strip(), label.strip(), notes.strip(), now, now),
            )
        # Sync category onto open or historical sessions for display consistency
        c.execute("UPDATE gate_sessions SET vehicle_category=? WHERE plate=?", (category, norm))
    return norm


def delete_vehicle(plate):
    norm = clean_text(plate)
    with closing(_con()) as c, c:
        c.execute("DELETE FROM vehicles WHERE plate = ?", (norm,))


def get_vehicle(plate):
    norm = clean_text(plate)
    if not norm:
        return None
    with closing(_con()) as c:
        row = c.execute("SELECT * FROM vehicles WHERE plate = ?", (norm,)).fetchone()
        return dict(row) if row else None


def load_vehicles(search="", category=None):
    """Load vehicle registry enriched with visit count and current gate status."""
    with closing(_con()) as c:
        df = pd.read_sql("SELECT * FROM vehicles ORDER BY updated_at DESC, plate ASC", c)
        sessions = pd.read_sql("SELECT plate, status, entry_time, exit_time FROM gate_sessions ORDER BY id DESC", c)

    if df.empty:
        return pd.DataFrame(
            columns=[
                "plate", "vehicle_type", "category", "owner_name", "label",
                "notes", "current_status", "total_visits", "last_activity", "updated_at",
            ]
        )

    if not sessions.empty:
        counts = sessions.groupby("plate").size().to_dict()
        latest_status = {}
        latest_activity = {}
        for row in sessions.itertuples():
            if row.plate not in latest_status:
                latest_status[row.plate] = row.status
                latest_activity[row.plate] = row.exit_time or row.entry_time or ""
        df["current_status"] = df["plate"].map(lambda p: latest_status.get(p, "NOT_SEEN"))
        df["total_visits"] = df["plate"].map(lambda p: int(counts.get(p, 0)))
        df["last_activity"] = df["plate"].map(lambda p: latest_activity.get(p, ""))
    else:
        df["current_status"] = "NOT_SEEN"
        df["total_visits"] = 0
        df["last_activity"] = ""

    if category and category != "All":
        df = df[df["category"] == category]
    if search:
        q = clean_text(search)
        q_raw = search.strip().lower()
        mask = (
            df["plate"].fillna("").str.contains(q, na=False)
            | df["owner_name"].fillna("").str.lower().str.contains(q_raw, na=False)
            | df["label"].fillna("").str.lower().str.contains(q_raw, na=False)
        )
        df = df[mask]
    return df.reset_index(drop=True)


def record_gate_events(records, direction, source, feed_mode="prerecorded_video", base_time=None, cooldown_seconds=60):
    """
    Record IN or OUT gate events into SQLite, matching exits to active entries,
    computing parking duration, handling unknown/unmatched vehicles, and avoiding duplicates.
    Returns a list of per-record outcome dicts.
    """
    direction = str(direction).upper()
    if direction not in ("IN", "OUT"):
        raise ValueError("direction must be 'IN' or 'OUT'")

    base_dt = _parse_ts(_fmt_ts(base_time)) if base_time is not None else datetime.now()
    outcomes = []

    with closing(_con()) as c, c:
        for r in records:
            plate = clean_text(r.get("plate", ""))
            raw_plate = str(r.get("raw_plate") or plate)
            v_type = r.get("vehicle") or "Unknown"
            p_conf = r.get("plate_conf")
            v_conf = r.get("vehicle_conf")
            o_conf = float(r.get("ocr_conf") or 0.0)
            offset = float(r.get("frame_offset_sec") or 0.0)
            event_dt = base_dt + timedelta(seconds=offset)
            event_ts = event_dt.strftime(TS_FMT)

            if not plate:
                # Log unreadable/plate-less detection to raw history only if a vehicle or plate was spotted
                if p_conf is not None or v_type != "Unknown":
                    c.execute(
                        """INSERT INTO history(
                            time, source, vehicle, plate, vehicle_conf, plate_conf, ocr_conf,
                            gate_direction, feed_mode, raw_plate
                        ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (event_ts, source, v_type, "", v_conf, p_conf, o_conf, direction, feed_mode, ""),
                    )
                outcomes.append({
                    "plate": "",
                    "raw_plate": "",
                    "vehicle_type": v_type,
                    "direction": direction,
                    "action": "UNREADABLE",
                    "message": "Detected vehicle/plate without readable registration number.",
                    "timestamp": event_ts,
                    "duration": "-",
                })
                continue

            # Ensure vehicle exists in registry (auto-register unknown plate as Visitor)
            veh = c.execute("SELECT category, vehicle_type FROM vehicles WHERE plate = ?", (plate,)).fetchone()
            if veh is None:
                v_cat = "Visitor"
                c.execute(
                    """INSERT INTO vehicles(plate, vehicle_type, category, owner_name, label, notes, created_at, updated_at)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (plate, v_type, v_cat, "", "", "Auto-created from gate detection", event_ts, event_ts),
                )
            else:
                v_cat = veh["category"] or "Visitor"
                if veh["vehicle_type"] in (None, "", "Unknown") and v_type != "Unknown":
                    c.execute("UPDATE vehicles SET vehicle_type=?, updated_at=? WHERE plate=?", (v_type, event_ts, plate))

            if direction == "IN":
                active = c.execute(
                    "SELECT * FROM gate_sessions WHERE plate = ? AND status = 'INSIDE' ORDER BY id DESC LIMIT 1",
                    (plate,),
                ).fetchone()
                if active is not None:
                    # Avoid duplicate entry for vehicle already inside
                    if p_conf is not None and (active["entry_conf"] is None or p_conf > active["entry_conf"]):
                        c.execute(
                            "UPDATE gate_sessions SET entry_conf=?, ocr_conf=MAX(ocr_conf, ?) WHERE id=?",
                            (p_conf, o_conf, active["id"]),
                        )
                    outcomes.append({
                        "plate": plate,
                        "raw_plate": raw_plate,
                        "vehicle_type": v_type,
                        "vehicle_category": v_cat,
                        "direction": "IN",
                        "action": "DUPLICATE_INSIDE_SKIPPED",
                        "message": f"Already INSIDE since {active['entry_time']}; duplicate entry skipped.",
                        "timestamp": event_ts,
                        "duration": "-",
                    })
                    continue

                c.execute(
                    """INSERT INTO gate_sessions(
                        plate, raw_plate, vehicle_type, vehicle_category, entry_time, exit_time,
                        duration_seconds, status, entry_source, exit_source, entry_conf, exit_conf, ocr_conf, notes
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        plate, raw_plate, v_type, v_cat, event_ts, None,
                        None, "INSIDE", source, "", p_conf, None, o_conf,
                        "Unknown vehicle type" if v_type == "Unknown" else "",
                    ),
                )
                c.execute(
                    """INSERT INTO history(
                        time, source, vehicle, plate, vehicle_conf, plate_conf, ocr_conf,
                        gate_direction, feed_mode, raw_plate
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (event_ts, source, v_type, plate, v_conf, p_conf, o_conf, "IN", feed_mode, raw_plate),
                )
                outcomes.append({
                    "plate": plate,
                    "raw_plate": raw_plate,
                    "vehicle_type": v_type,
                    "vehicle_category": v_cat,
                    "direction": "IN",
                    "action": "CHECKED_IN",
                    "message": f"Recorded ENTRY ({v_cat}) at {event_ts}.",
                    "timestamp": event_ts,
                    "duration": "-",
                })

            else:  # direction == "OUT"
                active = c.execute(
                    "SELECT * FROM gate_sessions WHERE plate = ? AND status = 'INSIDE' ORDER BY id DESC LIMIT 1",
                    (plate,),
                ).fetchone()
                if active is not None:
                    entry_dt = _parse_ts(active["entry_time"])
                    dur_sec = max(0.0, (event_dt - entry_dt).total_seconds()) if entry_dt else 0.0
                    c.execute(
                        """UPDATE gate_sessions
                           SET exit_time=?, duration_seconds=?, status='EXITED', exit_source=?, exit_conf=?,
                               ocr_conf=MAX(ocr_conf, ?)
                           WHERE id=?""",
                        (event_ts, dur_sec, source, p_conf, o_conf, active["id"]),
                    )
                    c.execute(
                        """INSERT INTO history(
                            time, source, vehicle, plate, vehicle_conf, plate_conf, ocr_conf,
                            gate_direction, feed_mode, raw_plate
                        ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (event_ts, source, v_type, plate, v_conf, p_conf, o_conf, "OUT", feed_mode, raw_plate),
                    )
                    dur_str = format_duration(dur_sec)
                    outcomes.append({
                        "plate": plate,
                        "raw_plate": raw_plate,
                        "vehicle_type": v_type,
                        "vehicle_category": v_cat,
                        "direction": "OUT",
                        "action": "CHECKED_OUT",
                        "message": f"Matched entry ({active['entry_time']}). Duration: {dur_str}.",
                        "timestamp": event_ts,
                        "duration": dur_str,
                    })
                else:
                    # Deduplicate repeated OUT detections within cooldown_seconds
                    recent_out = c.execute(
                        "SELECT exit_time, status FROM gate_sessions WHERE plate = ? AND exit_time IS NOT NULL ORDER BY id DESC LIMIT 1",
                        (plate,),
                    ).fetchone()
                    if recent_out and cooldown_seconds > 0:
                        last_out_dt = _parse_ts(recent_out["exit_time"])
                        if last_out_dt and abs((event_dt - last_out_dt).total_seconds()) < cooldown_seconds:
                            outcomes.append({
                                "plate": plate,
                                "raw_plate": raw_plate,
                                "vehicle_type": v_type,
                                "vehicle_category": v_cat,
                                "direction": "OUT",
                                "action": "DUPLICATE_EXIT_SKIPPED",
                                "message": f"Recent exit already recorded at {recent_out['exit_time']}; duplicate skipped.",
                                "timestamp": event_ts,
                                "duration": "-",
                            })
                            continue

                    c.execute(
                        """INSERT INTO gate_sessions(
                            plate, raw_plate, vehicle_type, vehicle_category, entry_time, exit_time,
                            duration_seconds, status, entry_source, exit_source, entry_conf, exit_conf, ocr_conf, notes
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            plate, raw_plate, v_type, v_cat, None, event_ts,
                            None, "UNMATCHED_EXIT", "", source, None, p_conf, o_conf,
                            "Exit detected with no matching active entry record",
                        ),
                    )
                    c.execute(
                        """INSERT INTO history(
                            time, source, vehicle, plate, vehicle_conf, plate_conf, ocr_conf,
                            gate_direction, feed_mode, raw_plate
                        ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (event_ts, source, v_type, plate, v_conf, p_conf, o_conf, "OUT", feed_mode, raw_plate),
                    )
                    outcomes.append({
                        "plate": plate,
                        "raw_plate": raw_plate,
                        "vehicle_type": v_type,
                        "vehicle_category": v_cat,
                        "direction": "OUT",
                        "action": "UNMATCHED_EXIT",
                        "message": f"Recorded UNMATCHED EXIT at {event_ts} (no active IN record).",
                        "timestamp": event_ts,
                        "duration": "-",
                    })

    return outcomes


def load_sessions(status=None, search="", vehicle_type=None, category=None, date_from=None, date_to=None):
    """Load gate entry/exit sessions with formatted parking duration and optional filters."""
    with closing(_con()) as c:
        df = pd.read_sql("SELECT * FROM gate_sessions ORDER BY id DESC", c)

    if df.empty:
        df["duration_formatted"] = []
        return df

    df["duration_formatted"] = df["duration_seconds"].map(format_duration)

    if status and status != "All":
        df = df[df["status"] == status]
    if vehicle_type and vehicle_type != "All":
        df = df[df["vehicle_type"] == vehicle_type]
    if category and category != "All":
        df = df[df["vehicle_category"] == category]
    if search:
        q = clean_text(search)
        q_raw = search.strip().lower()
        mask = (
            df["plate"].fillna("").str.contains(q, na=False)
            | df["raw_plate"].fillna("").str.lower().str.contains(q_raw, na=False)
            | df["notes"].fillna("").str.lower().str.contains(q_raw, na=False)
        )
        df = df[mask]
    if date_from:
        start_str = str(date_from)
        ts_col = df["entry_time"].fillna(df["exit_time"]).fillna("")
        df = df[ts_col.str[:10] >= start_str]
    if date_to:
        end_str = str(date_to)
        ts_col = df["entry_time"].fillna(df["exit_time"]).fillna("")
        df = df[ts_col.str[:10] <= end_str]

    return df.reset_index(drop=True)


def dashboard_metrics():
    """Compute real GateGuard AI summary metrics from SQLite."""
    with closing(_con()) as c:
        total_vehicles = c.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0]
        registered_vehicles = c.execute("SELECT COUNT(*) FROM vehicles WHERE category='Registered'").fetchone()[0]
        visitor_vehicles = c.execute("SELECT COUNT(*) FROM vehicles WHERE category='Visitor'").fetchone()[0]
        currently_inside = c.execute("SELECT COUNT(*) FROM gate_sessions WHERE status='INSIDE'").fetchone()[0]
        entry_count = c.execute("SELECT COUNT(*) FROM gate_sessions WHERE entry_time IS NOT NULL").fetchone()[0]
        exit_count = c.execute("SELECT COUNT(*) FROM gate_sessions WHERE exit_time IS NOT NULL").fetchone()[0]
        exited_matched = c.execute("SELECT COUNT(*) FROM gate_sessions WHERE status='EXITED'").fetchone()[0]
        unmatched_exits = c.execute("SELECT COUNT(*) FROM gate_sessions WHERE status='UNMATCHED_EXIT'").fetchone()[0]
        unreadable_detections = c.execute("SELECT COUNT(*) FROM history WHERE COALESCE(plate, '') = ''").fetchone()[0]
        total_detections = c.execute("SELECT COUNT(*) FROM history").fetchone()[0]
    return {
        "total_vehicles": int(total_vehicles),
        "registered_vehicles": int(registered_vehicles),
        "visitor_vehicles": int(visitor_vehicles),
        "currently_inside": int(currently_inside),
        "entry_count": int(entry_count),
        "exit_count": int(exit_count),
        "exited_matched": int(exited_matched),
        "unmatched_exits": int(unmatched_exits),
        "unreadable_detections": int(unreadable_detections),
        "total_detections": int(total_detections),
    }


def _safe_filename(name):
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))
    return stem[:60] or "vehicle"


def resolve_project_path(rel_or_abs_path):
    """Resolve stored relative project path (or existing absolute path) to Path."""
    p = Path(str(rel_or_abs_path))
    if p.is_absolute():
        return p
    return ROOT / p


def register_verified_vehicle(
    registration_number,
    owner_name,
    vehicle_type,
    image_items,
    storage_dir=None,
):
    """
    Register or update a manually verified vehicle and save reference image(s) permanently.
    image_items: list of dicts with {"bytes": bytes, "ext": str, "crop_bytes": Optional[bytes]}
                 or raw (bytes, ext) tuples.
    Returns dict with vehicle_id, registration_number, image_count.
    """
    reg = clean_text(registration_number)
    owner = str(owner_name or "").strip()
    vtype = str(vehicle_type or "").strip() or "Car"

    if not reg:
        raise ValueError("Registration number is required.")
    if not owner:
        raise ValueError("Owner name is required.")
    if not image_items:
        raise ValueError("At least one reference image is required.")

    target_dir = Path(storage_dir) if storage_dir is not None else REGISTERED_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    now_str = now_ist_str()

    with closing(_con()) as c, c:
        existing = c.execute(
            "SELECT vehicle_id FROM registered_vehicles WHERE registration_number = ?",
            (reg,),
        ).fetchone()
        if existing is not None:
            vehicle_id = int(existing["vehicle_id"])
            c.execute(
                """UPDATE registered_vehicles
                   SET owner_name=?, vehicle_type=?, registration_date=?
                   WHERE vehicle_id=?""",
                (owner, vtype, now_str, vehicle_id),
            )
        else:
            cur = c.execute(
                """INSERT INTO registered_vehicles(
                    registration_number, owner_name, vehicle_type, registration_date
                ) VALUES(?,?,?,?)""",
                (reg, owner, vtype, now_str),
            )
            vehicle_id = int(cur.lastrowid)

        stamp = now_ist().strftime("%Y%m%d_%H%M%S_%f")
        saved_count = 0
        for idx, item in enumerate(image_items, start=1):
            if isinstance(item, tuple):
                img_bytes, ext = item[0], item[1]
                crop_bytes = item[2] if len(item) > 2 else None
            else:
                img_bytes = item["bytes"]
                ext = item.get("ext", ".jpg")
                crop_bytes = item.get("crop_bytes")

            ext = ext if str(ext).startswith(".") else f".{ext}"
            if ext.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                ext = ".jpg"

            fname = f"veh_{vehicle_id}_{_safe_filename(reg)}_{stamp}_{idx}{ext.lower()}"
            full_path = target_dir / fname
            full_path.write_bytes(img_bytes)

            try:
                rel_img_path = full_path.relative_to(ROOT).as_posix()
            except ValueError:
                rel_img_path = str(full_path)

            if crop_bytes:
                crop_fname = f"veh_{vehicle_id}_{_safe_filename(reg)}_{stamp}_{idx}_plate.png"
                crop_full_path = target_dir / crop_fname
                crop_full_path.write_bytes(crop_bytes)
                try:
                    rel_crop_path = crop_full_path.relative_to(ROOT).as_posix()
                except ValueError:
                    rel_crop_path = str(crop_full_path)
            else:
                rel_crop_path = rel_img_path

            c.execute(
                """INSERT INTO vehicle_reference_images(
                    vehicle_id, image_path, plate_crop_path, created_at
                ) VALUES(?,?,?,?)""",
                (vehicle_id, rel_img_path, rel_crop_path, now_str),
            )
            saved_count += 1

    return {
        "vehicle_id": vehicle_id,
        "registration_number": reg,
        "owner_name": owner,
        "vehicle_type": vtype,
        "registration_date": now_str,
        "image_count": saved_count,
    }


def list_registered_vehicles(search=""):
    """Return DataFrame of registered vehicles with reference image count and current status."""
    with closing(_con()) as c:
        df = pd.read_sql(
            """SELECT rv.vehicle_id, rv.registration_number, rv.owner_name,
                      rv.vehicle_type, rv.registration_date,
                      COUNT(vri.image_id) AS reference_images
               FROM registered_vehicles rv
               LEFT JOIN vehicle_reference_images vri ON rv.vehicle_id = vri.vehicle_id
               GROUP BY rv.vehicle_id
               ORDER BY rv.vehicle_id DESC""",
            c,
        )
        mov = pd.read_sql(
            "SELECT vehicle_id, status, in_time, out_time FROM vehicle_movement_history ORDER BY movement_id DESC",
            c,
        )

    if df.empty:
        return pd.DataFrame(
            columns=[
                "vehicle_id", "registration_number", "owner_name", "vehicle_type",
                "reference_images", "current_status", "registration_date",
            ]
        )

    latest_status = {}
    if not mov.empty:
        for row in mov.itertuples():
            if row.vehicle_id not in latest_status:
                latest_status[row.vehicle_id] = row.status

    df["current_status"] = df["vehicle_id"].map(lambda vid: latest_status.get(vid, "OUTSIDE"))
    if search:
        q = clean_text(search)
        q_raw = search.strip().lower()
        mask = (
            df["registration_number"].str.contains(q, na=False)
            | df["owner_name"].str.lower().str.contains(q_raw, na=False)
        )
        df = df[mask]
    return df.reset_index(drop=True)


def get_registered_vehicle_by_id(vehicle_id):
    with closing(_con()) as c:
        row = c.execute(
            "SELECT * FROM registered_vehicles WHERE vehicle_id = ?",
            (int(vehicle_id),),
        ).fetchone()
        if not row:
            return None
        imgs = c.execute(
            "SELECT * FROM vehicle_reference_images WHERE vehicle_id = ? ORDER BY image_id ASC",
            (int(vehicle_id),),
        ).fetchall()
        latest_mov = c.execute(
            "SELECT * FROM vehicle_movement_history WHERE vehicle_id = ? ORDER BY movement_id DESC LIMIT 1",
            (int(vehicle_id),),
        ).fetchone()
    d = dict(row)
    d["images"] = [dict(i) for i in imgs]
    d["current_status"] = latest_mov["status"] if latest_mov else "OUTSIDE"
    return d


def get_all_reference_records():
    """Return all registered reference images joined with their verified vehicle metadata."""
    with closing(_con()) as c:
        rows = c.execute(
            """SELECT rv.vehicle_id, rv.registration_number, rv.owner_name,
                      rv.vehicle_type, rv.registration_date,
                      vri.image_id, vri.image_path, vri.plate_crop_path
               FROM vehicle_reference_images vri
               JOIN registered_vehicles rv ON rv.vehicle_id = vri.vehicle_id
               ORDER BY rv.vehicle_id ASC, vri.image_id ASC"""
        ).fetchall()
    return [dict(r) for r in rows]


def delete_registered_vehicle(vehicle_id):
    """Delete a registered vehicle, its movement history, and stored reference image files."""
    vid = int(vehicle_id)
    with closing(_con()) as c, c:
        imgs = c.execute(
            "SELECT image_path, plate_crop_path FROM vehicle_reference_images WHERE vehicle_id = ?",
            (vid,),
        ).fetchall()
        c.execute("DELETE FROM vehicle_movement_history WHERE vehicle_id = ?", (vid,))
        c.execute("DELETE FROM vehicle_reference_images WHERE vehicle_id = ?", (vid,))
        c.execute("DELETE FROM registered_vehicles WHERE vehicle_id = ?", (vid,))

    for row in imgs:
        for p_str in (row["image_path"], row["plate_crop_path"]):
            if not p_str:
                continue
            p = resolve_project_path(p_str)
            if p.exists() and p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass


def mark_entry(vehicle_id, match_score=0.0, raw_ocr_text="-"):
    """Record vehicle ENTRY (IN) in Asia/Kolkata time, preventing duplicate INSIDE entries."""
    vid = int(vehicle_id)
    now_str = now_ist_str()
    ocr_val = clean_text(raw_ocr_text) or "-"

    with closing(_con()) as c, c:
        veh = c.execute(
            "SELECT * FROM registered_vehicles WHERE vehicle_id = ?",
            (vid,),
        ).fetchone()
        if veh is None:
            raise ValueError(f"Registered vehicle ID {vid} not found.")

        active = c.execute(
            """SELECT movement_id, in_time FROM vehicle_movement_history
               WHERE vehicle_id = ? AND status = 'INSIDE'
               ORDER BY movement_id DESC LIMIT 1""",
            (vid,),
        ).fetchone()
        if active is not None:
            return {
                "ok": False,
                "action": "DUPLICATE_ENTRY_BLOCKED",
                "registration_number": veh["registration_number"],
                "in_time": active["in_time"],
                "message": (
                    f"Duplicate entry blocked: {veh['registration_number']} is already INSIDE "
                    f"since {active['in_time']}."
                ),
            }

        cur = c.execute(
            """INSERT INTO vehicle_movement_history(
                vehicle_id, registration_number, owner_name, vehicle_type,
                in_time, out_time, duration, duration_seconds, status, match_score, raw_ocr_text
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                vid,
                veh["registration_number"],
                veh["owner_name"],
                veh["vehicle_type"],
                now_str,
                "-",
                "In Progress",
                0,
                "INSIDE",
                round(float(match_score or 0.0), 4),
                ocr_val,
            ),
        )
        return {
            "ok": True,
            "action": "ENTRY_RECORDED",
            "movement_id": int(cur.lastrowid),
            "vehicle_id": vid,
            "registration_number": veh["registration_number"],
            "owner_name": veh["owner_name"],
            "vehicle_type": veh["vehicle_type"],
            "in_time": now_str,
            "status": "INSIDE",
            "message": f"ENTRY (IN) recorded for {veh['registration_number']} at {now_str} IST.",
        }


def mark_exit(vehicle_id, match_score=0.0, raw_ocr_text="-"):
    """Find latest active INSIDE entry for vehicle, compute duration, and mark OUTSIDE."""
    vid = int(vehicle_id)
    out_dt = now_ist()
    out_str = out_dt.strftime(TS_FMT)

    with closing(_con()) as c, c:
        veh = c.execute(
            "SELECT * FROM registered_vehicles WHERE vehicle_id = ?",
            (vid,),
        ).fetchone()
        if veh is None:
            raise ValueError(f"Registered vehicle ID {vid} not found.")

        active = c.execute(
            """SELECT * FROM vehicle_movement_history
               WHERE vehicle_id = ? AND status = 'INSIDE'
               ORDER BY movement_id DESC LIMIT 1""",
            (vid,),
        ).fetchone()
        if active is None:
            return {
                "ok": False,
                "action": "INVALID_EXIT_BLOCKED",
                "registration_number": veh["registration_number"],
                "message": (
                    f"Invalid exit blocked: {veh['registration_number']} has no active INSIDE entry."
                ),
            }

        in_dt = _parse_ts(active["in_time"])
        if in_dt is not None:
            in_dt = in_dt.replace(tzinfo=IST)
            secs = max(0, int((out_dt - in_dt).total_seconds()))
        else:
            secs = 0
        dur_str = format_duration(secs)

        c.execute(
            """UPDATE vehicle_movement_history
               SET out_time=?, duration=?, duration_seconds=?, status='OUTSIDE'
               WHERE movement_id=?""",
            (out_str, dur_str, secs, active["movement_id"]),
        )
        return {
            "ok": True,
            "action": "EXIT_RECORDED",
            "movement_id": int(active["movement_id"]),
            "vehicle_id": vid,
            "registration_number": veh["registration_number"],
            "owner_name": veh["owner_name"],
            "vehicle_type": veh["vehicle_type"],
            "in_time": active["in_time"],
            "out_time": out_str,
            "duration": dur_str,
            "duration_seconds": secs,
            "status": "OUTSIDE",
            "message": (
                f"EXIT (OUT) recorded for {veh['registration_number']} at {out_str} IST "
                f"(Duration: {dur_str})."
            ),
        }


def load_movement_history(search="", status="All"):
    """Load verified vehicle movement history with zero null/empty display values."""
    with closing(_con()) as c:
        df = pd.read_sql(
            """SELECT movement_id, vehicle_id, registration_number, owner_name,
                      vehicle_type, in_time, out_time, duration, duration_seconds,
                      status, match_score, raw_ocr_text
               FROM vehicle_movement_history
               ORDER BY movement_id DESC""",
            c,
        )

    if df.empty:
        return pd.DataFrame(
            columns=[
                "movement_id", "vehicle_id", "Registration Number", "Owner",
                "Vehicle Type", "IN Time", "OUT Time", "Duration", "Status",
                "Match Score", "Raw OCR",
            ]
        )

    df["out_time"] = df["out_time"].replace("", "-").fillna("-")
    df["duration"] = df["duration"].replace("", "-").fillna("-")
    df["raw_ocr_text"] = df["raw_ocr_text"].replace("", "-").fillna("-")
    df["owner_name"] = df["owner_name"].replace("", "Unknown").fillna("Unknown")

    if status and status != "All":
        df = df[df["status"] == status]

    if search:
        q = clean_text(search)
        q_raw = search.strip().lower()
        mask = (
            df["registration_number"].str.contains(q, na=False)
            | df["owner_name"].str.lower().str.contains(q_raw, na=False)
        )
        df = df[mask]

    out_df = df.rename(
        columns={
            "registration_number": "Registration Number",
            "owner_name": "Owner",
            "vehicle_type": "Vehicle Type",
            "in_time": "IN Time",
            "out_time": "OUT Time",
            "duration": "Duration",
            "status": "Status",
            "match_score": "Match Score",
            "raw_ocr_text": "Raw OCR",
        }
    )
    return out_df[
        [
            "movement_id", "vehicle_id", "Registration Number", "Owner",
            "Vehicle Type", "IN Time", "OUT Time", "Duration", "Status",
            "Match Score", "Raw OCR",
        ]
    ].reset_index(drop=True)


def verified_dashboard_metrics():
    """Return KPI counts for the verified GateGuard AI dashboard."""
    with closing(_con()) as c:
        total_registered = c.execute("SELECT COUNT(*) FROM registered_vehicles").fetchone()[0]
        currently_inside = c.execute(
            "SELECT COUNT(*) FROM vehicle_movement_history WHERE status='INSIDE'"
        ).fetchone()[0]
        total_entries = c.execute("SELECT COUNT(*) FROM vehicle_movement_history").fetchone()[0]
        total_exits = c.execute(
            "SELECT COUNT(*) FROM vehicle_movement_history WHERE status='OUTSIDE'"
        ).fetchone()[0]
    return {
        "total_registered": int(total_registered),
        "currently_inside": int(currently_inside),
        "total_entries": int(total_entries),
        "total_exits": int(total_exits),
    }


def clear_verified_data():
    """Clear registered vehicles, reference images, and movement history."""
    with closing(_con()) as c, c:
        imgs = c.execute("SELECT image_path, plate_crop_path FROM vehicle_reference_images").fetchall()
        c.execute("DELETE FROM vehicle_movement_history")
        c.execute("DELETE FROM vehicle_reference_images")
        c.execute("DELETE FROM registered_vehicles")
    for row in imgs:
        for p_str in (row["image_path"], row["plate_crop_path"]):
            if not p_str:
                continue
            p = resolve_project_path(p_str)
            if p.exists() and p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass


