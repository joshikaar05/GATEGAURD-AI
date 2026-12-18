import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from src import database
from src.evaluate import ocr_metrics
from src.utils import clean_text, format_duration, match_vehicle
from src.video import merge


class Logic(unittest.TestCase):
    def test_text_and_match(self):
        self.assertEqual(clean_text("tn 33-ab 1234"), "TN33AB1234")
        self.assertEqual(match_vehicle([40, 40, 50, 50], [[0, 0, 200, 200], [30, 30, 80, 80]]), 1)
        self.assertIsNone(match_vehicle([300, 300, 310, 310], [[0, 0, 9, 9]]))
        self.assertEqual(format_duration(3725), "1h 02m 05s")
        self.assertEqual(format_duration(95), "1m 35s")
        self.assertEqual(format_duration(None), "-")

    def test_metrics(self):
        m = ocr_metrics([("ABCD", "ABCD"), ("ABCD", "ABCE")])
        self.assertEqual((m["cer"], m["exact_accuracy"]), (0.125, 0.5))

    def test_db(self):
        with tempfile.TemporaryDirectory() as d:
            database.DB = Path(d) / "t.db"
            database.save(
                [dict(vehicle="Car", plate="X1234", vehicle_conf=0.9, plate_conf=0.8, ocr_conf=0.7)],
                "test",
            )
            self.assertEqual(len(database.load()), 1)

    def test_entry_exit_matching_and_deduplication(self):
        with tempfile.TemporaryDirectory() as d:
            database.DB = Path(d) / "gate.db"
            database.upsert_vehicle("MH14EH7958", vehicle_type="Car", category="Registered", owner_name="Alice")

            rec = [
                {
                    "vehicle": "Car",
                    "vehicle_conf": 0.92,
                    "plate": "MH14EH7958",
                    "raw_plate": "MH 14 EH 7958",
                    "plate_conf": 0.85,
                    "ocr_conf": 0.90,
                    "frame_offset_sec": 0.0,
                }
            ]

            t_in = datetime(2026, 12, 18, 9, 0, 0)
            out1 = database.record_gate_events(rec, "IN", "Entry Video", "prerecorded_video", base_time=t_in)
            self.assertEqual(out1[0]["action"], "CHECKED_IN")
            self.assertEqual(out1[0]["vehicle_category"], "Registered")

            # Duplicate IN while vehicle is already INSIDE should be skipped
            out_dup = database.record_gate_events(
                rec, "IN", "Entry Video", "prerecorded_video", base_time=datetime(2026, 12, 18, 9, 0, 10)
            )
            self.assertEqual(out_dup[0]["action"], "DUPLICATE_INSIDE_SKIPPED")

            m_inside = database.dashboard_metrics()
            self.assertEqual(m_inside["currently_inside"], 1)
            self.assertEqual(m_inside["entry_count"], 1)

            # Matching OUT 1h 15m 30s later
            t_out = datetime(2026, 12, 18, 10, 15, 30)
            out2 = database.record_gate_events(rec, "OUT", "Exit Video", "prerecorded_video", base_time=t_out)
            self.assertEqual(out2[0]["action"], "CHECKED_OUT")
            self.assertEqual(out2[0]["duration"], "1h 15m 30s")

            # Duplicate OUT within cooldown should be skipped
            out2_dup = database.record_gate_events(
                rec, "OUT", "Exit Video", "prerecorded_video", base_time=datetime(2026, 12, 18, 10, 15, 45), cooldown_seconds=60
            )
            self.assertEqual(out2_dup[0]["action"], "DUPLICATE_EXIT_SKIPPED")

            # Unmatched OUT for unknown visitor vehicle
            unmatched_rec = [
                {
                    "vehicle": "Unknown",
                    "vehicle_conf": None,
                    "plate": "TN19Q0835",
                    "raw_plate": "TN19Q0835",
                    "plate_conf": 0.78,
                    "ocr_conf": 0.88,
                    "frame_offset_sec": 0.0,
                }
            ]
            out3 = database.record_gate_events(unmatched_rec, "OUT", "Exit Video", "prerecorded_video", base_time=t_out)
            self.assertEqual(out3[0]["action"], "UNMATCHED_EXIT")

            # Unreadable plate event
            unreadable_rec = [
                {
                    "vehicle": "Car",
                    "vehicle_conf": 0.80,
                    "plate": "",
                    "raw_plate": "",
                    "plate_conf": 0.60,
                    "ocr_conf": 0.0,
                }
            ]
            out4 = database.record_gate_events(unreadable_rec, "IN", "Entry Image", "prerecorded_image", base_time=t_in)
            self.assertEqual(out4[0]["action"], "UNREADABLE")

            m_final = database.dashboard_metrics()
            self.assertEqual(m_final["total_vehicles"], 2)
            self.assertEqual(m_final["currently_inside"], 0)
            self.assertEqual(m_final["entry_count"], 1)
            self.assertEqual(m_final["exit_count"], 2)
            self.assertEqual(m_final["exited_matched"], 1)
            self.assertEqual(m_final["unmatched_exits"], 1)
            self.assertEqual(m_final["unreadable_detections"], 1)

            sess = database.load_sessions(status="EXITED")
            self.assertEqual(len(sess), 1)
            self.assertEqual(sess.iloc[0]["duration_formatted"], "1h 15m 30s")

            vehs = database.load_vehicles(category="Visitor")
            self.assertEqual(len(vehs), 1)
            self.assertEqual(vehs.iloc[0]["plate"], "TN19Q0835")

    def test_video_merge_deduplication(self):
        best = {}
        merge(best, [{"track": 1, "plate": "", "plate_conf": 0.5, "ocr_conf": 0.0}], frame_no=0, fps=25)
        merge(best, [{"track": 1, "plate": "KA01AB1234", "plate_conf": 0.8, "ocr_conf": 0.7}], frame_no=25, fps=25)
        # Noisy lower-confidence read on same track should not create a duplicate
        merge(best, [{"track": 1, "plate": "KA01AB123L", "plate_conf": 0.75, "ocr_conf": 0.4}], frame_no=35, fps=25)
        # Higher-confidence read on new track ID with same plate merges cleanly
        merge(best, [{"track": 4, "plate": "KA01AB1234", "plate_conf": 0.9, "ocr_conf": 0.95}], frame_no=50, fps=25)
        self.assertEqual(len(best), 1)
        rec = list(best.values())[0]
        self.assertEqual(rec["plate"], "KA01AB1234")
        self.assertEqual(rec["ocr_conf"], 0.95)
        self.assertEqual(rec["frame_offset_sec"], 0.0)


if __name__ == "__main__":
    unittest.main()

