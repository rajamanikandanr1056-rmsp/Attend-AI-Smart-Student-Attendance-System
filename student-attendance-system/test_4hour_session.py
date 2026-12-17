import datetime
import os
import sys
import tempfile
import unittest

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.db_manager import DatabaseManager

class TestFourHourAttendanceSession(unittest.TestCase):
    def setUp(self):
        self.tmp_db_fd, self.tmp_db_path = tempfile.mkstemp(suffix=".db")
        os.close(self.tmp_db_fd)
        self.db = DatabaseManager(db_path=self.tmp_db_path)
        self.db.init_db()
        # Insert a dummy student
        self.db.add_student("TEST_STUDENT_001", "Test Student", "dummy/path")

    def tearDown(self):
        if os.path.exists(self.tmp_db_path):
            try:
                os.remove(self.tmp_db_path)
            except Exception:
                pass

    def test_session_calculation(self):
        # 00:00 - 03:59 -> session 00
        dt1 = datetime.datetime(2026, 9, 10, 1, 30, 0)
        self.assertEqual(DatabaseManager.get_current_4hour_session(dt1), "2026-09-10-00")

        # 04:00 - 07:59 -> session 04
        dt2 = datetime.datetime(2026, 9, 10, 5, 15, 0)
        self.assertEqual(DatabaseManager.get_current_4hour_session(dt2), "2026-09-10-04")

        # 08:00 - 11:59 -> session 08
        dt3 = datetime.datetime(2026, 9, 10, 9, 30, 0)
        self.assertEqual(DatabaseManager.get_current_4hour_session(dt3), "2026-09-10-08")

        # 12:00 - 15:59 -> session 12
        dt4 = datetime.datetime(2026, 9, 10, 12, 5, 0)
        self.assertEqual(DatabaseManager.get_current_4hour_session(dt4), "2026-09-10-12")

        # 16:00 - 19:59 -> session 16
        dt5 = datetime.datetime(2026, 9, 10, 16, 10, 0)
        self.assertEqual(DatabaseManager.get_current_4hour_session(dt5), "2026-09-10-16")

        # 20:00 - 23:59 -> session 20
        dt6 = datetime.datetime(2026, 9, 10, 22, 0, 0)
        self.assertEqual(DatabaseManager.get_current_4hour_session(dt6), "2026-09-10-20")

    def test_attendance_same_session_duplicate_rejection(self):
        date_str = "2026-09-10"
        time_1 = "09:30:00" # Session 08
        time_2 = "10:30:00" # Same Session 08

        # First attempt (09:30) -> SUCCESS
        success1, msg1 = self.db.mark_attendance("TEST_STUDENT_001", date_str=date_str, time_str=time_1)
        self.assertTrue(success1)

        # Immediate retry in same session (10:30) -> REJECTED
        success2, msg2 = self.db.mark_attendance("TEST_STUDENT_001", date_str=date_str, time_str=time_2)
        self.assertFalse(success2)
        self.assertEqual(msg2, "Attendance already marked for this 4-hour session.")

    def test_attendance_next_session_allowed(self):
        date_str = "2026-09-10"

        # Session 1: 09:30 (08:00 - 11:59) -> SUCCESS
        ok1, _ = self.db.mark_attendance("TEST_STUDENT_001", date_str=date_str, time_str="09:30:00")
        self.assertTrue(ok1)

        # Session 2: 12:05 (12:00 - 15:59) -> SUCCESS
        ok2, _ = self.db.mark_attendance("TEST_STUDENT_001", date_str=date_str, time_str="12:05:00")
        self.assertTrue(ok2)

        # Session 3: 16:10 (16:00 - 19:59) -> SUCCESS
        ok3, _ = self.db.mark_attendance("TEST_STUDENT_001", date_str=date_str, time_str="16:10:00")
        self.assertTrue(ok3)

        # Verify all 3 records are saved in database
        records = self.db.get_student_attendance_records("TEST_STUDENT_001")
        self.assertEqual(len(records), 3)

if __name__ == "__main__":
    unittest.main()

