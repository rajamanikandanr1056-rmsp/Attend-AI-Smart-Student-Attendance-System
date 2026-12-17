import sqlite3
import os
import datetime

class DatabaseManager:
    """
    SQLite Database Manager for AI Student Attendance System.
    Handles schema initialization, student registration persistence,
    duplicate-safe attendance logging, and query retrieval using parameterized SQL.
    Includes WAL mode and 20s lock timeout for thread safety.
    """
    def __init__(self, db_path=None):
        if db_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.db_path = os.path.join(base_dir, 'database', 'attendance.db')
        else:
            self.db_path = db_path

    def get_connection(self):
        """Creates and returns a SQLite database connection with row factory and WAL journal mode."""
        conn = sqlite3.connect(self.db_path, timeout=20.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @staticmethod
    def get_current_4hour_session(dt=None):
        """
        Calculates deterministic 4-hour session ID based on datetime.
        Format: YYYY-MM-DD-HH where HH is 00, 04, 08, 12, 16, 20.
        00:00-03:59 -> 00
        04:00-07:59 -> 04
        08:00-11:59 -> 08
        12:00-15:59 -> 12
        16:00-19:59 -> 16
        20:00-23:59 -> 20
        """
        if dt is None:
            dt = datetime.datetime.now()
        session_start_hour = (dt.hour // 4) * 4
        return f"{dt.strftime('%Y-%m-%d')}-{session_start_hour:02d}"

    def init_db(self, schema_file=None):
        """Initializes database tables and indexes from schema.sql."""
        if schema_file is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            schema_file = os.path.join(base_dir, 'database', 'schema.sql')

        if not os.path.exists(schema_file):
            raise FileNotFoundError(f"Schema SQL file not found at: {schema_file}")

        with open(schema_file, 'r') as f:
            schema_script = f.read()

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                
                # Ensure attendance_session column exists on existing attendance table before script execution
                cursor.execute("PRAGMA table_info(attendance)")
                att_columns = [col['name'] for col in cursor.fetchall()]
                if att_columns and 'attendance_session' not in att_columns:
                    cursor.execute("ALTER TABLE attendance ADD COLUMN attendance_session TEXT DEFAULT '';")

                conn.executescript(schema_script)
                
                cursor.execute("PRAGMA table_info(students)")
                columns = [col['name'] for col in cursor.fetchall()]
                if 'voice_data_path' not in columns:
                    cursor.execute("ALTER TABLE students ADD COLUMN voice_data_path TEXT DEFAULT '';")
                if 'voice_registered' not in columns:
                    cursor.execute("ALTER TABLE students ADD COLUMN voice_registered INTEGER DEFAULT 0;")
                if 'department_id' not in columns:
                    cursor.execute("ALTER TABLE students ADD COLUMN department_id INTEGER REFERENCES departments(id) ON DELETE SET NULL;")
                
                # Check attendance table schema for attendance_session column
                cursor.execute("PRAGMA table_info(attendance)")
                att_columns = [col['name'] for col in cursor.fetchall()]
                if 'attendance_session' not in att_columns:
                    cursor.execute("ALTER TABLE attendance ADD COLUMN attendance_session TEXT DEFAULT '';")

                # Backfill missing attendance_session records based on date and time
                cursor.execute("SELECT id, date, time FROM attendance WHERE attendance_session = '' OR attendance_session IS NULL")
                rows_to_update = cursor.fetchall()
                for row in rows_to_update:
                    row_id, r_date, r_time = row['id'], row['date'], row['time']
                    try:
                        dt_obj = datetime.datetime.strptime(f"{r_date} {r_time}", "%Y-%m-%d %H:%M:%S")
                    except Exception:
                        dt_obj = datetime.datetime.now()
                    sess_id = self.get_current_4hour_session(dt_obj)
                    cursor.execute("UPDATE attendance SET attendance_session = ? WHERE id = ?", (sess_id, row_id))

                # Recreate unique index on (student_id, attendance_session) safely
                cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_student_session ON attendance(student_id, attendance_session);")

                # Seed default departments if table empty
                cursor.execute("SELECT COUNT(*) as count FROM departments")
                if cursor.fetchone()['count'] == 0:
                    depts = [
                        ('AIDS', 'Artificial Intelligence & Data Science'),
                        ('CSE', 'Computer Science & Engineering'),
                        ('ECE', 'Electronics & Communication Engineering'),
                        ('EEE', 'Electrical & Electronics Engineering'),
                        ('MECH', 'Mechanical Engineering'),
                        ('CIVIL', 'Civil Engineering')
                    ]
                    cursor.executemany("INSERT INTO departments (code, name) VALUES (?, ?)", depts)

                conn.commit()
            print(f"[SUCCESS] SQLite Database initialized at: {self.db_path}")
            return True
        except sqlite3.Error as e:
            print(f"[DATABASE ERROR] Failed to initialize schema: {e}")
            return False

    def add_student(self, student_id, name, face_data_path, voice_data_path="", department_id=None):
        """
        Inserts a new student into the students table using parameterized query.
        Returns: (success: bool, message: str)
        """
        student_id = str(student_id).strip() if student_id else ""
        name = str(name).strip() if name else ""
        face_data_path = str(face_data_path).strip() if face_data_path else ""
        voice_data_path = str(voice_data_path).strip() if voice_data_path else ""
        dept_id = int(department_id) if department_id and str(department_id).isdigit() else None

        if not student_id or not name:
            return False, "Student ID and Name cannot be empty."

        sql = "INSERT INTO students (student_id, name, face_data_path, voice_data_path, department_id) VALUES (?, ?, ?, ?, ?)"
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (student_id, name, face_data_path, voice_data_path, dept_id))
                conn.commit()
                msg = f"Student '{name}' ({student_id}) registered in database."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.IntegrityError:
            msg = f"Student ID '{student_id}' already exists in database."
            print(f"[DB INTEGRITY ERROR] {msg}")
            return False, msg
        except sqlite3.Error as e:
            msg = f"Database error: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def update_voice_path(self, student_id, voice_data_path, voice_registered=1):
        """
        Updates the voice_data_path and voice_registered status for an existing student record.
        Returns: (success: bool, message: str)
        """
        student_id = str(student_id).strip()
        voice_data_path = str(voice_data_path).strip()
        voice_registered_int = 1 if voice_registered else 0

        sql = "UPDATE students SET voice_data_path = ?, voice_registered = ? WHERE student_id = ?"
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (voice_data_path, voice_registered_int, student_id))
                conn.commit()
                msg = f"Voice path & registration status (registered={voice_registered_int}) updated for Student ID '{student_id}'."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.Error as e:
            msg = f"Database error updating voice path: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def get_student_by_id(self, student_id):
        """Retrieves student record by student_id using parameterized query."""
        sql = "SELECT * FROM students WHERE student_id = ?"
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (student_id,))
                row = cursor.fetchone()
                return dict(row) if row else None
        except sqlite3.Error as e:
            print(f"[DATABASE ERROR] {e}")

    def is_attendance_marked_for_session(self, student_id, session_str=None):
        """Checks if attendance is already marked for student_id in the given 4-hour session."""
        student_id = str(student_id).strip()
        if session_str is None:
            session_str = self.get_current_4hour_session()
        sql = "SELECT 1 FROM attendance WHERE student_id = ? AND attendance_session = ?"
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (student_id, session_str))
                return cursor.fetchone() is not None
        except sqlite3.Error as e:
            print(f"[DATABASE ERROR] {e}")
            return False

    def mark_attendance(self, student_id, date_str=None, time_str=None, status="Present", session_str=None):
        """
        Inserts an attendance record for a student using parameterized query.
        Enforces 4-hour session duplicate checks (student_id + attendance_session).
        Returns: (success: bool, message: str)
        """
        student_id = str(student_id).strip() if student_id else ""
        if not student_id:
            return False, "Student ID cannot be empty."

        now = datetime.datetime.now()
        if date_str is None:
            date_str = now.strftime("%Y-%m-%d")
        if time_str is None:
            time_str = now.strftime("%H:%M:%S")

        if session_str is None:
            # If date_str and time_str were explicitly passed, attempt parsing for accurate session calculation
            try:
                dt_obj = datetime.datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M:%S")
            except Exception:
                dt_obj = now
            session_str = self.get_current_4hour_session(dt_obj)

        # Check duplicate for student_id + session_str
        if self.is_attendance_marked_for_session(student_id, session_str):
            msg = "Attendance already marked for this 4-hour session."
            print(f"[DB SESSION DUPLICATE] {msg} (Student: {student_id}, Session: {session_str})")
            return False, msg

        sql = "INSERT INTO attendance (student_id, date, time, status, attendance_session) VALUES (?, ?, ?, ?, ?)"
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (student_id, date_str, time_str, status, session_str))
                conn.commit()
                msg = f"Attendance marked successfully for Student '{student_id}' in session {session_str}."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.IntegrityError:
            msg = "Attendance already marked for this 4-hour session."
            print(f"[DB INTEGRITY ERROR] {msg}")
            return False, msg
        except sqlite3.Error as e:
            msg = f"Database error logging attendance: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def get_all_students(self):
        """Retrieves list of all registered students."""
        return self.get_students_by_department(department_id=None)

    def get_today_attendance(self, date_str=None):
        """Retrieves attendance list for today (or specific date), joined with student info."""
        return self.get_attendance_by_department(department_id=None, date_str=date_str)

    def get_students_by_department(self, department_id=None):
        """Retrieves list of registered students, optionally filtered by department_id."""
        if department_id:
            sql = """
                SELECT s.*, d.name as department_name, d.code as department_code
                FROM students s
                LEFT JOIN departments d ON s.department_id = d.id
                WHERE s.department_id = ?
                ORDER BY s.created_at DESC
            """
            params = (department_id,)
        else:
            sql = """
                SELECT s.*, d.name as department_name, d.code as department_code
                FROM students s
                LEFT JOIN departments d ON s.department_id = d.id
                ORDER BY s.created_at DESC
            """
            params = ()

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"[DATABASE ERROR] {e}")
            return []

    def get_attendance_by_department(self, department_id=None, date_str=None):
        """Retrieves attendance list for date, optionally filtered by staff department_id."""
        if date_str is None:
            date_str = datetime.datetime.now().strftime("%Y-%m-%d")

        if department_id:
            sql = """
                SELECT a.id, a.student_id, s.name, s.department_id, d.code as department_code, a.date, a.time, a.status
                FROM attendance a
                JOIN students s ON a.student_id = s.student_id
                LEFT JOIN departments d ON s.department_id = d.id
                WHERE a.date = ? AND s.department_id = ?
                ORDER BY a.time DESC
            """
            params = (date_str, department_id)
        else:
            sql = """
                SELECT a.id, a.student_id, s.name, s.department_id, d.code as department_code, a.date, a.time, a.status
                FROM attendance a
                JOIN students s ON a.student_id = s.student_id
                LEFT JOIN departments d ON s.department_id = d.id
                WHERE a.date = ?
                ORDER BY a.time DESC
            """
            params = (date_str,)

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"[DATABASE ERROR] {e}")
            return []

    def get_student_attendance_records(self, student_id):
        """Retrieves all historical attendance logs for a specific student_id."""
        student_id = str(student_id).strip()
        sql = """
            SELECT a.id, a.student_id, s.name, a.date, a.time, a.status
            FROM attendance a
            JOIN students s ON a.student_id = s.student_id
            WHERE a.student_id = ?
            ORDER BY a.date DESC, a.time DESC
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (student_id,))
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            print(f"[DATABASE ERROR] {e}")
            return []

    def delete_student(self, student_id):
        """
        Deletes a student record and associated attendance records within a transaction.
        Returns: (success: bool, message: str)
        """
        student_id = str(student_id).strip() if student_id else ""
        if not student_id:
            return False, "Invalid or empty Student ID."

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                # Foreign key cascade enabled, but explicitly delete attendance first for safety
                cursor.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
                cursor.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
                deleted_rows = cursor.rowcount
                conn.commit()

            if deleted_rows > 0:
                msg = f"Student '{student_id}' and attendance records deleted from database."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
            else:
                msg = f"Student ID '{student_id}' not found in database."
                print(f"[DB WARNING] {msg}")
                return False, msg

        except sqlite3.Error as e:
            msg = f"Database deletion error: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def delete_attendance_by_id(self, attendance_id):
        """
        Deletes a specific attendance record by ID.
        Returns: (success: bool, message: str)
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM attendance WHERE id = ?", (attendance_id,))
                conn.commit()
                msg = f"Attendance record #{attendance_id} deleted."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.Error as e:
            msg = f"Database error deleting attendance: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def delete_attendance_by_date(self, date_str):
        """
        Deletes all attendance records for a specific date.
        Returns: (success: bool, message: str)
        """
        date_str = str(date_str).strip() if date_str else ""
        if not date_str:
            return False, "Invalid or empty date."

        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM attendance WHERE date = ?", (date_str,))
                deleted_count = cursor.rowcount
                conn.commit()
                msg = f"Deleted {deleted_count} attendance record(s) for date {date_str}."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.Error as e:
            msg = f"Database error deleting attendance by date: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def delete_all_attendance(self):
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM attendance")
                deleted_count = cursor.rowcount
                conn.commit()
                msg = f"All attendance records ({deleted_count} total) deleted successfully."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.Error as e:
            msg = f"Database error deleting all attendance: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    # --- User Authentication & RBAC Database Methods ---

    def create_user(self, username, password_hash, role, student_id=None, department_id=None, is_active=1):
        """Creates a new user record in the users table."""
        username = str(username).strip()
        role = str(role).strip().upper()
        if role not in ('ADMIN', 'STAFF', 'STUDENT'):
            return False, "Invalid role specified."

        sql = """
            INSERT INTO users (username, password_hash, role, student_id, department_id, is_active)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (username, password_hash, role, student_id, department_id, is_active))
                conn.commit()
                msg = f"User '{username}' ({role}) created successfully."
                print(f"[DB SUCCESS] {msg}")
                return True, msg
        except sqlite3.IntegrityError as ie:
            msg = f"Username or Student ID already has an account."
            print(f"[DB INTEGRITY ERROR] {ie}")
            return False, msg
        except sqlite3.Error as e:
            msg = f"Database error creating user: {e}"
            print(f"[DATABASE ERROR] {msg}")
            return False, msg

    def get_user_by_username(self, username):
        """Retrieves a user by username."""
        username = str(username).strip()
        sql = "SELECT * FROM users WHERE username = ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (username,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id):
        """Retrieves a user by ID."""
        sql = "SELECT * FROM users WHERE id = ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (user_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_users(self):
        """Lists all user accounts with optional department information."""
        sql = """
            SELECT u.*, d.name as department_name, d.code as department_code, s.name as student_name
            FROM users u
            LEFT JOIN departments d ON u.department_id = d.id
            LEFT JOIN students s ON u.student_id = s.student_id
            ORDER BY u.id DESC
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql)
            return [dict(row) for row in cursor.fetchall()]

    def toggle_user_active(self, user_id, is_active):
        """Enables or disables a user account."""
        sql = "UPDATE users SET is_active = ? WHERE id = ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (1 if is_active else 0, user_id))
            conn.commit()
            return True, f"User active status updated to {is_active}."

    def update_user_password(self, user_id, new_password_hash):
        """Updates password hash for a user."""
        sql = "UPDATE users SET password_hash = ? WHERE id = ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (new_password_hash, user_id))
            conn.commit()
            return True, "Password updated successfully."

    # --- Department Helper Methods ---

    def get_all_departments(self):
        """Lists all departments."""
        sql = "SELECT * FROM departments ORDER BY code ASC"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql)
            return [dict(row) for row in cursor.fetchall()]

    def get_department_by_id(self, dept_id):
        """Retrieves department by ID."""
        sql = "SELECT * FROM departments WHERE id = ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (dept_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    # --- Audit Log Helper Methods ---

    def log_audit_action(self, user_id, username, action, target):
        """Logs administrative/security action in audit_logs table."""
        sql = "INSERT INTO audit_logs (user_id, username, action, target) VALUES (?, ?, ?, ?)"
        try:
            with self.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, (user_id, username, action, target))
                conn.commit()
        except Exception as e:
            print(f"[AUDIT LOG ERROR] {e}")

    def list_audit_logs(self, limit=50):
        """Retrieves recent audit log entries."""
        sql = "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?"
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (limit,))
            return [dict(row) for row in cursor.fetchall()]

if __name__ == "__main__":
    db = DatabaseManager()
    db.init_db()

