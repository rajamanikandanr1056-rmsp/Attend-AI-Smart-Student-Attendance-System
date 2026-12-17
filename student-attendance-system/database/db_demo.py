import os
import sys

try:
    from database.db_manager import DatabaseManager
except ImportError:
    from db_manager import DatabaseManager

def run_database_demo():
    print("=" * 65)
    print("        SQLITE DATABASE LAYER DEMONSTRATION & TEST        ")
    print("=" * 65)

    db = DatabaseManager()

    # Step 1: Initialize Database Tables
    print("\n--- 1. INITIALIZING DATABASE SCHEMA ---")
    db.init_db()

    # Step 2: Register/Insert real registered student records
    print("\n--- 2. INSERTING REGISTERED STUDENTS ---")
    
    # Check data/students/ folder for existing registered students
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'students')
    if os.path.exists(data_dir):
        student_folders = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        if student_folders:
            for s_id in student_folders:
                folder_path = os.path.join(data_dir, s_id)
                db.add_student(
                    student_id=s_id,
                    name=f"Student {s_id}",
                    face_data_path=folder_path
                )
        else:
            # Example real student insertion
            db.add_student(
                student_id="ST001",
                name="John Doe",
                face_data_path=os.path.join(data_dir, "ST001")
            )
    else:
        db.add_student(
            student_id="ST001",
            name="John Doe",
            face_data_path="data/students/ST001"
        )

    # Step 3: Record Attendance
    print("\n--- 3. RECORDING ATTENDANCE ---")
    db.mark_attendance(student_id="ST001", status="Present")

    # Step 4: Test Duplicate Attendance Prevention
    print("\n--- 4. TESTING ACCIDENTAL DUPLICATE ATTENDANCE PREVENTION ---")
    print("[TEST] Attempting to mark attendance for ST001 again on the same date...")
    success, msg = db.mark_attendance(student_id="ST001", status="Present")
    print(f"Result: {msg}")

    # Step 5: Retrieve Today's Attendance
    print("\n--- 5. RETRIEVING TODAY'S ATTENDANCE RECORDS ---")
    today_records = db.get_today_attendance()
    print(f"Total Attendance Records Found Today: {len(today_records)}")
    for record in today_records:
        print(f" -> Record ID: {record['id']} | Student ID: {record['student_id']} | Name: {record['name']} | Date: {record['date']} | Time: {record['time']} | Status: {record['status']}")

    print("\n" + "=" * 65)

if __name__ == "__main__":
    run_database_demo()

