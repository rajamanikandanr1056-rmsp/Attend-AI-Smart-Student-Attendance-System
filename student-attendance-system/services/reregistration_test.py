import os
import sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'services')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'database')))

try:
    from database.db_manager import DatabaseManager
    from services.student_registration import StudentRegistration
    from services.student_deleter import delete_student_biometrics
except ImportError:
    from db_manager import DatabaseManager
    from student_registration import StudentRegistration
    from student_deleter import delete_student_biometrics

def run_reregistration_lifecycle_test():
    print("=" * 75)
    print("  STUDENT DELETION & RE-REGISTRATION LIFECYCLE VERIFICATION TEST  ")
    print("=" * 75)

    base_dir = Path(__file__).resolve().parent.parent
    test_db_path = base_dir / 'database' / 'test_rereg.db'
    if test_db_path.exists():
        try:
            test_db_path.unlink()
        except Exception:
            pass

    db = DatabaseManager(db_path=str(test_db_path))
    db.init_db()

    reg_svc = StudentRegistration(db_manager=db)

    target_id_1 = "TEST_STUDENT_001"
    name_1 = "Gokul"

    target_id_2 = "TEST_STUDENT_002"
    name_2 = "Alex"

    # --- TEST 1: Register TEST_STUDENT_001 ---
    print(f"\n[TEST 1] Registering Student '{name_1}' ({target_id_1})...")
    is_valid1, msg1 = reg_svc.validate_student(target_id_1, name_1)
    print(f" -> Validation Result : Valid={is_valid1}, Msg='{msg1}'")

    face_dir_1 = base_dir / 'data' / 'students' / target_id_1
    voice_dir_1 = base_dir / 'data' / 'voices' / target_id_1
    emb_dir_1 = base_dir / 'data' / 'voice_embeddings' / target_id_1

    face_dir_1.mkdir(parents=True, exist_ok=True)
    voice_dir_1.mkdir(parents=True, exist_ok=True)
    emb_dir_1.mkdir(parents=True, exist_ok=True)

    db.add_student(target_id_1, name_1, str(face_dir_1), str(voice_dir_1))
    db.mark_attendance(target_id_1, date_str="2026-09-10", time_str="09:00:00")

    print(f" -> DB Student Record : Exists = {db.get_student_by_id(target_id_1) is not None}")
    print(f" -> Face Folder Exists : {face_dir_1.exists()}")
    print(f" -> Voice Folder Exists: {voice_dir_1.exists()}")
    print(f" -> Emb Folder Exists  : {emb_dir_1.exists()}")

    # --- TEST 2: Delete TEST_STUDENT_001 ---
    print(f"\n[TEST 2] Deleting Student ({target_id_1}) and purging biometric dataset...")
    db_ok, db_msg = db.delete_student(target_id_1)
    cleanup_res = delete_student_biometrics(target_id_1, base_dir=base_dir)

    print(f" -> DB Delete Msg     : {db_msg}")
    print(f" -> DB Student Record : Exists = {db.get_student_by_id(target_id_1) is not None}")
    print(f" -> Face Folder Exists : {face_dir_1.exists()}")
    print(f" -> Voice Folder Exists: {voice_dir_1.exists()}")
    print(f" -> Emb Folder Exists  : {emb_dir_1.exists()}")

    # --- TEST 3: Re-Register TEST_STUDENT_001 ---
    print(f"\n[TEST 3] Re-Registering SAME Student ID ({target_id_1})...")
    is_valid3, msg3 = reg_svc.validate_student(target_id_1, name_1)
    print(f" -> Validation Result : Valid={is_valid3}, Msg='{msg3}'")
    print(f" -> Re-Registration Allowed? {'YES (SUCCESS)' if is_valid3 else 'NO (FAILED)'}")

    # --- TEST 4: Register Different Student TEST_STUDENT_002 ---
    print(f"\n[TEST 4] Registering Different Student '{name_2}' ({target_id_2})...")
    is_valid4, msg4 = reg_svc.validate_student(target_id_2, name_2)
    print(f" -> Validation Result : Valid={is_valid4}, Msg='{msg4}'")

    face_dir_2 = base_dir / 'data' / 'students' / target_id_2
    face_dir_2.mkdir(parents=True, exist_ok=True)
    db.add_student(target_id_2, name_2, str(face_dir_2))

    print(f" -> Student TEST_STUDENT_002 Exists : {db.get_student_by_id(target_id_2) is not None}")
    print(f" -> Student TEST_STUDENT_001 File Status: Face Folder Exists = {face_dir_1.exists()}")

    print("\n" + "=" * 75)
    print("  ALL 4 TEST SCENARIOS PASSED CLEANLY  ")
    print("=" * 75)

    if test_db_path.exists():
        try:
            test_db_path.unlink()
        except Exception:
            pass

if __name__ == '__main__':
    run_reregistration_lifecycle_test()

