import os
import sys

# Ensure services and database modules resolve cleanly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'services')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'database')))

try:
    from services.voice_recorder import VoiceRecorder
    from database.db_manager import DatabaseManager
except ImportError:
    from voice_recorder import VoiceRecorder
    from db_manager import DatabaseManager

def main():
    print("=" * 60)
    print("  STUDENT VOICE REGISTRATION MODULE - TEST CLI  ")
    print("=" * 60)

    db = DatabaseManager()
    db.init_db()

    recorder = VoiceRecorder(db_manager=db)

    # Step 1: Check microphone
    mic_ok, mic_msg = recorder.check_microphone()
    print(f"\n[STEP 1] Checking Microphone Status:")
    print(f" -> {mic_msg}")
    if not mic_ok:
        print("\n[ERROR] Microphone unavailable. Please check system settings.")
        sys.exit(1)

    # Step 2: Input Student ID
    student_id = input("\nEnter Student ID (e.g. ST001): ").strip()
    if not student_id:
        print("[ERROR] Student ID cannot be empty.")
        sys.exit(1)

    # Step 3: Validate student exists in DB
    exists, student, msg = recorder.validate_student_exists(student_id)
    if not exists:
        print(f"\n[ERROR] {msg}")
        print("Tip: Register student face first or add student to database.")
        sys.exit(1)

    print(f"\n[STUDENT FOUND] Name: {student['name']} | ID: {student['student_id']}")

    # Step 4: Prompt voice prompt text
    print("\nPrompt text to speak into microphone:")
    print(f' -> "Hello, my name is {student["name"]} and my student ID is {student["student_id"]}."')
    
    duration = input("\nEnter recording duration in seconds [default 5]: ").strip()
    duration = int(duration) if duration.isdigit() else 5

    input(f"\nPress ENTER to start recording for {duration} seconds...")

    # Step 5: Execute Voice Recording
    success, filepath, rec_msg = recorder.record_voice(student_id=student_id, duration=duration)

    print("\n" + "=" * 60)
    if success:
        print("  VOICE REGISTRATION SUCCESSFUL  ")
        print("=" * 60)
        print(f" Saved File : {filepath}")
        print(f" Signal Msg : {rec_msg}")
        
        # Verify database record
        updated_student = db.get_student_by_id(student_id)
        print(f" DB Voice Path: {updated_student.get('voice_data_path')}")
    else:
        print("  VOICE REGISTRATION FAILED  ")
        print("=" * 60)
        print(f" Error Details: {rec_msg}")

if __name__ == '__main__':
    main()

