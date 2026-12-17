import sys
import os

# Ensure local services imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.student_registration import StudentRegistration
except ImportError:
    from student_registration import StudentRegistration

def main():
    print("=" * 60)
    print("      STUDENT REGISTRATION MODULE - AI ATTENDANCE      ")
    print("=" * 60)

    registration_service = StudentRegistration()

    # Input student details
    student_id = input("Enter Student ID (e.g., ST001): ").strip()
    student_name = input("Enter Student Name (e.g., John Doe): ").strip()

    # Pre-validate before opening camera
    is_valid, error_msg = registration_service.validate_student(student_id, student_name)
    if not is_valid:
        print(f"\n[VALIDATION ERROR] {error_msg}")
        return

    # Ask for target sample count (default 15)
    target_input = input("Enter number of face images to capture [default: 15]: ").strip()
    target_count = int(target_input) if target_input.isdigit() and int(target_input) > 0 else 15

    # Run registration process
    registration_service.register_student(
        student_id=student_id,
        student_name=student_name,
        target_count=target_count
    )

if __name__ == "__main__":
    main()

