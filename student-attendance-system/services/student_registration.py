import os
import cv2
import json
import time
import sys
from pathlib import Path

# Ensure relative imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from services.face_detector import FaceDetector
    from services.student_deleter import delete_student_biometrics
except ImportError:
    from face_detector import FaceDetector
    from student_deleter import delete_student_biometrics

from database.db_manager import DatabaseManager

class StudentRegistration:
    """
    Reusable service for registering students and capturing their face dataset.
    Performs database-first validation and automatic orphan biometric cleanup.
    """
    def __init__(self, data_dir=None, db_manager=None):
        if data_dir is None:
            base_dir = Path(__file__).resolve().parent.parent
            self.data_dir = str((base_dir / 'data' / 'students').resolve())
        else:
            self.data_dir = str(Path(data_dir).resolve())

        self.db = db_manager if db_manager else DatabaseManager()
        os.makedirs(self.data_dir, exist_ok=True)
        self.detector = FaceDetector(scale_factor=1.1, min_neighbors=5, min_size=(30, 30))

    def validate_student(self, student_id, student_name):
        """
        Validates student credentials before starting capture.
        Database-First Logic:
        1. Check if Student ID exists in SQLite database -> Reject if registered.
        2. If NOT in database, check for orphan biometric folders -> Clean up safely to allow re-registration.
        Returns: (is_valid: bool, error_message: str)
        """
        student_id = str(student_id).strip() if student_id else ""
        student_name = str(student_name).strip() if student_name else ""

        if not student_id:
            return False, "Student ID cannot be empty."
        
        if not student_name:
            return False, "Student Name cannot be empty."

        # 1. DATABASE FIRST CHECK
        existing_student = self.db.get_student_by_id(student_id)
        if existing_student:
            return False, f"Student ID '{student_id}' is already registered in the database."

        # 2. ORPHAN BIOMETRIC CLEANUP
        # Student is NOT registered in database, clean up any leftover orphan biometric files from previous deletions
        try:
            delete_student_biometrics(student_id)
        except Exception as e:
            print(f"[ORPHAN CLEANUP WARNING] {e}")

        return True, ""

    def register_student(self, student_id, student_name, target_count=15, camera_index=0):
        """
        Opens webcam, detects face, and captures target_count face images into data/students/<student_id>/
        """
        is_valid, error_msg = self.validate_student(student_id, student_name)
        if not is_valid:
            print(f"[ERROR] Registration Failed: {error_msg}")
            return False

        student_id = student_id.strip()
        student_name = student_name.strip()
        student_folder = os.path.join(self.data_dir, student_id)
        os.makedirs(student_folder, exist_ok=True)

        info_path = os.path.join(student_folder, "student_info.json")
        student_metadata = {
            "student_id": student_id,
            "student_name": student_name,
            "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_images": target_count
        }
        with open(info_path, "w") as f:
            json.dump(student_metadata, f, indent=4)

        print(f"\n[INFO] Initializing webcam for {student_name} (ID: {student_id})...")
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)

        if not cap.isOpened():
            print(f"[ERROR] Could not access webcam at index {camera_index}.")
            return False

        captured_count = 0
        last_capture_time = 0
        capture_delay = 0.35

        try:
            while captured_count < target_count:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                faces = self.detector.detect_faces(frame)
                annotated_frame = frame.copy()

                cv2.rectangle(annotated_frame, (0, 0), (640, 50), (128, 0, 0), -1)
                cv2.putText(annotated_frame, f"Registering: {student_name} ({student_id})", (15, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(annotated_frame, f"Captured: {captured_count}/{target_count} images", (15, 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if len(faces) == 1:
                    x, y, w, h = faces[0]
                    cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    current_time = time.time()
                    if current_time - last_capture_time >= capture_delay:
                        captured_count += 1
                        padding = 15
                        h_img, w_img, _ = frame.shape
                        x1, y1 = max(0, x - padding), max(0, y - padding)
                        x2, y2 = min(w_img, x + w + padding), min(h_img, y + h + padding)
                        
                        face_crop = frame[y1:y2, x1:x2]
                        if face_crop.size > 0:
                            image_filename = f"image_{captured_count:02d}.jpg"
                            image_path = os.path.join(student_folder, image_filename)
                            cv2.imwrite(image_path, face_crop)
                            last_capture_time = current_time

                cv2.imshow("Student Registration - AI Attendance System", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q')):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

        if captured_count >= target_count:
            self.db.add_student(student_id, student_name, student_folder)
            return True
        else:
            return False

