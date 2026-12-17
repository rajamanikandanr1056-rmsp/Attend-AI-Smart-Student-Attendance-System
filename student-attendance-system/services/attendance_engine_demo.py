import cv2
import sys
import os

# Ensure relative imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from services.attendance_service import AttendanceService
except ImportError:
    from attendance_service import AttendanceService

def run_attendance_engine_demo(camera_index=0):
    """
    Real-time AI Attendance Engine execution.
    Face Detection -> Face Recognition -> Blink Liveness Verification -> Database Logging.
    """
    print("=" * 65)
    print("       AI ATTENDANCE SYSTEM - CORE ENGINE DEMONSTRATION       ")
    print("=" * 65)

    print("[INFO] Initializing Attendance Business Logic Service...")
    try:
        attendance_service = AttendanceService(recognition_threshold=65.0, ear_threshold=0.20)
    except Exception as e:
        print(f"[ERROR] Failed to initialize AttendanceService: {e}")
        return

    print("[INFO] Accessing webcam for attendance verification...")
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not access camera at index {camera_index}.")
        return

    print("[SUCCESS] Attendance Engine is LIVE!")
    print("Instructions:")
    print(" 1. Stand in front of camera.")
    print(" 2. Once face is recognized, BLINK to verify liveness and log attendance.")
    print(" 3. Press 'Q' or 'q' in video window to exit.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to grab camera frame. Exiting...")
                break

            # Process frame through Attendance Business Logic Engine
            annotated_frame, status_info = attendance_service.process_frame(frame)

            # Display real-time output stream
            cv2.imshow("AI Student Attendance System - Engine Live", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("[INFO] 'Q' pressed. Stopping attendance engine...")
                break

    finally:
        cap.release()
        attendance_service.close()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and database connections closed cleanly.")

if __name__ == "__main__":
    run_attendance_engine_demo()

