import cv2
import sys
import os

# Ensure local services imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.eye_detector import EyeDetectorService
except ImportError:
    from eye_detector import EyeDetectorService

def run_eye_detection_demo(camera_index=0):
    """
    Real-time eye landmark detection and EAR measurement camera demonstration.
    """
    print("[INFO] Initializing MediaPipe Eye Detector Service...")
    try:
        eye_detector = EyeDetectorService(max_num_faces=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    except Exception as e:
        print(f"[ERROR] Failed to initialize EyeDetectorService: {e}")
        return

    print("[INFO] Opening webcam for eye landmark tracking...")
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not access webcam at index {camera_index}.")
        return

    print("[SUCCESS] Eye Landmark Detection System active!")
    print("Press 'Q' or 'q' in the window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to grab frame from webcam. Exiting...")
                break

            # 1. Process frame to extract eye landmarks & calculate EAR
            processed_faces = eye_detector.process_frame(frame)

            # 2. Draw eye landmarks & EAR overlay metrics
            output_frame = eye_detector.draw_eye_landmarks(frame, processed_faces)

            # 3. Display live camera stream
            cv2.imshow("Real-Time Eye Landmark Detection - MediaPipe", output_frame)

            # Exit cleanly on 'q' or 'Q' key press
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("[INFO] 'Q' pressed. Stopping eye landmark detection...")
                break

    finally:
        cap.release()
        eye_detector.close()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and resources freed cleanly.")

if __name__ == "__main__":
    run_eye_detection_demo()

