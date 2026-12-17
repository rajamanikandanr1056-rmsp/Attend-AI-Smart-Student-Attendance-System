import cv2
import sys
import os

# Ensure local services imports work seamlessly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.face_detector import FaceDetector
except ImportError:
    from face_detector import FaceDetector

def run_face_detection_demo(camera_index=0):
    """
    Real-time face detection module consuming the FaceDetector service.
    """
    print("[INFO] Initializing Face Detector Service...")
    try:
        detector = FaceDetector(scale_factor=1.1, min_neighbors=5, min_size=(30, 30))
    except Exception as e:
        print(f"[ERROR] Could not initialize FaceDetector: {e}")
        return

    print("[INFO] Accessing webcam for real-time face detection...")
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not open camera at index {camera_index}.")
        return

    print("[SUCCESS] Face Detection system running!")
    print("Press 'Q' or 'q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to grab frame from camera. Exiting...")
                break

            # Detect faces using service
            faces = detector.detect_faces(frame)

            # Draw bounding boxes and overlay text
            output_frame = detector.draw_faces(frame, faces)

            # Display real-time output stream
            cv2.imshow("Real-Time Face Detection - AI Attendance System", output_frame)

            # Exit cleanly when 'q' or 'Q' is pressed
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("[INFO] 'Q' pressed. Stopping face detection...")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Webcam released and windows destroyed.")

if __name__ == "__main__":
    run_face_detection_demo()

