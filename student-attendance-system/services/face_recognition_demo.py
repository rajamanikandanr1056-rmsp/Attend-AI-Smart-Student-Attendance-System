import cv2
import sys
import os

# Ensure local services imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.face_detector import FaceDetector
    from services.face_recognizer import FaceRecognizerService
except ImportError:
    from face_detector import FaceDetector
    from face_recognizer import FaceRecognizerService

def run_face_recognition_demo(camera_index=0):
    """
    Real-time face recognition script combining FaceDetector and FaceRecognizerService.
    """
    print("[INFO] Initializing Face Detection and Recognition Services...")
    detector = FaceDetector(scale_factor=1.1, min_neighbors=5, min_size=(30, 30))
    recognizer = FaceRecognizerService(threshold=65.0)

    if not recognizer.is_trained:
        print("\n[NOTICE] Model is not trained because no registered student datasets were found.")
        print("Please run 'python services/register_student_cli.py' to register students first.")
        print("Starting live video feed with 'Unknown Student' classification...\n")

    print("[INFO] Opening webcam for face recognition...")
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not access webcam at index {camera_index}.")
        return

    print("[SUCCESS] Face Recognition system active!")
    print("Press 'Q' or 'q' in the camera window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to read frame from webcam.")
                break

            # 1. Detect faces in frame
            faces = detector.detect_faces(frame)
            annotated_frame = frame.copy()

            # Top header banner
            cv2.rectangle(annotated_frame, (0, 0), (640, 45), (100, 0, 0), -1)
            cv2.putText(annotated_frame, "Face Recognition Module (No Attendance Recorded)", (15, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            for (x, y, w, h) in faces:
                # Extract face region with padding
                padding = 10
                h_img, w_img, _ = frame.shape
                x1, y1 = max(0, x - padding), max(0, y - padding)
                x2, y2 = min(w_img, x + w + padding), min(h_img, y + h + padding)
                face_roi = frame[y1:y2, x1:x2]

                if face_roi.size > 0:
                    # 2. Predict identity using FaceRecognizerService
                    result = recognizer.recognize_face(face_roi)

                    if result["match"]:
                        # Recognized Student: Green Box
                        box_color = (0, 255, 0)
                        display_name = f"{result['student_name']} ({result['student_id']})"
                        status_sub = f"Match: {result['confidence_score']}% (Dist: {result['distance']})"
                    else:
                        # Unknown Student: Red Box
                        box_color = (0, 0, 255)
                        display_name = "Unknown Student"
                        status_sub = f"No Match (Dist: {result['distance']})"

                    # Draw bounding box
                    cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), box_color, 2)
                    
                    # Draw label background
                    label_height = 42
                    cv2.rectangle(annotated_frame, (x, y - label_height), (x + w, y), box_color, -1)
                    
                    # Draw text labels
                    cv2.putText(annotated_frame, display_name, (x + 5, y - 24),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    cv2.putText(annotated_frame, status_sub, (x + 5, y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

            cv2.imshow("Real-Time Face Recognition - AI Attendance System", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("[INFO] 'Q' pressed. Exiting face recognition...")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and windows closed cleanly.")

if __name__ == "__main__":
    run_face_recognition_demo()

