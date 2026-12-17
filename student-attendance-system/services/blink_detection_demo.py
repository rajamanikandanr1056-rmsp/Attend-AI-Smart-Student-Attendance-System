import cv2
import sys
import os

# Ensure local services imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.eye_detector import EyeDetectorService
    from services.blink_detector import BlinkDetectorService
except ImportError:
    from eye_detector import EyeDetectorService
    from blink_detector import BlinkDetectorService

def run_blink_detection_demo(camera_index=0, ear_threshold=0.20, consec_frames=2, cooldown_frames=5):
    """
    Real-time Eye Blink Detection module using MediaPipe Eye Mesh landmarks
    and temporal state machine (OPEN -> CLOSED -> OPEN).
    """
    print("[INFO] Initializing MediaPipe Eye Detector and Blink State Machine...")
    try:
        eye_detector = EyeDetectorService(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
        blink_detector = BlinkDetectorService(
            ear_threshold=ear_threshold,
            consec_frames=consec_frames,
            cooldown_frames=cooldown_frames
        )
    except Exception as e:
        print(f"[ERROR] Could not initialize services: {e}")
        return

    print("[INFO] Opening webcam for blink detection...")
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not access camera at index {camera_index}.")
        return

    print("[SUCCESS] Blink Detection System running!")
    print(f"[CONFIG] EAR Threshold: {ear_threshold} | Min Consecutive Frames: {consec_frames} | Cooldown: {cooldown_frames}")
    print("Press 'Q' or 'q' in the video window to quit.")

    blink_flash_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to read frame from webcam.")
                break

            # 1. Process eye landmarks
            processed_faces = eye_detector.process_frame(frame)
            annotated_frame = eye_detector.draw_eye_landmarks(frame, processed_faces)

            # 2. Extract EAR value and update Blink State Machine
            if processed_faces:
                face_data = processed_faces[0]
                avg_ear = face_data["avg_ear"]
                blink_data = blink_detector.update(avg_ear)
            else:
                blink_data = blink_detector.update(None)

            # Check if a new blink occurred in this frame
            if blink_data["is_new_blink"]:
                blink_flash_counter = 6  # Display visual flash for 6 frames

            # 3. Draw Blink Status Overlay Panel
            panel_color = (0, 100, 0) if blink_data["eye_state"] == "OPEN" else (0, 0, 150)
            if blink_flash_counter > 0:
                panel_color = (0, 200, 255)  # Gold flash on new blink
                blink_flash_counter -= 1

            cv2.rectangle(annotated_frame, (10, 60), (340, 165), panel_color, -1)
            cv2.rectangle(annotated_frame, (10, 60), (340, 165), (255, 255, 255), 1)

            cv2.putText(annotated_frame, f"Eye State: {blink_data['eye_state']}", (20, 88),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(annotated_frame, f"Blinks Counted: {blink_data['blink_count']}", (20, 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(annotated_frame, f"EAR Measurement: {blink_data['avg_ear']:.3f}", (20, 148),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            # Display window
            cv2.imshow("Real-Time Eye Blink Detection - AI Attendance", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("[INFO] 'Q' pressed. Exiting blink detection...")
                break

    finally:
        cap.release()
        eye_detector.close()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and resources freed cleanly.")

if __name__ == "__main__":
    # Thresholds can be adjusted easily here or passed as arguments
    run_blink_detection_demo(ear_threshold=0.20, consec_frames=2, cooldown_frames=5)

