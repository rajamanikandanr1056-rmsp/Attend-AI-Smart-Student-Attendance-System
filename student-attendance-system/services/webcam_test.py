import cv2

def test_webcam(camera_index=0):
    """
    OpenCV webcam test module.
    - Opens the default webcam (index 0).
    - Displays live feed in an OpenCV window.
    - Press 'Q' or 'q' to quit.
    - Handles camera opening and frame capture errors.
    - Properly releases camera and destroys windows on exit.
    """
    print("Initializing webcam...")
    
    # Open default camera. cv2.CAP_DSHOW provides fast camera access on Windows.
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    
    # Fallback to standard backend if CAP_DSHOW is unavailable
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)

    # Check if webcam was opened successfully
    if not cap.isOpened():
        print(f"[ERROR] Unable to open webcam at index {camera_index}.")
        print("Please ensure your webcam is connected and not being used by another application.")
        return

    print("[SUCCESS] Webcam opened successfully!")
    print("Press 'Q' or 'q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            
            if not ret or frame is None:
                print("[ERROR] Failed to read frame from webcam.")
                break

            # Display live camera stream
            cv2.imshow("Webcam Test - AI Attendance System", frame)

            # Wait for key press; exit if 'q' or 'Q' is pressed
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                print("[INFO] 'Q' pressed. Exiting webcam feed...")
                break

    finally:
        # Guarantee camera release and window destruction
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Webcam released and windows closed cleanly.")

if __name__ == "__main__":
    test_webcam()

