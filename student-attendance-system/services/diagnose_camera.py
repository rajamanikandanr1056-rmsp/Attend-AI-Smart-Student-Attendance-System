import cv2
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.face_detector import FaceDetector
except ImportError:
    from face_detector import FaceDetector

def diagnose():
    print("=" * 60)
    print("         WEBCAM & FACE DETECTION DIAGNOSTIC TOOL         ")
    print("=" * 60)

    print(f"OpenCV Version: {cv2.__version__}")
    
    backends = [
        ("DirectShow (CAP_DSHOW)", cv2.CAP_DSHOW),
        ("Media Foundation (CAP_MSMF)", cv2.CAP_MSMF),
        ("Default Backend (CAP_ANY)", cv2.CAP_ANY)
    ]

    working_camera_found = False
    working_index = None
    working_backend = None

    for idx in range(3):
        print(f"\nTesting Camera Index {idx}:")
        for name, backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
                opened = cap.isOpened()
                ret, frame = cap.read() if opened else (False, None)
                cap.release()
                
                status = "SUCCESS" if (opened and ret and frame is not None) else "FAILED"
                shape_info = f"Shape: {frame.shape}" if ret and frame is not None else "No Frame"
                print(f"  - {name}: [{status}] - {shape_info}")
                
                if opened and ret and frame is not None and not working_camera_found:
                    working_camera_found = True
                    working_index = idx
                    working_backend = backend
            except Exception as e:
                print(f"  - {name}: Exception: {e}")

    if not working_camera_found:
        print("\n[DIAGNOSTIC RESULT] ERROR: No working camera detected on indices 0, 1, or 2!")
        print("\nPossible Causes & Solutions:")
        print(" 1. Privacy Settings: Windows Settings > Privacy & Security > Camera")
        print("    -> Ensure 'Let desktop apps access your camera' is turned ON.")
        print(" 2. Camera In Use: Another app (Zoom, Teams, Skype, Chrome, Camera App) is using the webcam.")
        print("    -> Close all other camera apps and restart.")
        print(" 3. Physical Switch / Key: Many laptops (Lenovo, Asus, MSI, HP) have a physical privacy switch or Fn key (e.g., Fn + F6, Fn + F10) that disables the webcam at hardware level.")
        return

    print(f"\n[DIAGNOSTIC RESULT] Working camera found at Index {working_index}!")

    # Test Face Detection on Captured Frame
    print("\nTesting Face Detection on captured frame...")
    detector = FaceDetector()
    cap = cv2.VideoCapture(working_index, working_backend)
    ret, frame = cap.read()
    cap.release()

    if ret and frame is not None:
        faces = detector.detect_faces(frame)
        print(f"[FACE DETECTOR TEST] Detected {len(faces)} face(s) in test frame.")
        if len(faces) == 0:
            print("[TIP] If no face was detected:")
            print("  - Sit closer to the camera.")
            print("  - Ensure your face is well-lit from the front.")
            print("  - Avoid bright backlighting (e.g. sitting in front of a bright window).")
    else:
        print("[ERROR] Could not grab test frame for face detection.")

if __name__ == "__main__":
    diagnose()

