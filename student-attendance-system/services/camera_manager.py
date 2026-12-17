import cv2
import threading
import time

class CameraManager:
    """
    Thread-safe Singleton Camera Manager.
    Maintains a single open VideoCapture(0) stream to prevent hardware lock conflicts on Windows.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(CameraManager, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.cap = None
        self.running = False
        self.frame = None
        self.thread = None
        self.lock = threading.Lock()
        self.camera_index = 0
        self.camera_error = None

    def start(self, camera_index=0):
        with self.lock:
            self.camera_index = camera_index
            self.camera_error = None

            # If capture thread is already active and running, reuse it
            if self.running and self.thread and self.thread.is_alive():
                print("[CAMERA] Camera stream already active and healthy.", flush=True)
                return True

            print(f"[CAMERA] Starting camera on index {camera_index}...", flush=True)

            self.running = True
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()
            print("[CAMERA] Camera capture thread launched successfully.", flush=True)

        # Wait up to 1.5s for camera hardware to initialize and deliver first frame
        start_wait = time.time()
        while time.time() - start_wait < 1.5:
            if self.frame is not None:
                print("[CAMERA] Frame received — Attendance stream ready.", flush=True)
                return True
            if self.camera_error:
                print(f"[CAMERA ERROR] {self.camera_error}", flush=True)
                return False
            time.sleep(0.05)

        return True

    def _capture_loop(self):
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            pass

        print(f"[CAMERA THREAD] Opening hardware on camera index {self.camera_index}...", flush=True)
        try:
            # Attempt 1: DirectShow backend (cv2.CAP_DSHOW)
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                print(f"[CAMERA WARNING] DirectShow failed to open index {self.camera_index}. Trying MSMF backend...", flush=True)
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_MSMF)

            if not cap or not cap.isOpened():
                if cap:
                    cap.release()
                self.camera_error = f"Unable to open camera hardware on index {self.camera_index}."
                print(f"[CAMERA ERROR] {self.camera_error}", flush=True)
                self.running = False
                return

            # Set resolution & FPS
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[CAMERA THREAD] Camera opened successfully ({actual_w}x{actual_h}).", flush=True)

            with self.lock:
                self.cap = cap

            while self.running and cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    with self.lock:
                        self.frame = frame.copy()
                    time.sleep(0.005)
                else:
                    print("[CAMERA ERROR] Unable to read frame from webcam", flush=True)
                    time.sleep(0.02)
        except Exception as e:
            print(f"[CAMERA THREAD ERROR] Exception in capture loop: {e}", flush=True)
            self.camera_error = str(e)
        finally:
            with self.lock:
                if self.cap:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self.frame = None
                self.running = False
            print("[CAMERA THREAD] Camera stopped and hardware released.", flush=True)
            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def get_frame(self):
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def stop(self):
        with self.lock:
            self.running = False
        print("[CAMERA] Camera stop requested.", flush=True)


