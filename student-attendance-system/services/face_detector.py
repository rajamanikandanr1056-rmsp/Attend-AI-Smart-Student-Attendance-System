import cv2
import mediapipe as mp
import numpy as np
import threading

class FaceDetector:
    """
    Dual-Engine Face Detector combining OpenCV Haar Cascade and MediaPipe Face Detection.
    Provides maximum face detection sensitivity under low lighting, distance, and face tilts.
    """
    def __init__(self, scale_factor=1.05, min_neighbors=4, min_size=(20, 20)):
        # 1. Primary Detector: OpenCV Haar Cascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

        # 2. Secondary Fallback Detector: MediaPipe Face Detection (Thread-Local)
        self.mp_face_detection = mp.solutions.face_detection
        self._thread_local = threading.local()

    def _get_mp_detector(self):
        if not hasattr(self._thread_local, 'mp_detector') or self._thread_local.mp_detector is None:
            self._thread_local.mp_detector = self.mp_face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=0.4
            )
        return self._thread_local.mp_detector

    def detect_faces(self, frame):
        """
        Detect faces in frame.
        First tries OpenCV Haar Cascade with histogram equalization.
        If OpenCV detects 0 faces, falls back to MediaPipe Face Detection for max accuracy.
        
        Returns:
            faces: list of bounding box tuples [(x, y, w, h), ...]
        """
        if frame is None or frame.size == 0:
            return []

        # 1. Primary Check: OpenCV Haar Cascade with Histogram Equalization
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_equalized = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(
            gray_equalized,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )

        if len(faces) > 0:
            return [tuple(map(int, f)) for f in faces]

        # 2. Secondary Fallback: MediaPipe Face Detector (Robust under dim light & face angles)
        h_img, w_img, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._get_mp_detector().process(rgb_frame)

        mp_faces = []
        if results.detections:
            for detection in results.detections:
                bboxC = detection.location_data.relative_bounding_box
                x = int(bboxC.xmin * w_img)
                y = int(bboxC.ymin * h_img)
                w = int(bboxC.width * w_img)
                h = int(bboxC.height * h_img)

                # Clamp bounding box coordinates within image boundaries
                x = max(0, x)
                y = max(0, y)
                w = min(w_img - x, w)
                h = min(h_img - y, h)

                if w > 15 and h > 15:
                    mp_faces.append((x, y, w, h))

        return mp_faces


    def draw_faces(self, frame, faces):
        annotated_frame = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(annotated_frame, "Face", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return annotated_frame

    def close(self):
        if hasattr(self._thread_local, 'mp_detector') and self._thread_local.mp_detector is not None:
            try:
                self._thread_local.mp_detector.close()
            except Exception:
                pass
            self._thread_local.mp_detector = None

