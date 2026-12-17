import cv2
import numpy as np
import mediapipe as mp
import threading

class EyeDetectorService:
    """
    Eye Landmark and Eye Aspect Ratio (EAR) Detection Service using MediaPipe Face Mesh.
    Extracts 6-point eye landmarks per eye and calculates EAR for blink analysis.
    """
    # MediaPipe 468 Face Mesh Landmark Indices for Right and Left Eyes:
    # Right Eye: [P1 (outer), P2 (top1), P3 (top2), P4 (inner), P5 (bottom2), P6 (bottom1)]
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    # Left Eye: [P1 (inner), P2 (top1), P3 (top2), P4 (outer), P5 (bottom2), P6 (bottom1)]
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def __init__(self, max_num_faces=2, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.max_num_faces = max_num_faces
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._thread_local = threading.local()

    def _get_face_mesh(self):
        if not hasattr(self._thread_local, 'face_mesh') or self._thread_local.face_mesh is None:
            self._thread_local.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=self.max_num_faces,
                refine_landmarks=True,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
        return self._thread_local.face_mesh

    def _euclidean_distance(self, point1, point2):
        """Calculates 2D Euclidean distance between two coordinate tuples."""
        return np.linalg.norm(np.array(point1) - np.array(point2))

    def calculate_ear(self, eye_landmarks):
        """
        Calculates Eye Aspect Ratio (EAR) given 6 eye 2D landmark points.
        Formula: EAR = (||P2 - P6|| + ||P3 - P5||) / (2.0 * ||P1 - P4||)
        """
        if eye_landmarks is None or len(eye_landmarks) < 6:
            return 0.0

        p1, p2, p3, p4, p5, p6 = eye_landmarks
        
        # Vertical distances
        v1 = float(self._euclidean_distance(p2, p6))
        v2 = float(self._euclidean_distance(p3, p5))

        # Horizontal distance
        h = float(self._euclidean_distance(p1, p4))

        if h == 0:
            return 0.0

        ear = float((v1 + v2) / (2.0 * h))
        return float(ear)

    def process_frame(self, frame):
        """
        Processes a BGR image frame and extracts eye landmark points & EAR measurements.
        Returns a list of dicts for each detected face.
        """
        h_img, w_img, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mesh_results = self._get_face_mesh().process(rgb_frame)

        processed_faces = []

        if mesh_results.multi_face_landmarks:
            for face_landmarks in mesh_results.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                # Extract pixel coordinates for right eye
                right_eye_pts = []
                for idx in self.RIGHT_EYE_INDICES:
                    lm = landmarks[idx]
                    right_eye_pts.append((int(lm.x * w_img), int(lm.y * h_img)))

                # Extract pixel coordinates for left eye
                left_eye_pts = []
                for idx in self.LEFT_EYE_INDICES:
                    lm = landmarks[idx]
                    left_eye_pts.append((int(lm.x * w_img), int(lm.y * h_img)))

                right_ear = self.calculate_ear(right_eye_pts)
                left_ear = self.calculate_ear(left_eye_pts)
                avg_ear = (left_ear + right_ear) / 2.0

                processed_faces.append({
                    "right_eye_points": right_eye_pts,
                    "left_eye_points": left_eye_pts,
                    "right_ear": round(right_ear, 3),
                    "left_ear": round(left_ear, 3),
                    "avg_ear": round(avg_ear, 3)
                })

        return processed_faces

    def draw_eye_landmarks(self, frame, processed_faces):
        """
        Draws eye landmark points, contours, and displays real-time EAR metrics overlay.
        """
        annotated_frame = frame.copy()

        # Display header background box
        cv2.rectangle(annotated_frame, (0, 0), (640, 50), (40, 40, 40), -1)
        
        if not processed_faces:
            cv2.putText(annotated_frame, "Eye Detector: No Face Detected", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            return annotated_frame

        cv2.putText(annotated_frame, f"Faces Detected: {len(processed_faces)}", (15, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        for i, face_data in enumerate(processed_faces):
            r_pts = face_data["right_eye_points"]
            l_pts = face_data["left_eye_points"]
            avg_ear = face_data["avg_ear"]

            # Draw Right Eye Landmarks (Yellow points & Cyan contour line)
            cv2.polylines(annotated_frame, [np.array(r_pts)], True, (255, 255, 0), 1)
            for pt in r_pts:
                cv2.circle(annotated_frame, pt, 2, (0, 255, 255), -1)

            # Draw Left Eye Landmarks (Yellow points & Cyan contour line)
            cv2.polylines(annotated_frame, [np.array(l_pts)], True, (255, 255, 0), 1)
            for pt in l_pts:
                cv2.circle(annotated_frame, pt, 2, (0, 255, 255), -1)

            # Visual threshold indicator (Eye Open vs Eye Closed sample)
            isOpen = avg_ear >= 0.20
            ear_status = "Open" if isOpen else "Closed/Narrow"
            status_color = (0, 255, 0) if isOpen else (0, 0, 255)

            # Display EAR metrics text overlay
            info_text = f"Eye EAR: {avg_ear:.3f} | L: {face_data['left_ear']:.3f} | R: {face_data['right_ear']:.3f} [{ear_status}]"
            cv2.putText(annotated_frame, info_text, (15, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

        return annotated_frame

    def close(self):
        if hasattr(self._thread_local, 'face_mesh') and self._thread_local.face_mesh is not None:
            try:
                self._thread_local.face_mesh.close()
            except Exception:
                pass
            self._thread_local.face_mesh = None

