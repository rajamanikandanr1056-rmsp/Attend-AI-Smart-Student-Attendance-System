import os
import sys
import datetime
import cv2

# Ensure relative imports resolve cleanly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from services.face_detector import FaceDetector
    from services.face_recognizer import FaceRecognizerService
    from services.eye_detector import EyeDetectorService
    from services.blink_detector import BlinkDetectorService
    from services.speaker_verifier import SpeakerVerifier
except ImportError:
    from face_detector import FaceDetector
    from face_recognizer import FaceRecognizerService
    from eye_detector import EyeDetectorService
    from blink_detector import BlinkDetectorService
    from speaker_verifier import SpeakerVerifier

from database.db_manager import DatabaseManager

class AttendanceService:
    """
    Core business logic orchestrator for Multimodal AI Attendance System.
    Evaluates: Face Detection -> Face Recognition -> Voice Verification -> Eye-Blink Check -> Database Logging.
    Handles single face, multiple faces, unknown students, voice verification failure, and duplicate attendance protection.
    """
    def __init__(self, db_manager=None, recognition_threshold=65.0, ear_threshold=0.25, voice_threshold=0.80):
        self.db = db_manager if db_manager else DatabaseManager()
        self.db.init_db()

        self.face_detector = FaceDetector(scale_factor=1.1, min_neighbors=5, min_size=(30, 30))
        self.recognizer = FaceRecognizerService(threshold=recognition_threshold)
        self.eye_detector = EyeDetectorService(max_num_faces=2)
        self.blink_detector = BlinkDetectorService(ear_threshold=ear_threshold, consec_frames=1)
        self.speaker_verifier = SpeakerVerifier(threshold=voice_threshold)

        # Verified Session Lock Attributes
        self.verified_student_id = None
        self.verified_student_name = None
        self.verified_voice_student_id = None
        self.blink_mode_active = False
        self.attendance_marked = False
        self.face_loss_counter = 0

        # Presence tracking attributes
        self.last_recognized_student_id = None
        self.last_recognized_student_name = None
        self.last_recognized_time = 0

    def is_student_present(self, student_id, max_age_seconds=15):
        """
        Confirms whether claimed student_id is currently recognized/present in front of camera.
        """
        if not student_id:
            return False
        if self.verified_student_id == student_id:
            return True
        if getattr(self, 'last_recognized_student_id', None) == student_id:
            import time as _t
            if _t.time() - getattr(self, 'last_recognized_time', 0) <= max_age_seconds:
                return True
        return False

    def process_frame(self, frame):
        """
        Processes a single camera video frame.
        Evaluates recognition, liveness, and database logging.
        Returns: (annotated_frame, status_info)
        """
        annotated_frame = frame.copy()
        h_img, w_img, _ = frame.shape
        
        # --- BRANCH 0: ATTENDANCE ALREADY MARKED IN CURRENT SESSION (LATCHED) ---
        if self.attendance_marked and self.verified_student_id:
            self._draw_status_header(
                annotated_frame,
                f"Multimodal Verified: {self.verified_student_name}",
                "Attendance marked successfully",
                (0, 180, 0)
            )
            return annotated_frame, {
                "status": "MARKED_SUCCESS",
                "student_id": self.verified_student_id,
                "student_name": self.verified_student_name,
                "face_verified": True,
                "voice_verified": True,
                "blink_verified": True,
                "eye_state": "VERIFIED",
                "message": "ATTENDANCE MARKED SUCCESSFULLY"
            }

        # --- BRANCH A: BLINK MODE ACTIVE (STUDENT VERIFIED & LOCKED) ---
        if self.blink_mode_active and self.verified_student_id:
            student_id = self.verified_student_id
            student_name = self.verified_student_name

            # Process Eye Aspect Ratio and Blink Detection directly on live frame
            eye_faces = self.eye_detector.process_frame(frame)
            if eye_faces and len(eye_faces) > 0:
                self.face_loss_counter = 0
                avg_ear = eye_faces[0]["avg_ear"]
                annotated_frame = self.eye_detector.draw_eye_landmarks(annotated_frame, [eye_faces[0]])
            else:
                self.face_loss_counter += 1
                avg_ear = None
                # Reset session only after prolonged face absence (25 consecutive frames ~ 1.5 seconds)
                if self.face_loss_counter > 25:
                    print(f"[BLINK SESSION RESET] Prolonged face loss detected for student {student_id}")
                    self.reset_session()
                    self._draw_status_header(annotated_frame, "Looking for face...", "Please stand in front of camera", (50, 50, 50))
                    return annotated_frame, {
                        "status": "NO_FACE",
                        "student_id": "--",
                        "student_name": "--",
                        "eye_state": "NO FACE",
                        "message": "Looking for face..."
                    }

            # Update blink temporal state machine (WITHOUT resetting on 1-frame face loss)
            blink_data = self.blink_detector.update(avg_ear)

            # Detailed terminal debug logging per frame during Blink Mode
            left_ear_val = eye_faces[0].get("left_ear", 0.0) if (eye_faces and len(eye_faces) > 0) else 0.0
            right_ear_val = eye_faces[0].get("right_ear", 0.0) if (eye_faces and len(eye_faces) > 0) else 0.0
            ear_str = f"{avg_ear:.3f}" if avg_ear is not None else "NONE"
            print(f"[BLINK DEBUG] Student: {student_id} | Landmarks: {'YES' if eye_faces else 'NO'} | L_EAR: {left_ear_val:.3f} | R_EAR: {right_ear_val:.3f} | Avg_EAR: {ear_str} | State: {blink_data['eye_state']} | ClosedFrames: {blink_data['closed_frames']}")

            # Check for valid blink confirmation
            if blink_data.get("is_new_blink", False) or blink_data.get("has_blinked", False):
                now = datetime.datetime.now()
                date_str = now.strftime("%Y-%m-%d")
                time_str = now.strftime("%H:%M:%S")

                success, db_msg = self.db.mark_attendance(
                    student_id=student_id,
                    date_str=date_str,
                    time_str=time_str,
                    status="Present"
                )

                if success:
                    print(f"[ATTENDANCE SUCCESS] Student {student_id} ({student_name}) marked Present at {time_str}")
                    self.attendance_marked = True
                    self.verified_student_id = student_id
                    self.verified_student_name = student_name
                    self.blink_mode_active = False

                    self._draw_status_header(
                        annotated_frame,
                        f"Multimodal Verified: {student_name}",
                        "Attendance marked successfully",
                        (0, 180, 0)
                    )
                    return annotated_frame, {
                        "status": "MARKED_SUCCESS",
                        "student_id": student_id,
                        "student_name": student_name,
                        "face_verified": True,
                        "voice_verified": True,
                        "blink_verified": True,
                        "eye_state": "VERIFIED",
                        "date": date_str,
                        "time": time_str,
                        "message": "ATTENDANCE MARKED SUCCESSFULLY"
                    }
                else:
                    print(f"[ATTENDANCE DB REJECTED] {db_msg}")
                    self._draw_status_header(
                        annotated_frame,
                        f"Attendance Error: {student_name}",
                        db_msg,
                        (0, 0, 200)
                    )
                    return annotated_frame, {
                        "status": "ATTENDANCE_ERROR",
                        "student_id": student_id,
                        "student_name": student_name,
                        "face_verified": True,
                        "voice_verified": True,
                        "blink_verified": True,
                        "eye_state": "ERROR",
                        "message": db_msg
                    }

            # Awaiting eye blink
            ear_text = f"EAR: {avg_ear:.2f}" if avg_ear is not None else "EAR: --"
            self._draw_status_header(
                annotated_frame,
                f"Face & Voice Verified: {student_name} [{ear_text}]",
                "Please blink to complete verification",
                (0, 150, 255)
            )

            return annotated_frame, {
                "status": "WAITING_FOR_BLINK",
                "student_id": student_id,
                "student_name": student_name,
                "face_verified": True,
                "voice_verified": True,
                "blink_verified": False,
                "eye_state": blink_data["eye_state"],
                "avg_ear": avg_ear,
                "message": f"Please blink once to complete attendance ({ear_text})"
            }

        # --- BRANCH B: PRE-VERIFICATION RECOGNITION FLOW ---
        faces = self.face_detector.detect_faces(frame)

        # Handle No Face scenario
        if faces is None or len(faces) == 0:
            self._draw_status_header(annotated_frame, "Looking for face...", "Please stand in front of camera", (50, 50, 50))
            return annotated_frame, {
                "status": "NO_FACE",
                "student_id": "--",
                "student_name": "--",
                "eye_state": "NO FACE",
                "message": "Looking for face..."
            }

        # Handle Multiple Faces scenario safely
        if len(faces) > 1:
            for (fx, fy, fw, fh) in faces:
                cv2.rectangle(annotated_frame, (fx, fy), (fx + fw, fy + fh), (0, 255, 255), 2)
                cv2.putText(annotated_frame, "Face", (fx, fy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            self._draw_status_header(
                annotated_frame,
                "Multiple Faces Detected!",
                "Please ensure only ONE person is in camera view",
                (0, 100, 200)
            )
            return annotated_frame, {
                "status": "MULTIPLE_FACES",
                "student_id": "--",
                "student_name": "--",
                "eye_state": "MULTIPLE",
                "message": "Multiple faces detected! Please stand alone."
            }

        # Extract primary single face ROI
        x, y, w, h = faces[0]
        padding = 10
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(w_img, x + w + padding), min(h_img, y + h + padding)

        if x2 <= x1 or y2 <= y1:
            self._draw_status_header(annotated_frame, "Looking for face...", "Please stand in front of camera", (50, 50, 50))
            return annotated_frame, {
                "status": "NO_FACE",
                "student_id": "--",
                "student_name": "--",
                "eye_state": "NO FACE",
                "message": "Looking for face..."
            }

        face_roi = frame[y1:y2, x1:x2]
        if face_roi is None or face_roi.size == 0:
            self._draw_status_header(annotated_frame, "Looking for face...", "Please stand in front of camera", (50, 50, 50))
            return annotated_frame, {
                "status": "NO_FACE",
                "student_id": "--",
                "student_name": "--",
                "eye_state": "NO FACE",
                "message": "Looking for face..."
            }

        # 2. Recognize Face
        rec_result = self.recognizer.recognize_face(face_roi)

        if not rec_result["match"]:
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.rectangle(annotated_frame, (x, y - 35), (x + w, y), (0, 0, 255), -1)
            cv2.putText(annotated_frame, "Unknown Student", (x + 5, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            self._draw_status_header(annotated_frame, "Unknown Student", "Registration required", (0, 0, 200))
            return annotated_frame, {
                "status": "UNKNOWN_STUDENT",
                "student_id": "--",
                "student_name": "Unknown Student",
                "eye_state": "--",
                "message": "Unknown Student"
            }

        # Face is successfully recognized!
        student_id = rec_result["student_id"]
        student_name = rec_result["student_name"]
        import time as _t
        self.last_recognized_student_id = student_id
        self.last_recognized_student_name = student_name
        self.last_recognized_time = _t.time()

        # 3. Check if student has already been marked for current 4-hour session
        already_marked = self.db.is_attendance_marked_for_session(student_id)

        if already_marked:
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 140, 255), 2)
            cv2.rectangle(annotated_frame, (x, y - 35), (x + w, y), (0, 140, 255), -1)
            cv2.putText(annotated_frame, f"{student_name} (Already Marked)", (x + 5, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            self._draw_status_header(
                annotated_frame,
                f"Face recognized: {student_name} ({student_id})",
                "Attendance already marked for this 4-hour session.",
                (0, 100, 200)
            )
            return annotated_frame, {
                "status": "ALREADY_MARKED",
                "student_id": student_id,
                "student_name": student_name,
                "eye_state": "VERIFIED",
                "message": "Attendance already marked for this 4-hour session."
            }

        # 4. Check Voice Verification status for recognized student
        registered_voice = self.speaker_verifier.extractor.load_embedding(student_id)
        if registered_voice is None:
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.rectangle(annotated_frame, (x, y - 35), (x + w, y), (0, 165, 255), -1)
            cv2.putText(annotated_frame, f"{student_name} (Voice Profile Missing)", (x + 5, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            self._draw_status_header(
                annotated_frame,
                f"Face recognized: {student_name} ({student_id})",
                "Voice profile missing! Register voice first.",
                (0, 120, 255)
            )
            return annotated_frame, {
                "status": "VOICE_PROFILE_MISSING",
                "student_id": student_id,
                "student_name": student_name,
                "face_verified": True,
                "voice_verified": False,
                "blink_verified": False,
                "eye_state": "--",
                "message": "Voice profile missing! Register voice first."
            }

        # Check if voice verification has been explicitly completed for current recognized student
        is_voice_verified = (self.verified_voice_student_id == student_id)

        if is_voice_verified:
            # LOCK VERIFIED STUDENT FOR BLINK MODE
            self.verified_student_id = student_id
            self.verified_student_name = student_name
            self.blink_mode_active = True
            self.blink_detector.reset()
            print(f"[VERIFIED STUDENT LOCKED] Student {student_id} ({student_name}) locked for Blink Mode.")
        else:
            # Voice check pending
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (255, 191, 0), 2)
            cv2.rectangle(annotated_frame, (x, y - 35), (x + w, y), (255, 191, 0), -1)
            cv2.putText(annotated_frame, f"{student_name} (Click 'Verify Voice')", (x + 5, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            self._draw_status_header(
                annotated_frame,
                f"Face recognized: {student_name} ({student_id})",
                "Click 'Verify Voice' button or speak into mic",
                (200, 140, 0)
            )
            return annotated_frame, {
                "status": "WAITING_FOR_VOICE",
                "student_id": student_id,
                "student_name": student_name,
                "face_verified": True,
                "voice_verified": False,
                "blink_verified": False,
                "eye_state": "--",
                "message": "Face recognized! Please click 'Verify Voice' to speak."
            }

    def reset_session(self):
        """Clears current verified student session state."""
        self.verified_student_id = None
        self.verified_student_name = None
        self.verified_voice_student_id = None
        self.blink_mode_active = False
        self.attendance_marked = False
        self.face_loss_counter = 0
        self.last_recognized_student_id = None
        self.last_recognized_student_name = None
        self.last_recognized_time = 0
        self.blink_detector.reset()

    def _draw_status_header(self, frame, main_title, sub_title, bg_color):
        """Draws top status bar overlay dynamically scaled to full camera frame width."""
        h_img, w_img, _ = frame.shape
        cv2.rectangle(frame, (0, 0), (w_img, 60), bg_color, -1)
        cv2.putText(frame, main_title, (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, sub_title, (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    def close(self):
        self.eye_detector.close()

