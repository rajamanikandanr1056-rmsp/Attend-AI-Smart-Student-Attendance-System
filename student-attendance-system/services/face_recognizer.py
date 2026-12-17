import os
import cv2
import json
import numpy as np

class FaceRecognizerService:
    """
    Reusable Face Recognition service using OpenCV LBPH (Local Binary Patterns Histograms).
    Loads student data from data/students/<student_id>/, trains the model once,
    and classifies incoming face frames with a distance threshold.
    """
    def __init__(self, data_dir=None, threshold=65.0):
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data_dir = os.path.join(base_dir, 'data', 'students')
        else:
            self.data_dir = data_dir

        self.threshold = threshold  # LBPH distance threshold (lower = closer match)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        self.label_map = {}  # Map int label -> { "student_id": ..., "student_name": ... }
        self.is_trained = False
        
        # Load student dataset and train model on initialization
        self.train_model()

    def train_model(self):
        """
        Loads registered student face images from data/students/ and trains the LBPH model once.
        """
        if not os.path.exists(self.data_dir):
            print(f"[WARNING] Student dataset directory '{self.data_dir}' does not exist.")
            self.is_trained = False
            return False

        student_dirs = [d for d in os.listdir(self.data_dir) if os.path.isdir(os.path.join(self.data_dir, d))]
        if not student_dirs:
            print("[WARNING] No registered student folders found in data/students/.")
            self.is_trained = False
            return False

        faces = []
        labels = []
        self.label_map = {}
        current_numeric_id = 1

        print("[INFO] Loading student dataset and training face recognition model...")
        for student_id in student_dirs:
            student_path = os.path.join(self.data_dir, student_id)
            info_file = os.path.join(student_path, "student_info.json")
            
            # Read student metadata
            student_name = student_id
            if os.path.exists(info_file):
                try:
                    with open(info_file, "r") as f:
                        meta = json.load(f)
                        student_name = meta.get("student_name", student_id)
                except Exception as e:
                    print(f"[WARNING] Could not read metadata for {student_id}: {e}")

            # Assign integer label for OpenCV LBPH recognizer
            label_id = current_numeric_id
            self.label_map[label_id] = {
                "student_id": student_id,
                "student_name": student_name
            }
            current_numeric_id += 1

            # Load face images for student
            image_files = [f for f in os.listdir(student_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            loaded_count = 0
            for img_name in image_files:
                img_path = os.path.join(student_path, img_name)
                gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if gray_img is None:
                    continue
                
                # Preprocess: resize to standard 200x200 and equalize histogram
                resized_img = cv2.resize(gray_img, (200, 200))
                equalized_img = cv2.equalizeHist(resized_img)
                
                faces.append(equalized_img)
                labels.append(label_id)
                loaded_count += 1

            print(f"[DATASET] Loaded {loaded_count} face sample(s) for Student: {student_name} ({student_id})")

        if not faces:
            print("[WARNING] No valid face images loaded for training.")
            self.is_trained = False
            return False

        # Train OpenCV LBPH face recognizer model
        self.recognizer.train(faces, np.array(labels))
        self.is_trained = True
        print(f"[SUCCESS] Face recognition model trained with {len(faces)} samples across {len(self.label_map)} student(s).")
        return True

    def recognize_face(self, face_roi):
        """
        Recognizes a cropped BGR or grayscale face ROI frame.
        Returns dictionary containing match result, student ID, student name, and distance metric.
        """
        if not self.is_trained or face_roi is None or face_roi.size == 0:
            return {
                "match": False,
                "student_id": "N/A",
                "student_name": "Unknown Student",
                "confidence_score": 0.0,
                "distance": 999.0
            }

        try:
            # Convert face ROI to grayscale, resize, and equalize histogram
            if len(face_roi.shape) == 3:
                gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            else:
                gray_face = face_roi

            if gray_face is None or gray_face.size == 0:
                return {
                    "match": False,
                    "student_id": "N/A",
                    "student_name": "Unknown Student",
                    "confidence_score": 0.0,
                    "distance": 999.0
                }

            resized_face = cv2.resize(gray_face, (200, 200))
            equalized_face = cv2.equalizeHist(resized_face)

            # Predict label and LBPH distance
            label, distance = self.recognizer.predict(equalized_face)

            # Convert distance to human-readable confidence percentage (0-100%)
            confidence_percentage = max(0.0, min(100.0, round((1.0 - (distance / 100.0)) * 100.0, 1)))

            # Compare against threshold (distance <= threshold indicates a match)
            if distance <= self.threshold and label in self.label_map:
                student_info = self.label_map[label]
                return {
                    "match": True,
                    "student_id": student_info["student_id"],
                    "student_name": student_info["student_name"],
                    "confidence_score": confidence_percentage,
                    "distance": round(distance, 2)
                }
            else:
                return {
                    "match": False,
                    "student_id": "N/A",
                    "student_name": "Unknown Student",
                    "confidence_score": confidence_percentage,
                    "distance": round(distance, 2)
                }
        except Exception as e:
            print(f"[FACE RECOGNIZER ERROR] Exception in recognize_face: {e}")
            return {
                "match": False,
                "student_id": "N/A",
                "student_name": "Unknown Student",
                "confidence_score": 0.0,
                "distance": 999.0
            }

