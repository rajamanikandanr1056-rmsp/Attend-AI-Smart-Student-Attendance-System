import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from services.voice_recorder import VoiceRecorder
    from services.voice_feature_extractor import VoiceFeatureExtractor
except ImportError:
    from voice_recorder import VoiceRecorder
    from voice_feature_extractor import VoiceFeatureExtractor

VOICE_VERIFICATION_THRESHOLD = 0.80

# Temp directory for live verification WAV files (separate from enrolled voice samples)
def _get_verify_temp_dir():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    temp_dir = os.path.join(base_dir, 'data', 'test_verification')
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir

class SpeakerVerifier:
    """
    Speaker Verification module for AI Student Attendance System.
    Compares live voice sample embedding with registered student voice profile.
    Uses multi-sample similarity evaluation with strict verification threshold (0.80).
    """
    def __init__(self, threshold=VOICE_VERIFICATION_THRESHOLD, voice_recorder=None, feature_extractor=None):
        self.threshold = threshold
        self.recorder = voice_recorder if voice_recorder else VoiceRecorder()
        self.extractor = feature_extractor if feature_extractor else VoiceFeatureExtractor()

    def compute_cosine_similarity(self, emb1, emb2):
        """
        Calculates cosine similarity between two normalized 1D embedding vectors.
        Cosine Similarity = (emb1 . emb2) / (||emb1|| * ||emb2||)
        Returns: float in range [-1.0, 1.0] (for L2-normalized vectors, dot product)
        """
        if emb1 is None or emb2 is None:
            return 0.0

        emb1 = np.asarray(emb1, dtype=np.float32).flatten()
        emb2 = np.asarray(emb2, dtype=np.float32).flatten()

        if emb1.size == 0 or emb2.size == 0:
            return 0.0

        if not np.all(np.isfinite(emb1)) or not np.all(np.isfinite(emb2)):
            return 0.0

        if emb1.shape != emb2.shape:
            print(f"[SPEAKER VERIFICATION ERROR] Dimension mismatch: Live shape {emb1.shape} vs Profile shape {emb2.shape}")
            return 0.0

        dot_product = float(np.dot(emb1, emb2))
        norm1 = float(np.linalg.norm(emb1))
        norm2 = float(np.linalg.norm(emb2))

        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0

        similarity = float(dot_product / (norm1 * norm2))
        return float(np.clip(similarity, -1.0, 1.0))

    def evaluate_voice_match(self, live_embedding, registered_data, custom_threshold=None):
        """
        Evaluates live embedding against registered voice data (dict with 'centroid' & 'samples' or 1D array).
        Returns: (is_match: bool, confidence_score: float, thresh: float, details_dict)
        """
        thresh = custom_threshold if custom_threshold is not None else self.threshold

        if isinstance(registered_data, dict):
            centroid = registered_data.get("centroid")
            samples = registered_data.get("samples", [])
        elif isinstance(registered_data, (np.ndarray, list)):
            centroid = np.asarray(registered_data, dtype=np.float32)
            samples = [centroid]
        else:
            return False, 0.0, thresh, {"num_samples": 0}

        # Log shapes for diagnostics
        live_shape = np.asarray(live_embedding, dtype=np.float32).flatten().shape if live_embedding is not None else None
        centroid_shape = np.asarray(centroid, dtype=np.float32).flatten().shape if centroid is not None else None
        print(f"[VOICE EVAL] Live embedding shape: {live_shape}, Registered centroid shape: {centroid_shape}")

        # Early exit: centroid dimension mismatch
        if live_shape and centroid_shape and live_shape != centroid_shape:
            print(
                f"[VOICE EVAL SHAPE MISMATCH] Live shape {live_shape} vs profile shape {centroid_shape}. "
                "Voice profile was enrolled with a different extractor version. Student must re-enroll voice."
            )
            return False, 0.0, thresh, {"num_samples": 0, "reason": "dimension_mismatch"}

        sample_sims = []
        for sample_emb in samples:
            if sample_emb is not None and sample_emb.size > 0:
                sim = self.compute_cosine_similarity(live_embedding, sample_emb)
                sample_sims.append(sim)

        centroid_sim = self.compute_cosine_similarity(live_embedding, centroid) if centroid is not None else 0.0
        
        if sample_sims:
            max_sim = float(np.max(sample_sims))
            avg_sim = float(np.mean(sample_sims))
            # Composite confidence score combining max sample similarity and centroid similarity
            confidence_score = float(0.6 * max_sim + 0.4 * centroid_sim)
        else:
            confidence_score = float(centroid_sim)
            max_sim = centroid_sim

        is_match = bool(confidence_score >= thresh)
        reason = "score_above_threshold" if is_match else f"score_below_threshold (similarity {confidence_score:.4f} < {thresh:.2f})"

        return is_match, round(confidence_score, 4), thresh, {
            "num_samples": len(samples),
            "centroid_sim": round(centroid_sim, 4),
            "max_sample_sim": round(max_sim, 4) if sample_sims else round(centroid_sim, 4),
            "reason": reason
        }

    def verify_live_voice(self, claimed_student_id, duration=5, custom_threshold=None):
        """
        Records live audio from mic, extracts embedding, compares with claimed_student_id embedding.
        
        Returns: dict containing:
        - match (bool)
        - result ("MATCH" / "NOT MATCH" / "ERROR")
        - similarity_score (float)
        - threshold (float)
        - message (str)
        """
        thresh = custom_threshold if custom_threshold is not None else self.threshold
        claimed_student_id = str(claimed_student_id).strip()

        print(f"\n[VOICE] Selected student: {claimed_student_id}")

        # 1. Validate claimed student profile exists
        registered_data = self.extractor.load_embedding(claimed_student_id)
        if registered_data is None:
            msg = f"Missing voice profile for Student ID '{claimed_student_id}'. Student must record voice sample first."
            print(f"[VOICE] Registered samples found: 0")
            print(f"[VOICE] FINAL RESULT: FAIL ({msg})")
            return {
                "match": False,
                "result": "ERROR",
                "similarity_score": 0.0,
                "threshold": thresh,
                "message": msg
            }

        num_samples = len(registered_data.get("samples", [])) if isinstance(registered_data, dict) else 1
        print(f"[VOICE] Registered samples found: {num_samples}")
        if isinstance(registered_data, dict) and registered_data.get("centroid") is not None:
            print(f"[VOICE] Registered profile shape: {registered_data['centroid'].shape}")

        # 2. Record temporary live voice sample into the TEMP dir (not the student's voice folder)
        import time as _time
        temp_dir = _get_verify_temp_dir()
        temp_sample_name = f"live_verify_{claimed_student_id}_{int(_time.time())}.wav"
        temp_wav_path = os.path.join(temp_dir, temp_sample_name)

        print(f"[VOICE] Recording {duration}s live sample to temp dir: {temp_dir}")

        try:
            import sounddevice as sd
            import wave
            mic_ok, mic_msg = self.recorder.check_microphone()
            if not mic_ok:
                err_msg = f"Microphone unavailable: {mic_msg}"
                print(f"[VOICE] FINAL RESULT: FAIL ({err_msg})")
                return {
                    "match": False,
                    "result": "ERROR",
                    "similarity_score": 0.0,
                    "threshold": thresh,
                    "message": err_msg
                }

            print(f"[VOICE] Recording voice... speak now for {duration} seconds.")
            audio_data = sd.rec(
                int(duration * self.recorder.sample_rate),
                samplerate=self.recorder.sample_rate,
                channels=1,
                dtype='int16'
            )
            sd.wait()
            print(f"[VOICE] Recording complete. Duration: {duration}s, SR: {self.recorder.sample_rate} Hz")

            # Validate signal quality
            import numpy as _np
            signal_ok, rms, signal_msg = self.recorder.validate_signal(audio_data, threshold=0.005)
            print(f"[VOICE] Audio RMS energy: {rms:.5f} — {'OK' if signal_ok else 'SILENT/WEAK'}")
            if not signal_ok:
                err_msg = f"Audio too short or silent. {signal_msg} Please speak clearly and try again."
                print(f"[VOICE] FINAL RESULT: FAIL ({err_msg})")
                return {
                    "match": False,
                    "result": "ERROR",
                    "similarity_score": 0.0,
                    "threshold": thresh,
                    "message": err_msg
                }

            # Write validated audio to temp WAV
            with wave.open(temp_wav_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.recorder.sample_rate)
                wf.writeframes(audio_data.tobytes())

            live_wav_path = temp_wav_path
            rec_ok = True
        except Exception as rec_err:
            err_str = f"Microphone error or recording failure: {str(rec_err)}"
            print(f"[VOICE] FINAL RESULT: FAIL ({err_str})")
            return {
                "match": False,
                "result": "ERROR",
                "similarity_score": 0.0,
                "threshold": thresh,
                "message": err_str
            }

        try:
            print("[VOICE] Processing voice...")
            # 3. Extract embedding from live audio
            live_embedding = self.extractor.extract_speaker_embedding(live_wav_path)
            if live_embedding is None or live_embedding.size == 0:
                raise ValueError("Could not extract live speaker embedding.")

            print(f"[VOICE] Live MFCC extracted — shape: {live_embedding.shape}")

            # 4. Compare embeddings via evaluate_voice_match
            is_match, conf_score, thresh_used, details = self.evaluate_voice_match(
                live_embedding, registered_data, custom_threshold=thresh
            )

            # Check if mismatch was due to dimension error
            if details.get("reason") == "dimension_mismatch":
                err_msg = (
                    f"Voice profile for student '{claimed_student_id}' was enrolled with an older "
                    "extractor version. Please re-register the voice samples."
                )
                print(f"[VOICE] FINAL RESULT: FAIL ({err_msg})")
                return {
                    "match": False,
                    "result": "ERROR",
                    "similarity_score": 0.0,
                    "threshold": thresh_used,
                    "message": err_msg
                }
            
            result_str = "PASS" if is_match else "FAIL"

            print(f"[VOICE] Match confidence: {conf_score:.4f}")
            print(f"[VOICE] Threshold: {thresh_used:.4f}")
            print(f"[VOICE] FINAL RESULT: {result_str}")

            if is_match:
                msg = f"Voice verified successfully. (Match Confidence: {conf_score:.4f})"
            else:
                msg = f"Voice does not match the registered student. (Confidence: {conf_score:.4f}, Required: {thresh_used:.2f})"

            res_label = "MATCH" if is_match else "NOT MATCH"

            return {
                "match": is_match,
                "result": res_label,
                "similarity_score": conf_score,
                "threshold": thresh_used,
                "message": msg
            }

        except Exception as e:
            err_msg = f"Feature extraction failure on live voice audio: {str(e)}"
            print(f"[VOICE] FINAL RESULT: FAIL ({err_msg})")
            return {
                "match": False,
                "result": "ERROR",
                "similarity_score": 0.0,
                "threshold": thresh,
                "message": err_msg
            }
        finally:
            if os.path.exists(live_wav_path):
                try:
                    os.remove(live_wav_path)
                    print(f"[VOICE] Temp verification WAV removed: {live_wav_path}")
                except Exception as del_err:
                    print(f"[VOICE] Warning: Could not delete temp WAV {live_wav_path}: {del_err}")

    def verify_embedding_vectors(self, live_embedding, registered_embedding, custom_threshold=None):
        """
        Directly compares live embedding vector with registered student voice data.
        """
        thresh = custom_threshold if custom_threshold is not None else self.threshold
        is_match, conf_score, thresh_used, details = self.evaluate_voice_match(
            live_embedding, registered_embedding, custom_threshold=thresh
        )
        res_label = "MATCH" if is_match else "NOT MATCH"
        return {
            "match": is_match,
            "result": res_label,
            "similarity_score": conf_score,
            "threshold": thresh_used,
            "message": f"Match Confidence: {conf_score:.4f} (Threshold: {thresh_used:.2f}) -> {res_label}"
        }



