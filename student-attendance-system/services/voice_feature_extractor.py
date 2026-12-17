import os
import numpy as np
import librosa
from scipy.ndimage import median_filter

# Expected dimension of the speaker embedding vector produced by the current extractor.
# 20 MFCC (mean+std+skew=60) + 20 delta1 (mean+std=40) + 20 delta2 (mean+std=40)
# + 7 spectral-contrast (mean+std=14) + 6 F0 stats = 160 raw, trimmed to 150.
EXPECTED_EMBEDDING_DIM = 150

class VoiceFeatureExtractor:
    """
    Voice Feature Extraction module for student speaker recognition.
    Extracts fixed-length normalized speaker embedding vectors from WAV audio files.
    Combines MFCCs, Delta MFCCs, Spectral Centroid, Rolloff, Contrast, and Pitch (F0) statistics.
    Singleton pattern ensures feature processing logic is loaded efficiently.
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(VoiceFeatureExtractor, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, target_sr=16000, n_mfcc=20, embeddings_dir=None):
        if self._initialized:
            return
        
        self.target_sr = target_sr
        self.n_mfcc = n_mfcc
        self.embedding_dim = EXPECTED_EMBEDDING_DIM  # Canonical dimension for this extractor version
        
        if embeddings_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.embeddings_dir = os.path.join(base_dir, 'data', 'voice_embeddings')
        else:
            self.embeddings_dir = embeddings_dir

        os.makedirs(self.embeddings_dir, exist_ok=True)
        self._initialized = True
        print(f"[VOICE FEATURE EXTRACTOR] Initialized model (Target SR: {self.target_sr} Hz, MFCCs: {self.n_mfcc}, Embedding Dim: {self.embedding_dim}).")

    def get_expected_embedding_dim(self):
        """Returns the expected feature vector dimension for this extractor version."""
        return self.embedding_dim

    def load_and_preprocess_audio(self, audio_path, top_db=20):
        """
        Loads WAV file, validates sample rate/format, and trims silence.
        Returns: (y: np.ndarray, sr: int)
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found at: {audio_path}")

        y = None
        sr = self.target_sr

        # Primary load: librosa
        try:
            y, sr = librosa.load(audio_path, sr=self.target_sr, mono=True)
        except Exception as err:
            print(f"[VOICE FEATURE EXTRACTOR WARNING] librosa.load failed on {audio_path}: {err}. Trying wave module fallback...")
            import wave
            try:
                with wave.open(audio_path, 'rb') as wf:
                    sr_in = wf.getframerate()
                    nchannels = wf.getnchannels()
                    sampwidth = wf.getsampwidth()
                    frames = wf.readframes(wf.getnframes())

                    if sampwidth == 2:
                        dtype = np.int16
                    elif sampwidth == 4:
                        dtype = np.int32
                    else:
                        dtype = np.uint8

                    audio_data = np.frombuffer(frames, dtype=dtype).astype(np.float32)
                    if sampwidth == 2:
                        audio_data /= 32768.0
                    elif sampwidth == 4:
                        audio_data /= 2147483648.0

                    if nchannels > 1:
                        audio_data = audio_data[::nchannels]

                    # Simple linear resample if needed
                    if sr_in != self.target_sr and len(audio_data) > 0:
                        new_len = int(len(audio_data) * self.target_sr / sr_in)
                        y = np.interp(np.linspace(0, len(audio_data), new_len, endpoint=False), np.arange(len(audio_data)), audio_data)
                    else:
                        y = audio_data
                    sr = self.target_sr
            except Exception as wave_err:
                raise ValueError(f"Could not load audio file {audio_path}: {wave_err}")

        if y is None or len(y) == 0:
            raise ValueError("Loaded audio signal is empty.")

        # Silence Trimming via multi-level top_db
        try:
            for db in (top_db, 25, 20):
                y_trimmed, _ = librosa.effects.trim(y, top_db=db)
                if len(y_trimmed) >= int(self.target_sr * 0.4):
                    y = y_trimmed
                    break
        except Exception as vad_err:
            print(f"[VAD WARNING] Voice activity detection fallback: {vad_err}")

        return y, sr


    def extract_speaker_embedding(self, audio_path):
        """
        Extracts a discriminative 150-dimensional normalized speaker embedding from an audio file.
        Includes 20 MFCCs (excluding C0 energy bias), Deltas, Delta-Deltas, Spectral Contrast, and Pitch (F0) statistics.
        Returns: 1D L2-normalized numpy array of shape (150,)
        Raises: ValueError if audio is too short (<0.4s) or silent.
        """
        y, sr = self.load_and_preprocess_audio(audio_path)

        # Minimum duration guard: require at least 0.4s of speech
        MIN_DURATION_SECS = 0.4
        actual_duration = len(y) / sr
        if actual_duration < MIN_DURATION_SECS:
            raise ValueError(
                f"Audio too short after silence trimming: {actual_duration:.2f}s "
                f"(minimum required: {MIN_DURATION_SECS:.1f}s). "
                "Please speak clearly for at least 1-2 seconds."
            )

        # RMS energy check to catch near-silent recordings
        rms_energy = float(np.sqrt(np.mean(np.square(y.astype(np.float32)))))
        if rms_energy < 0.003:
            raise ValueError(
                f"Audio signal too weak (RMS={rms_energy:.6f}). "
                "Recording appears silent. Please speak clearly into the microphone."
            )

        print(f"[VOICE FEATURE EXTRACTOR] Processing: {actual_duration:.2f}s, RMS={rms_energy:.5f}")

        # 1. Pre-emphasis filter to boost high-frequency vocal tract resonances
        y_pre = np.append(y[0], y[1:] - 0.97 * y[:-1])

        # 2. Compute 20 MFCCs excluding C0 (energy bias coefficient)
        n_fft = 512
        hop_length = 160
        mfcc_full = librosa.feature.mfcc(y=y_pre, sr=sr, n_mfcc=self.n_mfcc + 1, n_fft=n_fft, hop_length=hop_length)
        mfcc = mfcc_full[1:, :]  # 20 MFCC coefficients

        delta1 = librosa.feature.delta(mfcc)  # 20 coefficients
        delta2 = librosa.feature.delta(mfcc, order=2)  # 20 coefficients

        from scipy.stats import skew
        m_mean = np.mean(mfcc, axis=1)
        m_std = np.std(mfcc, axis=1)
        m_skew = np.nan_to_num(skew(mfcc, axis=1))

        d1_mean = np.mean(delta1, axis=1)
        d1_std = np.std(delta1, axis=1)

        d2_mean = np.mean(delta2, axis=1)
        d2_std = np.std(delta2, axis=1)

        # 3. Spectral Contrast (7 frequency bands)
        try:
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
            cont_mean = np.mean(contrast, axis=1)
            cont_std = np.std(contrast, axis=1)
        except Exception:
            cont_mean = np.zeros(7, dtype=np.float32)
            cont_std = np.zeros(7, dtype=np.float32)

        # 4. Normalized Log-Pitch (F0) Tracking
        try:
            pitches, magnitudes = librosa.piptrack(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
            pitch_vals = pitches[pitches > 60.0]
            if len(pitch_vals) > 0:
                log_p = np.log2(pitch_vals)
                f0_stats = np.array([
                    np.mean(log_p), np.std(log_p), np.median(log_p),
                    np.percentile(log_p, 75), np.percentile(log_p, 25),
                    np.ptp(log_p)
                ], dtype=np.float32)
                p_norm = np.linalg.norm(f0_stats)
                if p_norm > 0:
                    f0_stats /= p_norm
            else:
                f0_stats = np.zeros(6, dtype=np.float32)
        except Exception:
            f0_stats = np.zeros(6, dtype=np.float32)

        def unit_vector(v):
            n = float(np.linalg.norm(v))
            return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)

        # Combine balanced, normalized feature groups into 150D speaker vector
        vector_raw = np.hstack([
            unit_vector(m_mean),     # 20
            unit_vector(m_std),      # 20
            unit_vector(m_skew),     # 20
            unit_vector(d1_mean),    # 20
            unit_vector(d1_std),     # 20
            unit_vector(d2_mean),    # 20
            unit_vector(d2_std),     # 20
            unit_vector(cont_mean),  # 7
            unit_vector(cont_std),   # 7
            f0_stats                 # 6
        ]).astype(np.float32)

        # Pad or trim to exactly 150 features
        target_len = 150
        if len(vector_raw) > target_len:
            vector_raw = vector_raw[:target_len]
        elif len(vector_raw) < target_len:
            vector_raw = np.pad(vector_raw, (0, target_len - len(vector_raw)), mode='constant')

        # Final L2 Normalization (Unit Length Vector)
        norm = np.linalg.norm(vector_raw)
        if norm > 0:
            vector_normalized = (vector_raw / norm).astype(np.float32)
        else:
            vector_normalized = vector_raw.astype(np.float32)

        print(f"[VOICE FEATURE EXTRACTOR] Extracted embedding shape: {vector_normalized.shape}, norm: {np.linalg.norm(vector_normalized):.4f}")
        return vector_normalized

    def save_embedding(self, student_id, embedding, sample_index=None):
        """
        Saves student's embedding array to data/voice_embeddings/<student_id>/
        Returns: filepath (str)
        """
        student_id = str(student_id).strip()
        student_dir = os.path.join(self.embeddings_dir, student_id)
        os.makedirs(student_dir, exist_ok=True)

        if sample_index is not None:
            path = os.path.join(student_dir, f"sample_{sample_index:02d}.npy")
        else:
            path = os.path.join(student_dir, 'speaker_profile.npy')
            # Also save embedding.npy for backward compatibility
            emb_path = os.path.join(student_dir, 'embedding.npy')
            np.save(emb_path, embedding)

        np.save(path, embedding)
        print(f"[VOICE EMBEDDING SAVED] Student: {student_id} -> {path}")
        return path

    def load_embedding(self, student_id):
        """
        Loads saved speaker profile and individual sample embeddings from data/voice_embeddings/<student_id>/
        Returns: dict with 'centroid' (np.ndarray) and 'samples' (list of np.ndarray) or None.
        Returns None if no profile exists or if the stored profile dimension does not match
        the current extractor's expected dimension (stale/mismatched profile).
        """
        student_id = str(student_id).strip()
        student_dir = os.path.join(self.embeddings_dir, student_id)

        profile_path = os.path.join(student_dir, 'speaker_profile.npy')
        emb_path = os.path.join(student_dir, 'embedding.npy')
        target_path = profile_path if os.path.exists(profile_path) else (emb_path if os.path.exists(emb_path) else None)

        if not target_path or not os.path.exists(target_path):
            print(f"[VOICE EMBEDDING ERROR] No speaker profile found for student: {student_id}")
            return None

        try:
            centroid = np.load(target_path)
        except Exception as e:
            print(f"[VOICE EMBEDDING ERROR] Failed to load profile array for {student_id}: {e}")
            return None

        # --- DIMENSION GUARD: Detect stale profiles enrolled with a previous extractor version ---
        if centroid.shape != (self.embedding_dim,):
            print(
                f"[VOICE EMBEDDING STALE] Student '{student_id}' profile shape={centroid.shape} does "
                f"NOT match current extractor dim={self.embedding_dim}. "
                f"Voice samples may exist in data/voices/{student_id}/ — run re-enrollment or "
                f"the fix_stale_embeddings script to rebuild the profile."
            )
            return None  # Treat as missing — do NOT attempt comparison with wrong dimension

        # Load individual per-sample embeddings and validate their dimensions too
        samples = []
        if os.path.exists(student_dir):
            for f in sorted(os.listdir(student_dir)):
                if f.startswith('sample_') and f.endswith('.npy'):
                    sp = os.path.join(student_dir, f)
                    try:
                        s_arr = np.load(sp)
                        if s_arr is not None and s_arr.size > 0:
                            if s_arr.shape == (self.embedding_dim,):
                                samples.append(s_arr)
                            else:
                                print(
                                    f"[VOICE EMBEDDING STALE SAMPLE] Skipping {f} for '{student_id}': "
                                    f"shape={s_arr.shape} != expected ({self.embedding_dim},)"
                                )
                    except Exception:
                        pass

        if not samples:
            samples = [centroid]

        print(
            f"[VOICE EMBEDDING LOADED] Student '{student_id}': centroid shape={centroid.shape}, "
            f"{len(samples)} sample embedding(s) loaded."
        )
        return {
            "centroid": centroid,
            "samples": samples
        }

    def process_student_voices(self, student_id, voices_base_dir=None, min_consistency=0.60):
        """
        Processes multi-sample WAV recordings in data/voices/<student_id>/,
        validates inter-sample consistency (rejects outlier speaker recordings),
        extracts L2-normalized embeddings, computes speaker centroid profile, and saves all sample embeddings.
        
        Returns: (success: bool, msg: str, quality_status: str, embedding_path: str)
        """
        student_id = str(student_id).strip()
        if voices_base_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            voices_base_dir = os.path.join(base_dir, 'data', 'voices')

        student_voice_dir = os.path.join(voices_base_dir, student_id)
        if not os.path.exists(student_voice_dir):
            return False, f"Voice directory for student '{student_id}' does not exist.", "LOW", ""

        wav_files = sorted([os.path.join(student_voice_dir, f) for f in os.listdir(student_voice_dir) if f.startswith('sample_') and f.endswith('.wav')])
        if len(wav_files) < 3:
            return False, f"Minimum 3 valid voice samples required for speaker profile (found {len(wav_files)}).", "LOW", ""

        sample_embeddings = []
        valid_files = []
        for idx, wav_path in enumerate(wav_files, start=1):
            try:
                emb = self.extract_speaker_embedding(wav_path)
                sample_embeddings.append(emb)
                valid_files.append(os.path.basename(wav_path))
                # Save individual sample embedding
                self.save_embedding(student_id, emb, sample_index=idx)
            except Exception as e:
                print(f"[EXTRACT ERROR] Failed to process {wav_path}: {e}")

        if len(sample_embeddings) < 3:
            return False, "Failed to extract valid features from recordings.", "LOW", ""

        # Step 1: Provisional Centroid Calculation
        provisional_centroid = np.mean(sample_embeddings, axis=0)
        p_norm = np.linalg.norm(provisional_centroid)
        if p_norm > 0:
            provisional_centroid /= p_norm

        # Step 2: Consistency check against centroid
        consistent_embeddings = []
        inconsistent_samples = []

        for idx, emb in enumerate(sample_embeddings):
            sim = float(np.dot(emb, provisional_centroid))
            if sim >= min_consistency:
                consistent_embeddings.append(emb)
            else:
                inconsistent_samples.append((valid_files[idx], sim))

        if inconsistent_samples:
            inc_names = ", ".join([f"{name} (sim: {score:.2f})" for name, score in inconsistent_samples])
            print(f"[SPEAKER PROFILE WARNING] Inconsistent voice samples detected and pruned: {inc_names}")

        if len(consistent_embeddings) < 3:
            msg = "Voice registration failed: Voice samples are not consistent with each other. Please re-record in a quiet environment."
            print(f"[SPEAKER PROFILE REJECT] {msg}")
            return False, msg, "LOW", ""

        # Step 3: Compute Final Speaker Profile Vector (Normalized Centroid)
        final_centroid = np.mean(consistent_embeddings, axis=0)
        fn_norm = np.linalg.norm(final_centroid)
        if fn_norm > 0:
            final_embedding = (final_centroid / fn_norm).astype(np.float32)
        else:
            final_embedding = final_centroid.astype(np.float32)

        # Calculate average internal consistency score
        similarities = [float(np.dot(emb, final_embedding)) for emb in consistent_embeddings]
        avg_quality_score = float(np.mean(similarities))
        quality_status = "EXCELLENT" if avg_quality_score >= 0.85 else ("GOOD" if avg_quality_score >= 0.75 else "FAIR")

        emb_path = self.save_embedding(student_id, final_embedding)
        msg = f"Speaker profile created successfully! Quality: {quality_status} (Avg Consistency: {avg_quality_score:.3f})"
        print(f"[SPEAKER PROFILE SUCCESS] Student {student_id} -> {msg}")
        return True, msg, quality_status, emb_path

