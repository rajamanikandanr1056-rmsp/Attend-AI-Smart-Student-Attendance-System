import os
import wave
import time
import numpy as np
import sounddevice as sd
from database.db_manager import DatabaseManager

class VoiceRecorder:
    """
    Voice Registration module for student attendance system.
    Handles recording audio from microphone, signal validation,
    storing sample.wav files, and updating database association.
    """
    def __init__(self, data_dir=None, db_manager=None, sample_rate=16000, channels=1):
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data_dir = os.path.join(base_dir, 'data', 'voices')
        else:
            self.data_dir = data_dir

        self.db = db_manager if db_manager else DatabaseManager()
        self.sample_rate = sample_rate
        self.channels = channels
        os.makedirs(self.data_dir, exist_ok=True)

    def check_microphone(self):
        """
        Checks if a working input audio device (microphone) is available.
        Returns: (available: bool, message: str)
        """
        try:
            devices = sd.query_devices()
            input_devices = [d for d in devices if d.get('max_input_channels', 0) > 0]
            if not input_devices:
                return False, "No audio input devices (microphone) detected on this system."
            return True, f"Microphone available ({len(input_devices)} input device(s) found)."
        except Exception as e:
            return False, f"Microphone access error: {str(e)}"

    def validate_student_exists(self, student_id):
        """
        Validates whether the student ID exists in the database.
        Returns: (exists: bool, student_record: dict or None, message: str)
        """
        student_id = str(student_id).strip() if student_id else ""
        if not student_id:
            return False, None, "Student ID cannot be empty."

        student = self.db.get_student_by_id(student_id)
        if not student:
            return False, None, f"Student ID '{student_id}' does not exist in database. Register student face first."

        return True, student, "Student exists."

    def validate_signal(self, audio_data, threshold=0.01):
        """
        Validates audio signal strength using Root Mean Square (RMS) energy calculation.
        Returns: (valid: bool, rms_energy: float, message: str)
        """
        if audio_data is None or len(audio_data) == 0:
            return False, 0.0, "Audio data buffer is empty."

        # Convert to float32 if needed and calculate RMS amplitude
        samples = audio_data.astype(np.float32)
        rms = np.sqrt(np.mean(np.square(samples)))

        if rms < threshold:
            return False, float(rms), f"Audio signal too low (RMS: {rms:.4f} < {threshold}). Silence or muted mic detected."

        return True, float(rms), f"Audio signal valid (RMS: {rms:.4f})."

    def record_voice(self, student_id, duration=5, sample_name=None, rms_threshold=0.01):
        """
        Records voice from microphone for student_id for 'duration' seconds.
        Saves WAV file in data/voices/<student_id>/ and updates database.
        
        Returns: (success: bool, filepath: str, message: str)
        """
        student_id = str(student_id).strip()
        
        # 1. Validate student exists
        exists, student, err_msg = self.validate_student_exists(student_id)
        if not exists:
            print(f"[VOICE REG ERROR] {err_msg}")
            return False, "", err_msg

        # 2. Validate microphone availability
        mic_ok, mic_msg = self.check_microphone()
        if not mic_ok:
            print(f"[VOICE REG ERROR] {mic_msg}")
            return False, "", mic_msg

        # 3. Create target folder data/voices/<student_id>/
        student_voice_folder = os.path.join(self.data_dir, student_id)
        os.makedirs(student_voice_folder, exist_ok=True)

        # 4. Generate filename (allows multiple samples if useful, defaults to sample.wav)
        if sample_name:
            filename = sample_name if sample_name.endswith('.wav') else f"{sample_name}.wav"
        else:
            existing_files = [f for f in os.listdir(student_voice_folder) if f.endswith('.wav')]
            if not existing_files:
                filename = "sample.wav"
            else:
                filename = f"sample_{len(existing_files) + 1}.wav"

        file_path = os.path.join(student_voice_folder, filename)

        print(f"\n[VOICE REG] Preparing to record for Student: {student['name']} ({student_id})")
        print(f"[VOICE REG] Speak clearly into mic for {duration} seconds...")

        try:
            # 5. Record audio using sounddevice synchronously
            audio_data = sd.rec(
                int(duration * self.sample_rate),
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype='int16'
            )
            sd.wait()  # Wait until recording completes

            # 6. Validate signal
            signal_ok, rms, signal_msg = self.validate_signal(audio_data, threshold=rms_threshold)
            if not signal_ok:
                print(f"[VOICE REG ERROR] Signal validation failed: {signal_msg}")
                return False, "", f"Recording failed: {signal_msg}"

            # 7. Write to WAV file format (16-bit PCM WAV)
            with wave.open(file_path, 'wb') as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(2)  # 16-bit = 2 bytes
                wf.setframerate(self.sample_rate)
                wf.writeframes(audio_data.tobytes())

            print(f"[VOICE REG SUCCESS] Recorded {duration}s voice saved to: {file_path}")

            # 8. Update voice data path in database
            db_ok, db_msg = self.db.update_voice_path(student_id, student_voice_folder)
            if not db_ok:
                print(f"[VOICE REG DB WARNING] {db_msg}")

            return True, file_path, f"Voice sample successfully recorded and stored! (RMS: {rms:.4f})"

        except Exception as e:
            err_str = f"Microphone error or recording failure: {str(e)}"
            print(f"[VOICE REG ERROR] {err_str}")
            return False, "", err_str

