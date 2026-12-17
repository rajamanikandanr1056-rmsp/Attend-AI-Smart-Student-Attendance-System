"""
AttendAI - Critical Voice Verification Test Suite (test_voice_verification.py)

Tests:
1. Person A 3-sample registration and speaker profile creation.
2. Genuine speaker verification (Person A live sample vs Person A profile) -> Expected: MATCH.
3. Impostor speaker verification (Person B live sample vs Person A profile) -> Expected: NOT MATCH.
"""

import os
import sys
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)
sys.path.append(os.path.join(base_dir, 'services'))

from services.voice_feature_extractor import VoiceFeatureExtractor
from services.speaker_verifier import SpeakerVerifier, VOICE_VERIFICATION_THRESHOLD

def run_critical_voice_verification_test():
    print("=" * 75)
    print("        AttendAI - CRITICAL SPEAKER VERIFICATION SUITE")
    print("=" * 75)

    extractor = VoiceFeatureExtractor()
    verifier = SpeakerVerifier(threshold=0.80)

    student_a_id = "TEST_STUDENT_A"
    student_b_id = "TEST_STUDENT_B_IMPOSTOR"

    # Directory setup for synthetic test samples
    voices_a_dir = os.path.join(base_dir, 'data', 'voices', student_a_id)
    voices_b_dir = os.path.join(base_dir, 'data', 'voices', student_b_id)
    os.makedirs(voices_a_dir, exist_ok=True)
    os.makedirs(voices_b_dir, exist_ok=True)

    sample_rate = 16000
    duration = 3.0

    print("\n[STEP 1] Generating 3 Voice Samples for Person A (Male Vocal Traits)...")
    def synthesize_speech(f0, f1, f2, f3, dur=3.0, sr=16000):
        t_arr = np.linspace(0, dur, int(sr * dur), endpoint=False)
        pitch_contour = f0 * (1 + 0.04 * np.sin(2 * np.pi * 5 * t_arr))
        phase = 2 * np.pi * np.cumsum(pitch_contour) / sr
        glottal = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
        f1_res = np.sin(2 * np.pi * f1 * t_arr) * np.exp(-t_arr % (1.0 / pitch_contour) * 200)
        f2_res = np.sin(2 * np.pi * f2 * t_arr) * np.exp(-t_arr % (1.0 / pitch_contour) * 400)
        f3_res = np.sin(2 * np.pi * f3 * t_arr) * np.exp(-t_arr % (1.0 / pitch_contour) * 600)
        speech = glottal + 0.8 * f1_res + 0.5 * f2_res + 0.3 * f3_res
        speech = speech / (np.max(np.abs(speech)) + 1e-6)
        return speech.astype(np.float32)

    import scipy.io.wavfile as wavfile
    for i in range(1, 4):
        signal_a = synthesize_speech(f0=120.0 + i, f1=500.0 + i*5, f2=1500.0, f3=2500.0)
        scaled_a = np.int16(signal_a * 32767)
        sample_path = os.path.join(voices_a_dir, f"sample_{i:02d}.wav")
        wavfile.write(sample_path, sample_rate, scaled_a)
        print(f" -> Generated Sample {i}/3 for Person A: {os.path.basename(sample_path)}")

    print("\n[STEP 2] Creating Speaker Profile for Person A...")
    success, msg, quality, prof_path = extractor.process_student_voices(student_a_id, min_consistency=0.50)
    print(f" -> Result: {msg}")
    assert success, f"Profile creation failed: {msg}"

    reg_data_a = extractor.load_embedding(student_a_id)
    assert reg_data_a is not None, "Failed to load saved speaker profile!"
    print(f" -> Loaded Person A Profile (Samples: {len(reg_data_a['samples'])}, Centroid Dims: {reg_data_a['centroid'].shape})")

    print("\n[STEP 3] Testing Genuine Speaker Verification (Person A vs Person A Profile)...")
    live_signal_a = synthesize_speech(f0=121.5, f1=505.0, f2=1502.0, f3=2501.0)
    live_wav_a = os.path.join(voices_a_dir, "live_sample_genuine.wav")
    wavfile.write(live_wav_a, sample_rate, np.int16(live_signal_a * 32767))

    emb_live_a = extractor.extract_speaker_embedding(live_wav_a)
    is_match_a, conf_a, thresh_a, details_a = verifier.evaluate_voice_match(emb_live_a, reg_data_a)

    print(f" -> Match Confidence (Person A Live vs Profile A): {conf_a:.4f} (Threshold: {thresh_a:.2f})")
    print(f" -> Decision: {'[MATCH] Genuine Speaker Verified [OK]' if is_match_a else '[NOT MATCH] Failed Genuine Test [FAIL]'}")

    print("\n[STEP 4] Testing Impostor Female Speaker Rejection (Person B vs Person A Profile)...")
    live_signal_b = synthesize_speech(f0=210.0, f1=850.0, f2=2100.0, f3=3200.0)
    live_wav_b = os.path.join(voices_b_dir, "live_sample_impostor_b.wav")
    wavfile.write(live_wav_b, sample_rate, np.int16(live_signal_b * 32767))

    emb_live_b = extractor.extract_speaker_embedding(live_wav_b)
    is_match_b, conf_b, thresh_b, details_b = verifier.evaluate_voice_match(emb_live_b, reg_data_a)

    print(f" -> Match Confidence (Person B Female vs Profile A): {conf_b:.4f} (Threshold: {thresh_b:.2f})")
    print(f" -> Decision: {'[NOT MATCH] Impostor Rejected Successfully [OK]' if not is_match_b else '[SECURITY FAILURE] Impostor Accepted [FAIL]'}")

    print("\n[STEP 5] Testing Impostor Male Speaker Rejection (Person C vs Person A Profile)...")
    live_signal_c = synthesize_speech(f0=95.0, f1=380.0, f2=1150.0, f3=2150.0)
    live_wav_c = os.path.join(voices_b_dir, "live_sample_impostor_c.wav")
    wavfile.write(live_wav_c, sample_rate, np.int16(live_signal_c * 32767))

    emb_live_c = extractor.extract_speaker_embedding(live_wav_c)
    is_match_c, conf_c, thresh_c, details_c = verifier.evaluate_voice_match(emb_live_c, reg_data_a)

    print(f" -> Match Confidence (Person C Male vs Profile A): {conf_c:.4f} (Threshold: {thresh_c:.2f})")
    print(f" -> Decision: {'[NOT MATCH] Impostor Rejected Successfully [OK]' if not is_match_c else '[SECURITY FAILURE] Impostor Accepted [FAIL]'}")

    # Cleanup temporary test files
    for p in (live_wav_a, live_wav_b, live_wav_c):
        if os.path.exists(p):
            try: os.remove(p)
            except: pass

    print("\n" + "=" * 75)
    if is_match_a and not is_match_b and not is_match_c:
        print("RESULT: ALL VOICE VERIFICATION TESTS PASSED SUCCESSFULLY! [PASS]")
        print("System correctly accepts Genuine Speakers and rejects Impostors.")
        print("=" * 75)
        return True
    else:
        print("RESULT: VOICE VERIFICATION TEST FAILED! [FAIL]")
        print(f"Genuine Match: {is_match_a}, Impostor Female Rejection: {not is_match_b}, Impostor Male Rejection: {not is_match_c}")
        print("=" * 75)
        return False



if __name__ == '__main__':
    success = run_critical_voice_verification_test()
    sys.exit(0 if success else 1)

