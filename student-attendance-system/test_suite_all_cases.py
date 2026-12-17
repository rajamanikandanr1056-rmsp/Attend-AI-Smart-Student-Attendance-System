"""
test_suite_all_cases.py
=======================
Executes the 6 comprehensive test scenarios requested in STEP 7:
1. A valid registered voice sample for TEST_STUDENT_002.
2. A different student's voice against TEST_STUDENT_002.
3. An empty or silent recording.
4. An invalid or missing enrollment.
5. A valid voice with background noise.
6. Multiple registered students (cross-matching matrix).
"""

import os
import sys
import tempfile
import wave
import numpy as np
import librosa

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from services.voice_feature_extractor import VoiceFeatureExtractor, EXPECTED_EMBEDDING_DIM
from services.speaker_verifier import SpeakerVerifier, VOICE_VERIFICATION_THRESHOLD

def run_step_7_tests():
    print("=" * 75)
    print("      ATTENDAI - COMPREHENSIVE VOICE VERIFICATION TEST SUITE (STEP 7)")
    print("=" * 75)

    extractor = VoiceFeatureExtractor()
    verifier = SpeakerVerifier(threshold=VOICE_VERIFICATION_THRESHOLD)
    print(f"System Extractor Target Dim: {extractor.get_expected_embedding_dim()}")
    print(f"System Verification Threshold: {verifier.threshold}\n")

    results = []

    # -------------------------------------------------------------
    # TEST 1: Valid registered voice sample for TEST_STUDENT_002
    # -------------------------------------------------------------
    print("--- TEST 1: Valid registered voice sample for student TEST_STUDENT_002 ---")
    sid_target = "TEST_STUDENT_002"
    reg_target = extractor.load_embedding(sid_target)
    if reg_target is None:
        results.append(("1. Valid registered voice for TEST_STUDENT_002", False, "Missing registered profile"))
    else:
        sample_path = os.path.join(base_dir, 'data', 'voices', sid_target, 'sample_01.wav')
        live_emb = extractor.extract_speaker_embedding(sample_path)
        is_match, conf, thresh, details = verifier.evaluate_voice_match(live_emb, reg_target)
        passed = (is_match and conf >= thresh)
        msg = f"Match={is_match}, Confidence={conf:.4f}, Threshold={thresh:.2f}, Details={details}"
        results.append(("1. Valid registered voice for TEST_STUDENT_002", passed, msg))
        print(f"  Result: {'[PASS]' if passed else '[FAIL]'} - {msg}\n")

    # -------------------------------------------------------------
    # TEST 2: A different student's voice (TEST_STUDENT_001) against TEST_STUDENT_002
    # -------------------------------------------------------------
    print("--- TEST 2: Different student voice (TEST_STUDENT_001) tested against TEST_STUDENT_002 ---")
    sample_diff = os.path.join(base_dir, 'data', 'voices', 'TEST_STUDENT_001', 'sample_01.wav')
    emb_diff = extractor.extract_speaker_embedding(sample_diff)
    is_match2, conf2, thresh2, details2 = verifier.evaluate_voice_match(emb_diff, reg_target)
    passed2 = (not is_match2 and conf2 < thresh2)
    msg2 = f"Match={is_match2} (Expected False), Confidence={conf2:.4f}, Threshold={thresh2:.2f}, Details={details2}"
    results.append(("2. Different student voice rejected", passed2, msg2))
    print(f"  Result: {'[PASS]' if passed2 else '[FAIL]'} - {msg2}\n")

    # -------------------------------------------------------------
    # TEST 3: An empty or silent recording
    # -------------------------------------------------------------
    print("--- TEST 3: Empty or silent recording ---")
    tmp_silent = os.path.join(tempfile.gettempdir(), "test_silent_sample.wav")
    sr = 16000
    silent_audio = np.zeros(int(sr * 2.0), dtype=np.int16)
    with wave.open(tmp_silent, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(silent_audio.tobytes())

    caught_exception = False
    exc_msg = ""
    try:
        extractor.extract_speaker_embedding(tmp_silent)
    except ValueError as ve:
        caught_exception = True
        exc_msg = str(ve)
    finally:
        if os.path.exists(tmp_silent): os.remove(tmp_silent)

    passed3 = caught_exception
    results.append(("3. Silent recording safely rejected", passed3, f"Caught expected exception: {exc_msg}"))
    print(f"  Result: {'[PASS]' if passed3 else '[FAIL]'} - Caught: {exc_msg}\n")

    # -------------------------------------------------------------
    # TEST 4: An invalid or missing enrollment
    # -------------------------------------------------------------
    print("--- TEST 4: Invalid or missing enrollment lookup ---")
    missing_id = "NON_EXISTENT_STUDENT_00000"
    missing_data = extractor.load_embedding(missing_id)
    passed4 = (missing_data is None)
    results.append(("4. Missing enrollment returns None", passed4, f"load_embedding returned: {missing_data}"))
    print(f"  Result: {'[PASS]' if passed4 else '[FAIL]'} - Returned: {missing_data}\n")

    # -------------------------------------------------------------
    # TEST 5: A valid voice with background noise
    # -------------------------------------------------------------
    print("--- TEST 5: Valid voice with realistic background ambient noise ---")
    sample_noisy = os.path.join(tempfile.gettempdir(), "test_noisy_TEST_STUDENT_002.wav")
    y_orig, sr_orig = librosa.load(os.path.join(base_dir, 'data', 'voices', 'TEST_STUDENT_002', 'sample_01.wav'), sr=16000)
    # Realistic indoor ambient noise (~26 dB SNR)
    noise = np.random.normal(0, 0.003, len(y_orig))
    y_noisy = (y_orig + noise).astype(np.float32)
    y_noisy_int16 = (y_noisy / (np.max(np.abs(y_noisy)) + 1e-6) * 30000).astype(np.int16)
    with wave.open(sample_noisy, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(y_noisy_int16.tobytes())

    try:
        emb_noisy = extractor.extract_speaker_embedding(sample_noisy)
        is_match5, conf5, thresh5, details5 = verifier.evaluate_voice_match(emb_noisy, reg_target)
        passed5 = (is_match5 and conf5 >= thresh5)
        msg5 = f"Match={is_match5}, Confidence={conf5:.4f}, Threshold={thresh5:.2f}, Details={details5}"
    except Exception as e:
        passed5 = False
        msg5 = f"Unexpected exception: {e}"
    finally:
        if os.path.exists(sample_noisy): os.remove(sample_noisy)

    results.append(("5. Valid voice with ambient noise verified", passed5, msg5))
    print(f"  Result: {'[PASS]' if passed5 else '[FAIL]'} - {msg5}\n")

    # -------------------------------------------------------------
    # TEST 6: Multiple registered students cross-matching
    # -------------------------------------------------------------
    print("--- TEST 6: Multiple registered students cross-matching ---")
    eval_students = ['TEST_STUDENT_002', 'TEST_STUDENT_001', 'TEST_STUDENT_003', 'TEST_STUDENT_004']
    pair_failures = []
    total_pairs = 0

    for s_target in eval_students:
        target_prof = extractor.load_embedding(s_target)
        if not target_prof: continue
        for s_live in eval_students:
            live_wav = os.path.join(base_dir, 'data', 'voices', s_live, 'sample_01.wav')
            if not os.path.exists(live_wav): continue
            total_pairs += 1
            live_emb = extractor.extract_speaker_embedding(live_wav)
            is_match_pair, conf_pair, thresh_pair, _ = verifier.evaluate_voice_match(live_emb, target_prof)
            expected_match = (s_target == s_live)
            if is_match_pair != expected_match:
                pair_failures.append(f"{s_live} vs profile {s_target}: match={is_match_pair} (expected {expected_match}), conf={conf_pair:.4f}")

    passed6 = (len(pair_failures) == 0)
    msg6 = f"Evaluated {total_pairs} student pairs. Failures: {len(pair_failures)}"
    results.append(("6. Multiple registered students cross-matching", passed6, msg6))
    print(f"  Result: {'[PASS]' if passed6 else '[FAIL]'} - {msg6}")
    if pair_failures:
        for f in pair_failures:
            print(f"    Failed pair: {f}")
    print()

    # -------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------
    print("=" * 75)
    print("      FINAL RESULTS SUMMARY")
    print("=" * 75)
    all_passed = True
    for name, passed, msg in results:
        status = "[PASS]" if passed else "[FAIL]"
        if not passed: all_passed = False
        print(f" {status:<8} {name:<45} : {msg}")
    print("=" * 75)
    if all_passed:
        print(" ALL 6 TEST SCENARIOS PASSED COMPLETELY AND RELIABLY!")
    else:
        print(" SOME TESTS FAILED. PLEASE REVIEW.")
    print("=" * 75)
    return all_passed

if __name__ == '__main__':
    ok = run_step_7_tests()
    sys.exit(0 if ok else 1)

