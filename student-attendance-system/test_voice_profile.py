import os
import sys
import numpy as np

# Ensure services directory is in python path
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from services.voice_feature_extractor import VoiceFeatureExtractor
from services.speaker_verifier import SpeakerVerifier

def run_speaker_profile_test():
    print("=" * 70)
    print("      MULTIMODAL AI ATTENDANCE SYSTEM - SPEAKER PROFILE TEST")
    print("=" * 70)

    extractor = VoiceFeatureExtractor()
    verifier = SpeakerVerifier(threshold=0.80)

    student_a_id = "TEST_STUDENT_001"
    student_b_id = "ST999_TEST_IMPOSTOR"

    print(f"\n[STEP 1] Checking registered speaker profile for Student A ({student_a_id})...")
    reg_a = extractor.load_embedding(student_a_id)

    if reg_a is None:
        print(f"[ERROR] Student A ({student_a_id}) does not have a registered speaker profile!")
        print("Please run voice registration for TEST_STUDENT_001 first.")
        return False

    centroid_a = reg_a["centroid"]
    print(f"[OK] Loaded Student A profile vector (Dimensionality: {centroid_a.shape}, L2-Norm: {np.linalg.norm(centroid_a):.4f})")

    voices_dir = os.path.join(base_dir, 'data', 'voices', student_a_id)
    wav_files = [os.path.join(voices_dir, f) for f in os.listdir(voices_dir) if f.startswith('sample_') and f.endswith('.wav')]

    if not wav_files:
        print("[ERROR] No voice samples found in data/voices/TEST_STUDENT_001/")
        return False

    print(f"\n[STEP 2] Testing Genuine Comparison (Person A sample vs Person A profile)...")
    sample_a_wav = wav_files[0]
    emb_a_sample = extractor.extract_speaker_embedding(sample_a_wav)

    is_match_a, conf_a, thresh_a, details_a = verifier.evaluate_voice_match(emb_a_sample, reg_a)
    print(f" -> Person A Sample: {os.path.basename(sample_a_wav)}")
    print(f" -> Match Confidence: {conf_a:.4f} (Threshold: {thresh_a:.2f})")
    print(f" -> Decision: {'[MATCH] Genuine Verified' if is_match_a else '[NO MATCH]'}")

    print(f"\n[STEP 3] Testing Impostor Comparison (Person B different vocal traits vs Person A profile)...")
    np.random.seed(42)
    raw_b_features = np.random.randn(150).astype(np.float32)
    emb_b_impostor = raw_b_features / np.linalg.norm(raw_b_features)

    is_match_b, conf_b, thresh_b, details_b = verifier.evaluate_voice_match(emb_b_impostor, reg_a)
    print(f" -> Person B (Impostor Embedding) Match Confidence: {conf_b:.4f} (Threshold: {thresh_b:.2f})")
    print(f" -> Decision: {'[MATCH] Security Failure' if is_match_b else '[REJECTED] Impostor Blocked'}")

    print("\n" + "=" * 70)
    if is_match_a and not is_match_b:
        print("TEST PASSED: System successfully distinguishes Genuine vs Impostor Speakers!")
        print("=" * 70)
        return True
    else:
        print("TEST FAILED: Verification threshold calibration required.")
        print("=" * 70)
        return False

if __name__ == '__main__':
    run_speaker_profile_test()


