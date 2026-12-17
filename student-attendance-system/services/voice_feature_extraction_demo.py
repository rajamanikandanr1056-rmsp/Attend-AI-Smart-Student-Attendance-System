import os
import sys
import numpy as np

# Ensure relative imports resolve cleanly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'services')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'database')))

try:
    from services.voice_feature_extractor import VoiceFeatureExtractor
except ImportError:
    from voice_feature_extractor import VoiceFeatureExtractor

def test_feature_extraction():
    print("=" * 65)
    print("  VOICE FEATURE EXTRACTION & EMBEDDING PIPELINE TEST  ")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    voices_dir = os.path.join(base_dir, 'data', 'voices')

    # Step 1: Initialize Extractor (Tests model load once behavior)
    print("\n[STEP 1] Initializing VoiceFeatureExtractor Instance...")
    extractor1 = VoiceFeatureExtractor()
    extractor2 = VoiceFeatureExtractor()
    print(f" -> Singleton Check: Same instance? {extractor1 is extractor2}")

    # Step 2: Locate recorded voice sample
    print("\n[STEP 2] Locating Registered Voice Samples...")
    if not os.path.exists(voices_dir):
        print(f"[ERROR] Directory '{voices_dir}' does not exist. Run voice registration first.")
        sys.exit(1)

    student_ids = [d for d in os.listdir(voices_dir) if os.path.isdir(os.path.join(voices_dir, d))]
    if not student_ids:
        print("[ERROR] No registered student voice folders found in data/voices/.")
        print("Tip: Run `python services/voice_registration_demo.py` first to record audio.")
        sys.exit(1)

    target_student_id = student_ids[0]
    student_voice_dir = os.path.join(voices_dir, target_student_id)
    wav_files = [f for f in os.listdir(student_voice_dir) if f.endswith('.wav')]

    if not wav_files:
        print(f"[ERROR] No WAV files found in '{student_voice_dir}'.")
        sys.exit(1)

    test_wav_path = os.path.join(student_voice_dir, wav_files[0])
    print(f" -> Target Student ID : {target_student_id}")
    print(f" -> Target Audio File : {test_wav_path}")

    # Step 3: Extract Embedding
    print("\n[STEP 3] Extracting Speaker Embedding Vector...")
    embedding = extractor1.extract_speaker_embedding(test_wav_path)
    print(f" -> Raw Extracted Embedding Shape: {embedding.shape}")
    print(f" -> Data Type                     : {embedding.dtype}")
    print(f" -> L2 Vector Norm                : {np.linalg.norm(embedding):.4f}")

    # Step 4: Save Embedding
    print("\n[STEP 4] Saving Speaker Embedding Profile...")
    saved_path = extractor1.save_embedding(target_student_id, embedding)

    # Step 5: Reload Embedding & Verify
    print("\n[STEP 5] Loading Saved Embedding Profile for Verification...")
    loaded_embedding = extractor1.load_embedding(target_student_id)

    print("\n" + "=" * 65)
    print("  VERIFICATION RESULTS  ")
    print("=" * 65)
    print(f" Saved Filepath  : {saved_path}")
    print(f" Loaded Shape    : {loaded_embedding.shape}")
    print(f" Loaded Data Type: {loaded_embedding.dtype}")
    print(f" Values Match?   : {np.allclose(embedding, loaded_embedding)}")
    print(f" Sample Vector (First 5 values): {loaded_embedding[:5]}")
    print("=" * 65)

if __name__ == '__main__':
    test_feature_extraction()

