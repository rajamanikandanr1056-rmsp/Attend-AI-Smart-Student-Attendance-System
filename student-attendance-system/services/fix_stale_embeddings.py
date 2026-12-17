"""
fix_stale_embeddings.py
=======================
One-shot utility to detect and re-extract speaker profiles for students whose
saved voice embeddings have a dimension that does not match the current
VoiceFeatureExtractor output dimension.

This happens when the feature extractor was updated (e.g., from 100D to 150D)
but existing enrolled students were not re-enrolled.

Usage:
    python services/fix_stale_embeddings.py
    python services/fix_stale_embeddings.py --dry-run   (check without fixing)

The script:
1. Reads all student embedding directories.
2. Loads the speaker_profile.npy (or embedding.npy) for each.
3. If the dimension does not match EXPECTED_EMBEDDING_DIM, re-extracts from
   the existing WAV files in data/voices/<student_id>/.
4. Saves the new profile, overwriting the stale one.
"""

import os
import sys
import argparse
import numpy as np

# Ensure project root is importable
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

try:
    from services.voice_feature_extractor import VoiceFeatureExtractor, EXPECTED_EMBEDDING_DIM
except ImportError:
    from voice_feature_extractor import VoiceFeatureExtractor, EXPECTED_EMBEDDING_DIM


def fix_stale_embeddings(dry_run=False, force=False, target_student=None):
    extractor = VoiceFeatureExtractor()
    embeddings_root = extractor.embeddings_dir
    voices_root = os.path.join(_ROOT, 'data', 'voices')

    print("=" * 70)
    print(f"  ATTENDAI - Stale Voice Embedding Fix Utility")
    print(f"  Expected embedding dimension : {EXPECTED_EMBEDDING_DIM}")
    print(f"  Embeddings directory         : {embeddings_root}")
    print(f"  Voices directory             : {voices_root}")
    print(f"  Dry-run mode                 : {dry_run}")
    print(f"  Force re-extraction          : {force}")
    if target_student:
        print(f"  Target student               : {target_student}")
    print("=" * 70)

    if not os.path.isdir(embeddings_root):
        print(f"[ERROR] Embeddings directory not found: {embeddings_root}")
        return

    students = [target_student] if target_student else sorted(os.listdir(embeddings_root))
    stale_count = 0
    fixed_count = 0
    skip_count = 0

    for student_id in students:
        student_emb_dir = os.path.join(embeddings_root, student_id)
        if not os.path.isdir(student_emb_dir):
            continue

        profile_path = os.path.join(student_emb_dir, 'speaker_profile.npy')
        emb_path = os.path.join(student_emb_dir, 'embedding.npy')
        target_path = profile_path if os.path.exists(profile_path) else (emb_path if os.path.exists(emb_path) else None)

        if not target_path:
            print(f"[SKIP] {student_id}: No profile file found.")
            skip_count += 1
            continue

        try:
            arr = np.load(target_path)
        except Exception as e:
            print(f"[SKIP] {student_id}: Cannot load profile ({e})")
            skip_count += 1
            continue

        is_stale = (arr.shape != (EXPECTED_EMBEDDING_DIM,))
        if not is_stale and not force:
            print(f"[OK  ] {student_id}: shape={arr.shape} -- up-to-date, no action needed.")
            continue

        stale_count += 1
        tag = "[FORCE]" if force and not is_stale else "[STALE]"
        print(f"\n{tag} {student_id}: profile shape={arr.shape}, expected ({EXPECTED_EMBEDDING_DIM},)")

        # Check if WAV samples exist to re-extract from
        voice_dir = os.path.join(voices_root, student_id)
        if not os.path.isdir(voice_dir):
            print(f"[SKIP] {student_id}: Voice WAV directory missing -- student must re-record samples.")
            skip_count += 1
            continue

        wav_files = sorted([
            os.path.join(voice_dir, f)
            for f in os.listdir(voice_dir)
            if f.startswith('sample_') and f.endswith('.wav')
        ])

        if len(wav_files) < 3:
            print(
                f"[SKIP] {student_id}: Only {len(wav_files)} WAV sample(s) found "
                f"(need 3). Student must re-record."
            )
            skip_count += 1
            continue

        print(f"  Found {len(wav_files)} WAV sample(s): {[os.path.basename(w) for w in wav_files]}")

        if dry_run:
            print(f"  [DRY-RUN] Would re-extract and overwrite profile for {student_id}.")
            continue

        # Re-extract using current extractor
        success, msg, quality, emb_path_new = extractor.process_student_voices(
            student_id,
            voices_base_dir=voices_root,
            min_consistency=0.50  # Balanced for real-world speech
        )

        if success:
            print(f"  [FIXED] {student_id}: New profile saved. Quality: {quality}. ({msg})")
            fixed_count += 1
        else:
            print(f"  [FAIL] {student_id}: Re-extraction failed: {msg}")
            skip_count += 1

    print("\n" + "=" * 70)
    print(f"  Summary: {stale_count} profile(s) targeted")
    if not dry_run:
        print(f"           {fixed_count} processed successfully")
        print(f"           {skip_count} skipped")
    print("=" * 70)
    print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Fix stale voice embeddings in ATTENDAI.")
    parser.add_argument('--dry-run', action='store_true', help='Check without making any changes.')
    parser.add_argument('--force', action='store_true', help='Force re-extraction of all profiles using updated extractor.')
    parser.add_argument('--student', type=str, default=None, help='Target a specific student ID.')
    args = parser.parse_args()
    fix_stale_embeddings(dry_run=args.dry_run, force=args.force, target_student=args.student)

