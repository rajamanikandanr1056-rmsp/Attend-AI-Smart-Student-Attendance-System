"""
test_voice_extended.py
======================
Extended voice verification test suite for ATTENDAI.
Tests stale dimension detection, silence rejection, short audio rejection,
noisy audio, multiple registered students, and dimension guard.

Run from project root:
    python test_voice_extended.py
"""

import os
import sys
import wave
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)

from services.voice_feature_extractor import VoiceFeatureExtractor, EXPECTED_EMBEDDING_DIM
from services.speaker_verifier import SpeakerVerifier

# ── Helpers ──────────────────────────────────────────────────────────────────

def _write_wav(path, signal_int16, sr=16000):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal_int16.tobytes())


def make_speech(f0=120.0, f1=500.0, f2=1500.0, f3=2500.0, dur=3.0, sr=16000):
    """Synthesise a simple voiced-speech-like signal."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    pitch = f0 * (1 + 0.04 * np.sin(2 * np.pi * 5 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    glottal = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    f1_r = np.sin(2 * np.pi * f1 * t) * 0.8
    f2_r = np.sin(2 * np.pi * f2 * t) * 0.5
    sig = glottal + f1_r + f2_r
    sig /= np.max(np.abs(sig)) + 1e-6
    return np.int16(sig * 32767)


def make_silence(dur=3.0, sr=16000):
    return np.zeros(int(sr * dur), dtype=np.int16)


def make_noisy(f0=120.0, dur=3.0, sr=16000):
    sig = make_speech(f0=f0, dur=dur, sr=sr).astype(np.float32)
    noise = np.random.normal(0, 12000, sig.shape).astype(np.float32)
    return np.clip(sig + noise, -32768, 32767).astype(np.int16)

# ── Test runner ───────────────────────────────────────────────────────────────

def run_test(name, fn):
    try:
        result, msg = fn()
        status = "PASS" if result else "FAIL"
    except Exception as e:
        status = "ERROR"
        msg = str(e)
    print(f"  [{status:5s}] {name}: {msg}")
    return status == "PASS"


def run_all():
    print("=" * 75)
    print("  ATTENDAI - EXTENDED VOICE VERIFICATION TEST SUITE")
    print("=" * 75)

    extractor = VoiceFeatureExtractor()
    verifier  = SpeakerVerifier(threshold=0.80)

    voices_dir = os.path.join(_ROOT, 'data', 'voices')
    test_dir   = os.path.join(_ROOT, 'data', 'test_verification')
    os.makedirs(test_dir, exist_ok=True)

    # ── Register two students with realistic different voices ──
    SID_A = "TESTX_A"
    SID_B = "TESTX_B"

    for sid, f0, f1, f2 in [(SID_A, 120.0, 500.0, 1500.0), (SID_B, 210.0, 850.0, 2100.0)]:
        vd = os.path.join(voices_dir, sid)
        os.makedirs(vd, exist_ok=True)
        for i in range(1, 4):
            sig = make_speech(f0=f0 + i, f1=f1 + i*5, f2=f2, dur=3.0)
            _write_wav(os.path.join(vd, f"sample_{i:02d}.wav"), sig)

    ok_a, msg_a, _, _ = extractor.process_student_voices(SID_A, min_consistency=0.50)
    ok_b, msg_b, _, _ = extractor.process_student_voices(SID_B, min_consistency=0.50)

    assert ok_a, f"Profile creation for {SID_A} failed: {msg_a}"
    assert ok_b, f"Profile creation for {SID_B} failed: {msg_b}"

    profile_a = extractor.load_embedding(SID_A)
    profile_b = extractor.load_embedding(SID_B)

    results = []

    print(f"\n  Expected embedding dim: {EXPECTED_EMBEDDING_DIM}")
    print(f"  Profile A shape: {profile_a['centroid'].shape}")
    print(f"  Profile B shape: {profile_b['centroid'].shape}\n")

    # 1. Registered student genuine voice
    def t_genuine():
        live = make_speech(f0=121.5, f1=505.0, f2=1502.0, dur=3.0)
        p = os.path.join(test_dir, "t_genuine.wav")
        _write_wav(p, live)
        emb = extractor.extract_speaker_embedding(p)
        ok, conf, _, _ = verifier.evaluate_voice_match(emb, profile_a)
        os.remove(p)
        return ok, f"conf={conf:.4f}"
    results.append(run_test("1. Genuine speaker (same voice as enrolled)", t_genuine))

    # 2. Wrong student's voice
    def t_wrong():
        live = make_speech(f0=211.0, f1=855.0, f2=2105.0, dur=3.0)
        p = os.path.join(test_dir, "t_wrong.wav")
        _write_wav(p, live)
        emb = extractor.extract_speaker_embedding(p)
        ok, conf, _, _ = verifier.evaluate_voice_match(emb, profile_a)
        os.remove(p)
        return not ok, f"conf={conf:.4f} (should be below threshold)"
    results.append(run_test("2. Wrong student voice rejected", t_wrong))

    # 3. Silent audio
    def t_silence():
        p = os.path.join(test_dir, "t_silence.wav")
        _write_wav(p, make_silence(dur=3.0))
        try:
            emb = extractor.extract_speaker_embedding(p)
            ok, conf, _, _ = verifier.evaluate_voice_match(emb, profile_a)
            # Silent audio should either fail extraction or get low confidence
            result = not ok
            msg = f"conf={conf:.4f} (should fail/be low)"
        except Exception as e:
            result = True
            msg = f"Correctly raised exception: {str(e)[:60]}"
        finally:
            if os.path.exists(p): os.remove(p)
        return result, msg
    results.append(run_test("3. Silent audio rejected / fails extraction", t_silence))

    # 4. Very short audio (0.3s)
    def t_short():
        sr = 16000
        short_sig = make_speech(f0=120.0, dur=0.3)
        p = os.path.join(test_dir, "t_short.wav")
        _write_wav(p, short_sig)
        try:
            emb = extractor.extract_speaker_embedding(p)
            ok, conf, _, _ = verifier.evaluate_voice_match(emb, profile_a)
            result = not ok  # Should not match
            msg = f"conf={conf:.4f}"
        except Exception as e:
            result = True
            msg = f"Exception raised (expected): {str(e)[:60]}"
        finally:
            if os.path.exists(p): os.remove(p)
        return result, msg
    results.append(run_test("4. Very short audio (0.3s) rejected / fails extraction", t_short))

    # 5. Noisy audio (genuine with heavy noise)
    def t_noisy():
        p = os.path.join(test_dir, "t_noisy.wav")
        _write_wav(p, make_noisy(f0=120.0))
        try:
            emb = extractor.extract_speaker_embedding(p)
            ok, conf, _, _ = verifier.evaluate_voice_match(emb, profile_a)
            msg = f"conf={conf:.4f} (noisy genuine — may or may not match)"
            result = True  # Just checking it processes without crash
        except Exception as e:
            result = False
            msg = f"Unexpectedly raised: {str(e)[:60]}"
        finally:
            if os.path.exists(p): os.remove(p)
        return result, msg
    results.append(run_test("5. Noisy audio processed without crash", t_noisy))

    # 6. Missing voice profile
    def t_missing():
        missing = extractor.load_embedding("NONEXISTENT_STUDENT_99999")
        return missing is None, f"load_embedding returned: {missing}"
    results.append(run_test("6. Missing voice profile returns None", t_missing))

    # 7. Stale 100D embedding dimension guard
    def t_stale_dim():
        stale_emb = np.random.randn(100).astype(np.float32)
        stale_emb /= np.linalg.norm(stale_emb)
        live_emb = np.random.randn(EXPECTED_EMBEDDING_DIM).astype(np.float32)
        live_emb /= np.linalg.norm(live_emb)
        stale_data = {"centroid": stale_emb, "samples": [stale_emb]}
        ok, conf, _, details = verifier.evaluate_voice_match(live_emb, stale_data)
        reason = details.get("reason", "")
        return (not ok and reason == "dimension_mismatch"), f"conf={conf}, reason={reason}"
    results.append(run_test("7. Stale 100D profile caught by dimension guard", t_stale_dim))

    # 8. All stored profiles now have correct dimension
    def t_all_dims():
        emb_root = extractor.embeddings_dir
        mismatches = []
        for sid in os.listdir(emb_root):
            sid_dir = os.path.join(emb_root, sid)
            if not os.path.isdir(sid_dir):
                continue
            sp = os.path.join(sid_dir, 'speaker_profile.npy')
            ep = os.path.join(sid_dir, 'embedding.npy')
            target = sp if os.path.exists(sp) else (ep if os.path.exists(ep) else None)
            if target:
                arr = np.load(target)
                if arr.shape != (EXPECTED_EMBEDDING_DIM,):
                    mismatches.append(f"{sid}: {arr.shape}")
        if mismatches:
            return False, f"Stale profiles: {mismatches}"
        return True, "All enrolled profiles are 150D"
    results.append(run_test("8. All enrolled profiles have correct 150D shape", t_all_dims))

    # 9. Multiple students: A vs A profile, B vs B profile, A vs B profile (cross)
    def t_multi_students():
        live_a = make_speech(f0=121.0, f1=502.0, f2=1501.0, dur=3.0)
        live_b = make_speech(f0=212.0, f1=852.0, f2=2102.0, dur=3.0)
        pa = os.path.join(test_dir, "ma.wav")
        pb = os.path.join(test_dir, "mb.wav")
        _write_wav(pa, live_a)
        _write_wav(pb, live_b)
        emb_a = extractor.extract_speaker_embedding(pa)
        emb_b = extractor.extract_speaker_embedding(pb)
        match_aa, c_aa, _, _ = verifier.evaluate_voice_match(emb_a, profile_a)
        match_bb, c_bb, _, _ = verifier.evaluate_voice_match(emb_b, profile_b)
        match_ab, c_ab, _, _ = verifier.evaluate_voice_match(emb_a, profile_b)  # cross
        for f in (pa, pb):
            if os.path.exists(f): os.remove(f)
        ok = match_aa and match_bb and not match_ab
        return ok, f"A->A:{c_aa:.3f}({'P' if match_aa else 'F'}) B->B:{c_bb:.3f}({'P' if match_bb else 'F'}) A->B:{c_ab:.3f}({'F' if not match_ab else 'ACCEPT-FAIL'})"
    results.append(run_test("9. Multiple students: correct match/reject pairs", t_multi_students))

    # 10. Correct then incorrect voice (state reset check)
    def t_correct_then_wrong():
        live_a = make_speech(f0=121.0, f1=502.0, f2=1501.0, dur=3.0)
        live_b = make_speech(f0=212.0, f1=852.0, f2=2102.0, dur=3.0)
        pa = os.path.join(test_dir, "seq_a.wav")
        pb = os.path.join(test_dir, "seq_b.wav")
        _write_wav(pa, live_a)
        _write_wav(pb, live_b)
        emb_a = extractor.extract_speaker_embedding(pa)
        emb_b = extractor.extract_speaker_embedding(pb)
        ok1, c1, _, _ = verifier.evaluate_voice_match(emb_a, profile_a)
        ok2, c2, _, _ = verifier.evaluate_voice_match(emb_b, profile_a)
        for f in (pa, pb):
            if os.path.exists(f): os.remove(f)
        return ok1 and not ok2, f"Correct:{c1:.3f}({'P'}), Wrong:{c2:.3f}({'F' if not ok2 else 'FAIL'})"
    results.append(run_test("10. Correct then wrong voice (stateless evaluator)", t_correct_then_wrong))

    # ── Summary ──
    passed = sum(results)
    total  = len(results)
    print(f"\n{'='*75}")
    print(f"  RESULTS: {passed}/{total} tests passed")
    if passed == total:
        print("  ALL TESTS PASSED.")
    else:
        print("  SOME TESTS FAILED. Review output above.")
    print("=" * 75)

    # Cleanup test student dirs
    import shutil
    for sid in (SID_A, SID_B):
        for root_d in (os.path.join(voices_dir, sid),
                       os.path.join(extractor.embeddings_dir, sid)):
            if os.path.isdir(root_d):
                try: shutil.rmtree(root_d)
                except: pass

    return passed == total


if __name__ == '__main__':
    ok = run_all()
    sys.exit(0 if ok else 1)

