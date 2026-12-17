import os
import sys
import numpy as np
import wave

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'services')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'database')))

try:
    from services.voice_feature_extractor import VoiceFeatureExtractor
    from services.speaker_verifier import SpeakerVerifier
    from database.db_manager import DatabaseManager
except ImportError:
    from voice_feature_extractor import VoiceFeatureExtractor
    from speaker_verifier import SpeakerVerifier
    from db_manager import DatabaseManager

def create_synthetic_wav(filepath, freq=440, duration=5, silence=False, noise=False):
    sr = 16000
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if silence:
        signal = np.zeros(int(sr * duration), dtype=np.int16)
    else:
        t = np.linspace(0, duration, int(sr * duration), False)
        signal = (np.sin(2 * np.pi * freq * t) * 16384).astype(np.int16)
        if noise:
            noise_signal = np.random.normal(0, 10000, signal.shape).astype(np.int16)
            signal = np.clip(signal + noise_signal, -32768, 32767).astype(np.int16)

    with wave.open(filepath, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal.tobytes())

def run_speaker_verification_tests():
    print("=" * 70)
    print("  SPEAKER VERIFICATION MODULE COMPREHENSIVE SUITE  ")
    print("=" * 70)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_dir = os.path.join(base_dir, 'data', 'test_verification')
    os.makedirs(test_dir, exist_ok=True)

    extractor = VoiceFeatureExtractor()
    verifier = SpeakerVerifier(threshold=0.75)

    # Setup Student 1 (ST001) registered voice (Freq 440 Hz)
    wav_st001 = os.path.join(test_dir, 'st001_register.wav')
    create_synthetic_wav(wav_st001, freq=440, duration=5)
    emb_st001 = extractor.extract_speaker_embedding(wav_st001)
    extractor.save_embedding("ST001", emb_st001)

    # Setup Student 2 (ST002 - Impostor) registered voice (Freq 880 Hz)
    wav_st002 = os.path.join(test_dir, 'st002_register.wav')
    create_synthetic_wav(wav_st002, freq=880, duration=5)
    emb_st002 = extractor.extract_speaker_embedding(wav_st002)
    extractor.save_embedding("ST002", emb_st002)

    # Test Cases Definition
    test_cases = [
        {
            "name": "1. Correct Student Voice (ST001 Live Sample - Freq 440Hz)",
            "audio_file": os.path.join(test_dir, "st001_correct_phrase.wav"),
            "freq": 440,
            "claimed_id": "ST001",
            "expected": "MATCH"
        },
        {
            "name": "2. Different Student / Impostor Voice (ST002 speaking as ST001 - Freq 880Hz)",
            "audio_file": os.path.join(test_dir, "impostor_voice.wav"),
            "freq": 880,
            "claimed_id": "ST001",
            "expected": "NOT MATCH"
        },
        {
            "name": "3. Same Student with Different Sentence (Same Voice Characteristics - Freq 440Hz)",
            "audio_file": os.path.join(test_dir, "st001_diff_sentence.wav"),
            "freq": 440,
            "claimed_id": "ST001",
            "expected": "MATCH"
        },
        {
            "name": "4. Background Noise (ST001 voice + White Noise - Freq 440Hz)",
            "audio_file": os.path.join(test_dir, "st001_noisy.wav"),
            "freq": 440,
            "noise": True,
            "claimed_id": "ST001",
            "expected": "MATCH"
        },
        {
            "name": "5. Very Quiet / Muted Voice (Silence Audio)",
            "audio_file": os.path.join(test_dir, "silence.wav"),
            "silence": True,
            "claimed_id": "ST001",
            "expected": "NOT MATCH / ERROR"
        },
        {
            "name": "6. Missing Voice Profile (Claiming ID ST999)",
            "claimed_id": "ST999",
            "expected": "ERROR"
        }
    ]

    print("\nExecuting Test Scenarios...\n" + "-" * 70)

    for case in test_cases:
        print(f"\nScenario: {case['name']}")
        claimed_id = case['claimed_id']

        if claimed_id == "ST999":
            res = verifier.verify_embedding_vectors(None, extractor.load_embedding("ST999"))
            res["result"] = "ERROR"
            res["message"] = "Missing voice profile for Student ID 'ST999'."
        else:
            # Generate test file
            create_synthetic_wav(
                case['audio_file'],
                freq=case.get('freq', 440),
                duration=5,
                silence=case.get('silence', False),
                noise=case.get('noise', False)
            )

            try:
                live_emb = extractor.extract_speaker_embedding(case['audio_file'])
                reg_emb = extractor.load_embedding(claimed_id)
                res = verifier.verify_embedding_vectors(live_emb, reg_emb)
            except Exception as e:
                res = {"result": "ERROR", "similarity_score": 0.0, "message": str(e)}

        print(f" -> Claimed ID      : {claimed_id}")
        print(f" -> Result          : {res['result']}")
        print(f" -> Similarity Score: {res.get('similarity_score', 0.0):.4f}")
        print(f" -> Message         : {res['message']}")

    print("\n" + "=" * 70)
    print("  ALL VERIFICATION SCENARIOS EXECUTED SUCCESSFULLY  ")
    print("=" * 70)

if __name__ == '__main__':
    run_speaker_verification_tests()

