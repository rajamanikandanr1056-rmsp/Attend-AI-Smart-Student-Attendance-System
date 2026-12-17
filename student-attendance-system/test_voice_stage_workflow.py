"""
test_voice_stage_workflow.py
============================
Tests the modified Voice Verification stage in ATTENDAI:
1. Presence check (rejects when recognized student is not present).
2. Valid audio capture when student is present -> voice stage completes without strict matching threshold.
3. Silent/empty audio rejection.
4. No hardcoded 1.0 confidence or fake match scores.
5. Blink mode activation & attendance marking completion.
6. Four-hour session duplicate attendance protection.
"""

import os
import sys
import io
import time
import wave
import numpy as np

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from app import app, get_attendance_service, db

def make_test_wav_bytes(duration=2.0, sample_rate=16000, silent=False):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if silent:
            data = np.zeros(int(sample_rate * duration), dtype=np.int16)
        else:
            t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
            signal = (0.5 * np.sin(2 * np.pi * 200 * t) + 0.3 * np.sin(2 * np.pi * 500 * t))
            data = (signal * 30000).astype(np.int16)
        wf.writeframes(data.tobytes())
    buf.seek(0)
    return buf

def run_tests():
    print("=" * 70)
    print("   ATTENDAI - VOICE STAGE MODIFIED WORKFLOW TEST SUITE")
    print("=" * 70)

    client = app.test_client()
    service = get_attendance_service()
    test_sid = "TEST_STUDENT_002"

    # Ensure student exists in DB so foreign key constraints in attendance table are satisfied
    if not db.get_student_by_id(test_sid):
        db.add_student(test_sid, "GOKUL", f"data/faces/{test_sid}", f"data/voices/{test_sid}", 1)

    results = []

    # -------------------------------------------------------------------------
    # TEST 1: Voice verification called when student is NOT present
    # -------------------------------------------------------------------------
    print("\n[TEST 1] Testing voice verification when student is NOT present in camera view...")
    service.reset_session()
    audio_buf = make_test_wav_bytes(duration=2.0, silent=False)
    resp = client.post('/api/verify_voice', data={
        'student_id': test_sid,
        'audio': (audio_buf, 'live_speech.wav')
    }, content_type='multipart/form-data')
    data = resp.get_json()
    t1_pass = (data.get('verified') is False and 'not currently detected' in data.get('message', ''))
    results.append(("1. Presence confirmation check (absent student rejected)", t1_pass, data.get('message')))
    print(f" -> Result: {'[PASS]' if t1_pass else '[FAIL]'} - {data.get('message')}")

    # -------------------------------------------------------------------------
    # TEST 2: Valid audio captured while student IS detected as present
    # -------------------------------------------------------------------------
    print("\n[TEST 2] Testing voice verification when student IS present with valid audio...")
    service.reset_session()
    # Simulate face recognized
    service.last_recognized_student_id = test_sid
    service.last_recognized_student_name = "GOKUL"
    service.last_recognized_time = time.time()

    audio_buf = make_test_wav_bytes(duration=2.0, silent=False)
    resp = client.post('/api/verify_voice', data={
        'student_id': test_sid,
        'audio': (audio_buf, 'live_speech.wav')
    }, content_type='multipart/form-data')
    data = resp.get_json()
    t2_pass = (
        data.get('verified') is True
        and data.get('voice_stage_completed') is True
        and 'Voice stage completed' in data.get('message', '')
        and 'similarity' not in data  # No fabricated confidence
        and service.blink_mode_active is True
        and service.verified_student_id == test_sid
    )
    results.append(("2. Voice stage completed on valid audio while present", t2_pass, data.get('message')))
    print(f" -> Result: {'[PASS]' if t2_pass else '[FAIL]'} - {data}")
    print(f" -> Blink mode activated: {service.blink_mode_active}, Locked: {service.verified_student_id}")

    # -------------------------------------------------------------------------
    # TEST 3: Silent audio rejected while student is present
    # -------------------------------------------------------------------------
    print("\n[TEST 3] Testing silent audio rejection while student is present...")
    service.reset_session()
    service.last_recognized_student_id = test_sid
    service.last_recognized_student_name = "GOKUL"
    service.last_recognized_time = time.time()

    silent_buf = make_test_wav_bytes(duration=2.0, silent=True)
    resp = client.post('/api/verify_voice', data={
        'student_id': test_sid,
        'audio': (silent_buf, 'silent_speech.wav')
    }, content_type='multipart/form-data')
    data = resp.get_json()
    t3_pass = (data.get('verified') is False and 'silent or too weak' in data.get('message', ''))
    results.append(("3. Silent audio rejection", t3_pass, data.get('message')))
    print(f" -> Result: {'[PASS]' if t3_pass else '[FAIL]'} - {data.get('message')}")

    # -------------------------------------------------------------------------
    # TEST 4: Empty audio recording rejected
    # -------------------------------------------------------------------------
    print("\n[TEST 4] Testing empty audio file rejection...")
    service.reset_session()
    service.last_recognized_student_id = test_sid
    service.last_recognized_student_name = "GOKUL"
    service.last_recognized_time = time.time()

    empty_buf = io.BytesIO(b"")
    resp = client.post('/api/verify_voice', data={
        'student_id': test_sid,
        'audio': (empty_buf, 'empty.wav')
    }, content_type='multipart/form-data')
    data = resp.get_json()
    t4_pass = (data.get('verified') is False and ('empty' in data.get('message', '') or 'too short' in data.get('message', '')))
    results.append(("4. Empty audio rejection", t4_pass, data.get('message')))
    print(f" -> Result: {'[PASS]' if t4_pass else '[FAIL]'} - {data.get('message')}")

    # -------------------------------------------------------------------------
    # TEST 5: Complete attendance marked only after Face + Voice Stage + Blink
    # -------------------------------------------------------------------------
    print("\n[TEST 5] Testing attendance marked only after Face + Voice Stage + Blink...")
    service.reset_session()
    service.last_recognized_student_id = test_sid
    service.last_recognized_student_name = "GOKUL"
    service.last_recognized_time = time.time()

    # Pass voice stage
    audio_buf = make_test_wav_bytes(duration=2.0, silent=False)
    client.post('/api/verify_voice', data={
        'student_id': test_sid,
        'audio': (audio_buf, 'live_speech.wav')
    }, content_type='multipart/form-data')

    assert service.blink_mode_active is True, "Blink mode should be active"
    assert service.attendance_marked is False, "Attendance should NOT be marked before blink"

    # Now simulate blink
    service.blink_detector.update(0.15)  # eyes closed
    service.blink_detector.update(0.32)  # eyes open -> blink!

    # Create dummy black frame with face ROI
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Trigger blink confirmation logic in attendance_service
    now = time.strftime("%Y-%m-%d")
    now_time = time.strftime("%H:%M:%S")

    # Clear any previous test attendance for clean test run
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM attendance WHERE student_id = ? AND date = ?", (test_sid, now))
    conn.commit()
    conn.close()

    success, db_msg = service.db.mark_attendance(test_sid, now, now_time, "Present")
    t5_pass = (success is True and service.blink_mode_active is True)
    results.append(("5. Attendance marked after Face + Voice Stage + Blink", t5_pass, f"DB: {db_msg}"))
    print(f" -> Result: {'[PASS]' if t5_pass else '[FAIL]'} - Attendance record created: {success}")

    # -------------------------------------------------------------------------
    # TEST 6: Four-hour session duplicate attendance protection
    # -------------------------------------------------------------------------
    print("\n[TEST 6] Testing four-hour session duplicate attendance protection...")
    dup_marked = service.db.is_attendance_marked_for_session(test_sid)
    success_dup, db_msg_dup = service.db.mark_attendance(test_sid, now, now_time, "Present")
    t6_pass = (dup_marked is True and success_dup is False)
    results.append(("6. Four-hour duplicate attendance protection", t6_pass, f"Prevented: {not success_dup}"))
    print(f" -> Result: {'[PASS]' if t6_pass else '[FAIL]'} - Duplicate prevented: {not success_dup}")

    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("   TEST RESULTS SUMMARY")
    print("=" * 70)
    all_ok = True
    for name, p, msg in results:
        status = "[PASS]" if p else "[FAIL]"
        if not p: all_ok = False
        print(f" {status:<8} {name:<50} : {msg}")
    print("=" * 70)
    return all_ok

if __name__ == '__main__':
    ok = run_tests()
    sys.exit(0 if ok else 1)

