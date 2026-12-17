"""
test_ui_theme.py
================
Verifies that all pages and routes render cleanly with the new White & Yellow theme,
proper HTTP status codes, correct navigation, and required theme tokens.
"""

import os
import sys
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(base_dir)

from app import app, db

def run_ui_tests():
    print("=" * 70)
    print("   ATTENDAI - WHITE & YELLOW THEME VERIFICATION TEST SUITE")
    print("=" * 70)

    client = app.test_client()
    results = []

    # 1. Test Static style.css
    res = client.get('/static/css/style.css')
    css_ok = res.status_code == 200 and b'--primary-yellow: #FACC15;' in res.data
    results.append(("Static CSS loaded with yellow tokens", css_ok, f"Status: {res.status_code}"))
    print(f"[{'PASS' if css_ok else 'FAIL'}] Static style.css check")

    # 2. Test Logo SVG
    res = client.get('/static/images/attendai-logo.svg')
    logo_ok = res.status_code == 200 and b'#facc15' in res.data
    results.append(("Logo SVG updated with yellow theme", logo_ok, f"Status: {res.status_code}"))
    print(f"[{'PASS' if logo_ok else 'FAIL'}] Logo SVG check")

    # 3. Test Login Page (unauthenticated)
    res = client.get('/login')
    login_ok = res.status_code == 200 and b'SIGN IN' in res.data and b'btn-primary' in res.data
    results.append(("Login Page (/login)", login_ok, f"Status: {res.status_code}"))
    print(f"[{'PASS' if login_ok else 'FAIL'}] Login Page")

    # 4. Test Unauthenticated Access to / redirects to /login
    res_root = client.get('/', follow_redirects=True)
    root_ok = res_root.status_code == 200 and b'SIGN IN' in res_root.data
    results.append(("Unauthenticated Root Redirects to Login", root_ok, "Status: 200 (followed to login)"))
    print(f"[{'PASS' if root_ok else 'FAIL'}] Root Redirect to Login")

    # 5. ADMIN Role Page Tests
    with client.session_transaction() as sess:
        sess['user_id'] = 1
        sess['username'] = 'admin'
        sess['role'] = 'ADMIN'
        sess['department_id'] = None

    admin_routes = [
        ('/dashboard', 'AttendAI Dashboard', 'Dashboard (Admin)'),
        ('/departments', 'Departments', 'Departments Overview'),
        ('/department/1', 'Department Code', 'Department Detail (/department/1)'),
        ('/register', 'Student Registration Module', 'Student Registration'),
        ('/take_attendance', 'Live Attendance Verification Engine', 'Live Attendance'),
        ('/records', 'Attendance Records &amp; Reports', 'Attendance Records'),
        ('/students', 'Registered Students Directory', 'Students Directory'),
        ('/staff-management', 'Staff &amp; User Account Management', 'Staff Management'),
        ('/admin/audit_logs', 'System Audit Logs', 'Audit Logs'),
        ('/reports/export/pdf', 'ATTENDANCE REPORT', 'Printable PDF Report')
    ]

    print("\n--- Testing Admin Pages ---")
    for route, expected_text, label in admin_routes:
        res = client.get(route)
        passed = res.status_code == 200 and expected_text.encode('utf-8') in res.data
        results.append((f"Admin - {label} ({route})", passed, f"Status: {res.status_code}"))
        print(f"[{'PASS' if passed else 'FAIL'}] Admin - {label} ({route}) -> HTTP {res.status_code}")

    # 6. Verify Take Attendance Page Elements (Requirement 4)
    res = client.get('/take_attendance')
    take_att_html = res.data.decode('utf-8')
    req4_checks = [
        ("stageFaceDetect", "1. Face detected check"),
        ("stageFaceRecognize", "2. Face recognized check"),
        ("stageVoiceVerify", "3. Voice stage completed check"),
        ("stageBlinkDetect", "4. Eye-blink detected check"),
        ("stageAttendanceMark", "5. Attendance marked check"),
        ("verifyVoiceBtn", "Voice Action Button"),
        ("statusBanner", "Status Banner Container"),
        ("attendanceCameraFeed", "Camera Feed Container")
    ]
    print("\n--- Testing Live Attendance Page Key Components ---")
    for el_id, label in req4_checks:
        present = f'id="{el_id}"' in take_att_html
        results.append((f"Component {label} (id={el_id})", present, "Present in HTML"))
        print(f"[{'PASS' if present else 'FAIL'}] Component: {label} (id={el_id})")

    # 7. STAFF Role Page Tests
    with client.session_transaction() as sess:
        sess['user_id'] = 2
        sess['username'] = 'staff_aids'
        sess['role'] = 'STAFF'
        sess['department_id'] = 1

    print("\n--- Testing Staff Pages ---")
    staff_routes = [
        ('/dashboard', 'Dashboard (Staff)'),
        ('/take_attendance', 'Live Attendance (Staff)'),
        ('/records', 'Records (Staff)'),
        ('/students', 'Students Directory (Staff)')
    ]
    for route, label in staff_routes:
        res = client.get(route)
        passed = res.status_code == 200
        results.append((f"Staff - {label} ({route})", passed, f"Status: {res.status_code}"))
        print(f"[{'PASS' if passed else 'FAIL'}] Staff - {label} ({route}) -> HTTP {res.status_code}")

    # 8. STUDENT Role Page Tests
    with client.session_transaction() as sess:
        sess['user_id'] = 3
        sess['username'] = 'TEST_STUDENT_002'
        sess['role'] = 'STUDENT'
        sess['student_id'] = 'TEST_STUDENT_002'
        sess['department_id'] = 1

    print("\n--- Testing Student Pages ---")
    student_routes = [
        ('/dashboard', 'Student Portal (Student)'),
        ('/take_attendance', 'Give Attendance (Student)'),
        ('/records', 'My Attendance (Student)')
    ]
    for route, label in student_routes:
        res = client.get(route)
        passed = res.status_code == 200
        results.append((f"Student - {label} ({route})", passed, f"Status: {res.status_code}"))
        print(f"[{'PASS' if passed else 'FAIL'}] Student - {label} ({route}) -> HTTP {res.status_code}")

    # 9. Error Pages
    res_404 = client.get('/non_existent_page_404')
    results.append(("404 Error Page", res_404.status_code == 404 and b'404 - Page Not Found' in res_404.data, "Status 404"))
    print(f"[{'PASS' if res_404.status_code == 404 else 'FAIL'}] 404 Error Page")

    print("\n" + "=" * 70)
    print("   TEST RESULTS SUMMARY")
    print("=" * 70)
    all_ok = True
    for name, passed, detail in results:
        status = "[PASS]" if passed else "[FAIL]"
        if not passed:
            all_ok = False
        print(f" {status:<8} {name:<48} : {detail}")
    print("=" * 70)
    return all_ok

if __name__ == '__main__':
    success = run_ui_tests()
    sys.exit(0 if success else 1)

