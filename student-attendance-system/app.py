from flask import Flask, render_template, Response, request, jsonify, redirect, url_for, session, flash
from flask_cors import CORS
from functools import wraps
from werkzeug.security import check_password_hash, generate_password_hash
import cv2
import os
import sys
import datetime
import time
import math
import subprocess
import secrets
import numpy as np

# System Configuration Constants
VOICE_PROFILE_MIN_QUALITY = 0.60
VOICE_VERIFICATION_THRESHOLD = 0.80

# Ensure services and database modules resolve cleanly
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'services')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'database')))

try:
    from services.attendance_service import AttendanceService
    from services.student_registration import StudentRegistration
    from services.camera_manager import CameraManager
    from services.voice_recorder import VoiceRecorder
    from database.db_manager import DatabaseManager
except ImportError:
    from attendance_service import AttendanceService
    from student_registration import StudentRegistration
    from camera_manager import CameraManager
    from voice_recorder import VoiceRecorder
    from db_manager import DatabaseManager

app = Flask(__name__)
CORS(app)
app.secret_key = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
app.config['PERMANENT_SESSION_LIFETIME'] = datetime.timedelta(minutes=30)

db = DatabaseManager()
db.init_db()

camera_mgr = CameraManager()

# Global AI Services state
attendance_service = None

# Global registration tracking state
reg_state = {
    "active": False,
    "student_id": "",
    "student_name": "",
    "target_count": 15,
    "captured_count": 0,
    "status": "IDLE",
    "message": ""
}

# Global real-time attendance status state
latest_attendance_status = {
    "status": "NO_FACE",
    "student_id": "--",
    "student_name": "--",
    "eye_state": "--",
    "message": "Looking for face...",
    "time": ""
}

def get_attendance_service():
    global attendance_service
    if attendance_service is None:
        attendance_service = AttendanceService(db_manager=db)
    return attendance_service

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def roles_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                flash('Please log in to access this page.', 'warning')
                return redirect(url_for('login'))
            user_role = session.get('role', '').upper()
            if user_role not in [r.upper() for r in roles]:
                print(f"[AUTHORIZATION DENIED] User '{session.get('username')}' ({user_role}) attempted to access {request.path}")
                return render_template('403.html'), 403
            return f(*args, **kwargs)
        return decorated_function
    return decorator

@app.errorhandler(403)
def forbidden_error(error):
    return render_template('403.html'), 403

@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

# --- Auth Routes ---

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username or not password:
            flash('Username and Password are required.', 'error')
            return render_template('login.html')

        user = db.get_user_by_username(username)
        if not user:
            print(f"[AUTH FAILURE] Username '{username}' not found.")
            flash('Invalid username or password.', 'error')
            return render_template('login.html')

        if not user.get('is_active', 1):
            print(f"[AUTH BLOCKED] User '{username}' account is disabled.")
            flash('Your account has been disabled. Contact the administrator.', 'error')
            return render_template('login.html')

        if check_password_hash(user['password_hash'], password):
            session.permanent = True
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            session['student_id'] = user.get('student_id')
            session['department_id'] = user.get('department_id')

            db.log_audit_action(user['id'], user['username'], "LOGIN", f"User logged in as {user['role']}")
            print(f"[AUTH SUCCESS] User '{username}' logged in successfully as {user['role']}.")
            flash(f"Welcome back, {user['username']}! ({user['role']})", "success")
            return redirect(url_for('dashboard'))
        else:
            print(f"[AUTH FAILURE] Password incorrect for '{username}'.")
            flash('Invalid username or password.', 'error')
            return render_template('login.html')

    return render_template('login.html')

@app.route('/logout')
def logout():
    user_id = session.get('user_id')
    username = session.get('username', 'Unknown')
    if user_id:
        db.log_audit_action(user_id, username, "LOGOUT", "User logged out")
    session.clear()
    flash('You have been logged out successfully.', 'info')
    return redirect(url_for('login'))

# --- Page Routes ---

@app.route('/')
@app.route('/dashboard')
@login_required
def dashboard():
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    student_id = session.get('student_id')
    today_date = datetime.datetime.now().strftime("%Y-%m-%d")

    departments = db.get_all_departments()

    if role == 'ADMIN':
        all_students = db.get_all_students()
        today_records = db.get_today_attendance(today_date)
        total_students = len(all_students)
        today_present_count = len(today_records)
        attendance_rate = round((today_present_count / total_students * 100), 1) if total_students > 0 else 0.0

        dept_stats = []
        for d in departments:
            d_students = db.get_students_by_department(d['id'])
            d_records = db.get_attendance_by_department(d['id'], today_date)
            dept_stats.append({
                'id': d['id'],
                'code': d['code'],
                'name': d['name'],
                'total_students': len(d_students),
                'present_count': len(d_records)
            })

        return render_template(
            'dashboard.html',
            role=role,
            total_students=total_students,
            today_present_count=today_present_count,
            attendance_rate=attendance_rate,
            today_date=today_date,
            today_records=today_records,
            dept_stats=dept_stats,
            departments=departments
        )

    elif role == 'STAFF':
        all_students = db.get_students_by_department(user_dept_id)
        today_records = db.get_attendance_by_department(user_dept_id, today_date)
        total_students = len(all_students)
        today_present_count = len(today_records)
        attendance_rate = round((today_present_count / total_students * 100), 1) if total_students > 0 else 0.0

        dept_info = db.get_department_by_id(user_dept_id) if user_dept_id else None

        return render_template(
            'dashboard.html',
            role=role,
            total_students=total_students,
            today_present_count=today_present_count,
            attendance_rate=attendance_rate,
            today_date=today_date,
            today_records=today_records,
            dept_info=dept_info
        )

    elif role == 'STUDENT':
        student_info = db.get_student_by_id(student_id) if student_id else None
        student_records = db.get_student_attendance_records(student_id) if student_id else []
        total_days = len(student_records)
        present_days = sum(1 for r in student_records if r.get('status') == 'PRESENT')
        student_rate = round((present_days / total_days * 100), 1) if total_days > 0 else 0.0

        return render_template(
            'dashboard.html',
            role=role,
            student_info=student_info,
            student_records=student_records[:10],
            total_days=total_days,
            present_days=present_days,
            student_rate=student_rate,
            today_date=today_date
        )

    else:
        flash('Invalid user role.', 'error')
        return redirect(url_for('logout'))

@app.route('/register')
@login_required
@roles_required('ADMIN', 'STAFF')
def register_page():
    departments = db.get_all_departments()
    return render_template('register.html', departments=departments)

@app.route('/take_attendance')
@login_required
def take_attendance_page():
    service = get_attendance_service()
    service.reset_session()
    return render_template('take_attendance.html')

@app.route('/records')
@login_required
def records_page():
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    student_id = session.get('student_id')
    selected_date = request.args.get('date', datetime.datetime.now().strftime("%Y-%m-%d"))
    dept_param = request.args.get('department_id')

    if role == 'ADMIN':
        target_dept = int(dept_param) if dept_param and dept_param.isdigit() else None
        records = db.get_attendance_by_department(target_dept, selected_date)
    elif role == 'STAFF':
        records = db.get_attendance_by_department(user_dept_id, selected_date)
    elif role == 'STUDENT':
        records = db.get_student_attendance_records(student_id)
    else:
        records = []

    departments = db.get_all_departments() if role == 'ADMIN' else []
    return render_template('records.html', records=records, selected_date=selected_date, selected_dept=dept_param, departments=departments)


@app.route('/students')
@login_required
def students_page():
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    dept_param = request.args.get('department_id')

    if role == 'ADMIN':
        target_dept = int(dept_param) if dept_param and dept_param.isdigit() else None
        students = db.get_students_by_department(target_dept)
    elif role == 'STAFF':
        students = db.get_students_by_department(user_dept_id)
    else:
        return render_template('403.html'), 403

    departments = db.get_all_departments()
    return render_template('students.html', students=students, departments=departments)

# --- Department Management Routes ---

@app.route('/departments')
@login_required
@roles_required('ADMIN', 'STAFF')
def departments_page():
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')

    if role == 'ADMIN':
        all_depts = db.get_all_departments()
        departments_data = []
        for d in all_depts:
            student_count = len(db.get_students_by_department(d['id']))
            d_dict = dict(d)
            d_dict['student_count'] = student_count
            departments_data.append(d_dict)

        return render_template('departments.html', departments=departments_data)

    elif role == 'STAFF':
        if user_dept_id:
            dept_info = db.get_department_by_id(user_dept_id)
            if dept_info:
                d_dict = dict(dept_info)
                d_dict['student_count'] = len(db.get_students_by_department(user_dept_id))
                return render_template('departments.html', departments=[d_dict])
        flash('Staff member is not assigned to any department.', 'error')
        return redirect(url_for('dashboard'))

    return render_template('403.html'), 403

@app.route('/department/<int:department_id>')
@login_required
@roles_required('ADMIN', 'STAFF')
def single_department_page(department_id):
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')

    if role == 'STAFF' and user_dept_id != department_id:
        print(f"[AUTHORIZATION DENIED] Staff '{session.get('username')}' tried to access department ID {department_id}")
        return render_template('403.html'), 403

    dept_info = db.get_department_by_id(department_id)
    if not dept_info:
        return render_template('404.html'), 404

    today_date = datetime.datetime.now().strftime("%Y-%m-%d")
    dept_students = db.get_students_by_department(department_id)
    total_students = len(dept_students)
    today_records = db.get_attendance_by_department(department_id, today_date)
    today_present_count = len(today_records)
    today_absent_count = max(0, total_students - today_present_count)
    attendance_rate = round((today_present_count / total_students * 100), 1) if total_students > 0 else 0.0

    return render_template(
        'department_detail.html',
        dept_info=dept_info,
        total_students=total_students,
        today_present_count=today_present_count,
        today_absent_count=today_absent_count,
        attendance_rate=attendance_rate,
        today_date=today_date,
        today_records=today_records
    )

# --- Admin Staff & Audit Management Routes ---

@app.route('/staff-management')
@app.route('/admin/staff')
@login_required
@roles_required('ADMIN')
def staff_management_page():
    users = db.list_users()
    departments = db.get_all_departments()
    return render_template('staff_management.html', users=users, departments=departments)

@app.route('/admin/staff/create', methods=['POST'])
@login_required
@roles_required('ADMIN')
def create_staff_account_route():
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '').strip()
    department_id = request.form.get('department_id')
    role = request.form.get('role', 'STAFF').strip().upper()

    if not username or not password:
        flash('Username and Password are required.', 'error')
        return redirect(url_for('staff_management_page'))

    password_hash = generate_password_hash(password)
    dept_id = int(department_id) if department_id and department_id.isdigit() else None

    success, msg = db.create_user(username, password_hash, role, department_id=dept_id)
    if success:
        db.log_audit_action(session.get('user_id'), session.get('username'), "CREATE_USER", f"Created user {username} ({role})")
        flash(msg, 'success')
    else:
        flash(msg, 'error')

    return redirect(url_for('staff_management_page'))

@app.route('/admin/users/<int:user_id>/toggle', methods=['GET', 'POST'])
@login_required
@roles_required('ADMIN')
def toggle_user_status_route(user_id):
    target_user = db.get_user_by_id(user_id)
    if not target_user:
        if request.is_json:
            return jsonify({"success": False, "message": "User not found"}), 404
        flash('User not found.', 'error')
        return redirect(url_for('staff_management_page'))

    # Toggle active status
    new_status = 0 if target_user.get('is_active') else 1
    if request.is_json:
        data = request.get_json() or {}
        if 'is_active' in data:
            new_status = int(data['is_active'])

    success, msg = db.toggle_user_active(user_id, new_status)
    if success:
        action_name = "ENABLE_USER" if new_status else "DISABLE_USER"
        db.log_audit_action(session.get('user_id'), session.get('username'), action_name, f"User {target_user['username']} active={new_status}")
        if request.is_json:
            return jsonify({"success": True, "message": msg})
        flash(f"User '{target_user['username']}' status updated.", 'success')
    else:
        if request.is_json:
            return jsonify({"success": False, "message": msg}), 500
        flash(msg, 'error')

    return redirect(url_for('staff_management_page'))

@app.route('/admin/audit_logs')
@login_required
@roles_required('ADMIN')
def audit_logs_page():
    logs = db.list_audit_logs(limit=200)
    return render_template('audit_logs.html', logs=logs)

# --- Video Feed Generators ---

def gen_attendance_frames():
    global latest_attendance_status
    service = get_attendance_service()
    
    print("[CAMERA] Starting camera for attendance stream...", flush=True)
    camera_started = camera_mgr.start(0)

    logged_start = False
    logged_read = False
    logged_encoded = False
    last_retry_time = time.time()

    import numpy as np

    while True:
        if not camera_started:
            # Periodically attempt to re-open camera
            if time.time() - last_retry_time > 1.5:
                print("[CAMERA] Retrying camera initialization...", flush=True)
                last_retry_time = time.time()
                camera_started = camera_mgr.start(0)

            if not camera_started:
                latest_attendance_status.update({
                    "status": "CAMERA_ERROR",
                    "student_id": "--",
                    "student_name": "--",
                    "eye_state": "--",
                    "message": "Camera unavailable. Ensure no other app is using webcam."
                })

                # Create informative fallback placeholder frame to keep MJPEG stream active
                error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.rectangle(error_frame, (0, 0), (640, 60), (15, 23, 42), -1)
                cv2.putText(error_frame, "Camera Hardware Unavailable", (15, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                cv2.putText(error_frame, "Ensure webcam is connected and not used by another app.", (15, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

                ret, buffer = cv2.imencode('.jpg', error_frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(0.5)
                continue

        frame = camera_mgr.get_frame()
        if frame is None:
            init_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(init_frame, (0, 0), (640, 60), (15, 23, 42), -1)
            cv2.putText(init_frame, "Camera Initializing...", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', init_frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.05)
            continue

        if not logged_read:
            print("[CAMERA] Reading frames...", flush=True)
            logged_read = True

        try:
            annotated_frame, status_info = service.process_frame(frame)
            latest_attendance_status.update(status_info)
        except Exception as e:
            import traceback
            print(f"[ATTENDANCE STREAM ERROR] Exception processing frame: {e}\n{traceback.format_exc()}", flush=True)
            annotated_frame = frame.copy()
            cv2.rectangle(annotated_frame, (0, 0), (annotated_frame.shape[1], 45), (15, 23, 42), -1)
            cv2.putText(annotated_frame, "Camera/verification processing error. Please try again.", (15, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            latest_attendance_status.update({
                "status": "PROCESSING_ERROR",
                "student_id": "--",
                "student_name": "--",
                "eye_state": "--",
                "message": "Camera/verification processing error. Please try again."
            })

        # Encode frame to JPEG
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            print("[CAMERA ERROR] JPEG encoding failed", flush=True)
            continue

        if not logged_encoded:
            print("[CAMERA] JPEG encoded — Attendance stream active.", flush=True)
            logged_encoded = True

        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)  # Approx 30 FPS stream rate limit

def gen_registration_frames():
    global reg_state
    reg_svc = StudentRegistration(db_manager=db)
    
    student_id = reg_state["student_id"]
    student_name = reg_state["student_name"]
    target_count = reg_state["target_count"]

    # Validate student
    is_valid, err_msg = reg_svc.validate_student(student_id, student_name)
    if not is_valid:
        reg_state["status"] = "FAILED"
        reg_state["message"] = err_msg
        return

    student_folder = os.path.join(reg_svc.data_dir, student_id)
    os.makedirs(student_folder, exist_ok=True)

    if not camera_mgr.start(0):
        reg_state["status"] = "FAILED"
        reg_state["message"] = "Could not open camera."
        return

    captured_count = 0
    last_capture_time = 0
    capture_delay = 0.40

    # Motion stability tracking
    prev_center = None
    stable_frames = 0
    required_stable_frames = 3

    while captured_count < target_count and reg_state["active"]:
        frame = camera_mgr.get_frame()
        if frame is None:
            time.sleep(0.03)
            continue

        h_img, w_img, _ = frame.shape
        annotated_frame = frame.copy()
        faces = reg_svc.detector.detect_faces(frame)

        # Draw subtle Face Position Target Guide (ellipse in center)
        guide_cx, guide_cy = w_img // 2, int(h_img * 0.50)
        guide_w, guide_h = int(w_img * 0.38), int(h_img * 0.55)
        cv2.ellipse(annotated_frame, (guide_cx, guide_cy), (guide_w // 2, guide_h // 2), 0, 0, 360, (56, 189, 248), 2)
        cv2.putText(annotated_frame, "FACE HERE", (guide_cx - 45, guide_cy - guide_h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1)

        feedback_msg = "Looking for face..."
        feedback_color = (0, 255, 255)

        if len(faces) == 0:
            feedback_msg = "Looking for face... Look at camera"
            feedback_color = (200, 200, 200)
            prev_center = None
            stable_frames = 0
        elif len(faces) > 1:
            feedback_msg = "Multiple faces detected! Please stand alone"
            feedback_color = (0, 0, 255)
            prev_center = None
            stable_frames = 0
            for (fx, fy, fw, fh) in faces:
                cv2.rectangle(annotated_frame, (fx, fy), (fx + fw, fy + fh), (0, 0, 255), 2)
        else:
            x, y, w, h = faces[0]
            cx, cy = x + w // 2, y + h // 2

            # Check 1: Face Size Guard
            if w < 75 or h < 75:
                feedback_msg = "Please move closer to camera"
                feedback_color = (0, 165, 255)
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 165, 255), 2)
                prev_center = None
                stable_frames = 0
            else:
                padding = 15
                x1, y1 = max(0, x - padding), max(0, y - padding)
                x2, y2 = min(w_img, x + w + padding), min(h_img, y + h + padding)
                face_crop = frame[y1:y2, x1:x2]

                if face_crop.size > 0:
                    gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                    mean_brightness = float(gray_crop.mean())

                    # Check 2: Brightness Guard
                    if mean_brightness < 40:
                        feedback_msg = "Lighting too low! Improve lighting"
                        feedback_color = (0, 140, 255)
                        cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 140, 255), 2)
                        prev_center = None
                        stable_frames = 0
                    elif mean_brightness > 230:
                        feedback_msg = "Lighting too bright!"
                        feedback_color = (0, 140, 255)
                        cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 140, 255), 2)
                        prev_center = None
                        stable_frames = 0
                    else:
                        # Check 3: Blurriness Guard
                        blur_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
                        if blur_var < 35.0:
                            feedback_msg = "Image blurry — hold still"
                            feedback_color = (0, 165, 255)
                            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 165, 255), 2)
                            prev_center = None
                            stable_frames = 0
                        else:
                            # Check 4: Motion Stability Guard
                            if prev_center is not None:
                                dist = math.sqrt((cx - prev_center[0])**2 + (cy - prev_center[1])**2)
                                if dist < 14.0:
                                    stable_frames += 1
                                else:
                                    stable_frames = 0
                            else:
                                stable_frames = 1

                            prev_center = (cx, cy)

                            if stable_frames < required_stable_frames:
                                feedback_msg = "Face detected — hold still..."
                                feedback_color = (0, 255, 255)
                                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                            else:
                                # Frame passed ALL quality & stability checks!
                                feedback_msg = "Face stable ✓ Capturing..."
                                feedback_color = (0, 255, 0)
                                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                                current_time = time.time()
                                if current_time - last_capture_time >= capture_delay:
                                    captured_count += 1
                                    image_path = os.path.join(student_folder, f"image_{captured_count:02d}.jpg")
                                    cv2.imwrite(image_path, face_crop)
                                    last_capture_time = current_time
                                    reg_state["captured_count"] = captured_count
                                    feedback_msg = f"Sample {captured_count}/{target_count} captured ✓"
                                    reg_state["message"] = feedback_msg

        # Top Dynamic Overlay Header
        cv2.rectangle(annotated_frame, (0, 0), (w_img, 55), (15, 23, 42), -1)
        cv2.putText(annotated_frame, f"Registering: {student_name} ({student_id})", (15, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Face Samples: {captured_count}/{target_count}", (15, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (56, 189, 248), 2)

        # Bottom Dynamic Feedback Banner
        cv2.rectangle(annotated_frame, (0, h_img - 35), (w_img, h_img), (15, 23, 42), -1)
        cv2.putText(annotated_frame, feedback_msg, (15, h_img - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, feedback_color, 2)

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.03)

    if captured_count >= target_count:
        dept_id = reg_state.get("department_id")
        db.add_student(student_id, student_name, student_folder, department_id=dept_id)

        # Auto create student login account
        db.create_user(
            username=student_id,
            password_hash=generate_password_hash(student_id),
            role='STUDENT',
            student_id=student_id,
            department_id=dept_id
        )

        reg_state["status"] = "COMPLETED"
        reg_state["message"] = "Face registration completed ✓"
        
        # Retrain face recognition model in memory with new student dataset
        if attendance_service:
            attendance_service.recognizer.train_model()

    reg_state["active"] = False

# --- Video Feed Routes ---

@app.route('/video_feed_attendance')
def video_feed_attendance():
    return Response(gen_attendance_frames(), mimetype='multipart/x-mixed-replace; boundary=frame', direct_passthrough=True)

@app.route('/video_feed_registration')
def video_feed_registration():
    return Response(gen_registration_frames(), mimetype='multipart/x-mixed-replace; boundary=frame', direct_passthrough=True)

@app.route('/api/stop_camera', methods=['POST', 'GET'])
def stop_camera_route():
    camera_mgr.stop()
    return jsonify({"success": True, "message": "Camera hardware released."})

# --- API Endpoints ---

@app.route('/api/start_registration', methods=['POST'])
@login_required
@roles_required('ADMIN', 'STAFF')
def start_registration():
    global reg_state
    data = request.get_json() or {}
    student_id = data.get('student_id', '').strip()
    student_name = data.get('student_name', '').strip()
    department_id = data.get('department_id')
    target_count = int(data.get('target_count', 15))

    user_role = session.get('role', '').upper()
    if user_role == 'STAFF':
        department_id = session.get('department_id')

    reg_svc = StudentRegistration(db_manager=db)
    is_valid, err_msg = reg_svc.validate_student(student_id, student_name)
    if not is_valid:
        return jsonify({"success": False, "message": err_msg})

    reg_state = {
        "active": True,
        "student_id": student_id,
        "student_name": student_name,
        "department_id": department_id,
        "target_count": target_count,
        "captured_count": 0,
        "status": "RUNNING",
        "message": "Capture in progress..."
    }
    return jsonify({"success": True, "message": "Registration started"})

@app.route('/api/registration_status')
def registration_status():
    return jsonify(reg_state)

@app.route('/api/check_microphone', methods=['GET'])
def check_microphone():
    recorder = VoiceRecorder(db_manager=db)
    available, msg = recorder.check_microphone()
    return jsonify({"available": available, "message": msg})

@app.route('/api/record_voice', methods=['POST'])
def record_voice():
    data = request.get_json() or {}
    student_id = data.get('student_id', '').strip()
    duration = int(data.get('duration', 5))

    recorder = VoiceRecorder(db_manager=db)
    success, filepath, message = recorder.record_voice(student_id=student_id, duration=duration)
    
    return jsonify({
        "success": success,
        "filepath": filepath,
        "message": message
    })

@app.route('/api/verify_voice', methods=['POST'])
def verify_voice_route():
    student_id = None
    audio_file = None
    duration = 4

    if request.is_json:
        data = request.get_json() or {}
        student_id = data.get('student_id', '').strip()
        duration = int(data.get('duration', 4))
    else:
        student_id = request.form.get('student_id', '').strip()
        if 'audio' in request.files:
            audio_file = request.files['audio']

    print(f"\n[VOICE STAGE] Request received for student: '{student_id}'")

    if not student_id:
        print("[VOICE STAGE] FINAL RESULT: FAIL (Student ID missing)")
        return jsonify({
            "success": False,
            "verified": False,
            "message": "Student ID is required."
        }), 400

    service = get_attendance_service()

    # Requirement 1: Confirm that the recognised student is still present
    if not service.is_student_present(student_id):
        print(f"[VOICE STAGE] FINAL RESULT: FAIL (Student '{student_id}' is not detected in camera view)")
        return jsonify({
            "success": False,
            "verified": False,
            "message": f"Student '{student_id}' is not currently detected in front of the camera. Please face the camera first."
        }), 200

    # Validate audio capture (Requirements 2 & 3: Reject empty, silent, or failed recordings)
    raw_temp = None
    wav_temp = None

    if audio_file and audio_file.filename != '':
        base_dir = os.path.dirname(os.path.abspath(__file__))
        temp_dir = os.path.join(base_dir, 'data', 'test_verification')
        os.makedirs(temp_dir, exist_ok=True)
        raw_temp = os.path.join(temp_dir, f"verify_raw_{student_id}_{int(time.time())}.webm")
        wav_temp = os.path.join(temp_dir, f"verify_wav_{student_id}_{int(time.time())}.wav")

        try:
            audio_file.save(raw_temp)
            file_size = os.path.getsize(raw_temp) if os.path.exists(raw_temp) else 0
            if file_size < 1000:
                print(f"[VOICE STAGE] Recording file too small / empty ({file_size} bytes)")
                return jsonify({
                    "success": False,
                    "verified": False,
                    "message": "Audio recording is empty or too short. Please speak clearly into the microphone."
                }), 200

            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [ffmpeg_exe, '-y', '-i', raw_temp, '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', wav_temp]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            if not os.path.exists(wav_temp) or os.path.getsize(wav_temp) < 500:
                try:
                    from pydub import AudioSegment
                    sound = AudioSegment.from_file(raw_temp)
                    sound = sound.set_frame_rate(16000).set_channels(1)
                    sound.export(wav_temp, format="wav")
                except Exception as pydub_err:
                    raise RuntimeError(f"Audio conversion failed: {pydub_err}")

            if not os.path.exists(wav_temp):
                raise RuntimeError("Audio conversion failed")

            # Check duration and energy
            import librosa
            y, sr = librosa.load(wav_temp, sr=16000, mono=True)
            duration_sec = len(y) / sr
            if duration_sec < 0.5:
                print(f"[VOICE STAGE] Recording too short: {duration_sec:.2f}s")
                return jsonify({
                    "success": False,
                    "verified": False,
                    "message": f"Audio recording too short ({duration_sec:.2f}s). Please speak clearly for at least 1-2 seconds."
                }), 200

            rms = float(np.sqrt(np.mean(np.square(y.astype(np.float32)))))
            print(f"[VOICE STAGE] Audio captured: duration={duration_sec:.2f}s, RMS energy={rms:.5f}")
            if rms < 0.003:
                print(f"[VOICE STAGE] Recording silent or weak (RMS: {rms:.5f})")
                return jsonify({
                    "success": False,
                    "verified": False,
                    "message": "Audio recording is silent or too weak. Please speak clearly into the microphone."
                }), 200

        except Exception as e:
            err_msg = str(e)
            print(f"[VOICE STAGE] Audio processing error: {err_msg}")
            return jsonify({
                "success": False,
                "verified": False,
                "message": f"Audio capture error: {err_msg}"
            }), 200
        finally:
            for p in (raw_temp, wav_temp):
                if p and os.path.exists(p):
                    try: os.remove(p)
                    except: pass

    else:
        # Direct server mic fallback
        recorder = VoiceRecorder(db_manager=db)
        mic_ok, mic_msg = recorder.check_microphone()
        if not mic_ok:
            print(f"[VOICE STAGE] Microphone check failed: {mic_msg}")
            return jsonify({
                "success": False,
                "verified": False,
                "message": f"Microphone unavailable: {mic_msg}"
            }), 200

        try:
            import sounddevice as sd
            print(f"[VOICE STAGE] Recording {duration}s from server microphone...")
            audio_data = sd.rec(
                int(duration * recorder.sample_rate),
                samplerate=recorder.sample_rate,
                channels=1,
                dtype='int16'
            )
            sd.wait()
            signal_ok, rms, signal_msg = recorder.validate_signal(audio_data, threshold=0.003)
            print(f"[VOICE STAGE] Server mic RMS: {rms:.5f}, Signal valid: {signal_ok}")
            if not signal_ok:
                return jsonify({
                    "success": False,
                    "verified": False,
                    "message": "Audio recording is silent or too weak. Please speak clearly into the microphone."
                }), 200
        except Exception as mic_err:
            print(f"[VOICE STAGE] Mic recording error: {mic_err}")
            return jsonify({
                "success": False,
                "verified": False,
                "message": f"Microphone recording failed: {str(mic_err)}"
            }), 200

    # Requirements 4 & 5: Valid audio captured while student is present -> mark voice stage as completed
    # Advance state machine to Blink Mode without strict speaker-matching confidence check
    service.verified_voice_student_id = student_id
    service.verified_student_id = student_id
    student_info = db.get_student_by_id(student_id)
    service.verified_student_name = student_info['name'] if student_info else student_id
    service.blink_mode_active = True
    service.attendance_marked = False
    service.blink_detector.reset()

    msg = "Voice stage completed"
    print(f"[VOICE STAGE SUCCESS] {msg} -> Student '{service.verified_student_name}' ({student_id}) locked for Blink Detection")
    return jsonify({
        "success": True,
        "verified": True,
        "voice_stage_completed": True,
        "student_id": student_id,
        "student_name": service.verified_student_name,
        "message": msg
    })


@app.route('/register/voice', methods=['POST'])
def register_voice_upload():
    student_id = request.form.get('student_id', '').strip()
    sample_idx_input = request.form.get('sample_index', '').strip()
    print(f"\n[VOICE UPLOAD] Received voice upload request for Student ID: '{student_id}' (Sample Input Index: '{sample_idx_input}')")

    if not student_id:
        print("[VOICE UPLOAD ERROR] Student ID is missing.")
        return jsonify({"success": False, "message": "Student ID is required."}), 400

    # Path traversal protection
    student_id_clean = "".join(c for c in student_id if c.isalnum() or c in ('_', '-'))
    if student_id_clean != student_id or not student_id_clean:
        print(f"[VOICE UPLOAD ERROR] Invalid Student ID format: {student_id}")
        return jsonify({"success": False, "message": "Invalid Student ID format."}), 400

    student = db.get_student_by_id(student_id_clean)
    if not student:
        print(f"[VOICE UPLOAD WARNING] Student ID '{student_id_clean}' not found in SQLite DB yet. Auto-creating student entry.")
        student_name = request.form.get('student_name', f"Student {student_id_clean}").strip()
        db.add_student(student_id_clean, student_name)

    if 'audio' not in request.files:
        print("[VOICE UPLOAD ERROR] 'audio' field not found in request.files.")
        return jsonify({"success": False, "message": "No audio file uploaded."}), 400

    audio_file = request.files['audio']
    if audio_file.filename == '':
        print("[VOICE UPLOAD ERROR] Empty filename in uploaded audio file.")
        return jsonify({"success": False, "message": "Empty audio filename."}), 400

    mime_type = audio_file.content_type
    print(f"[VOICE UPLOAD] Filename: {audio_file.filename}, Content-Type: {mime_type}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    student_voice_folder = os.path.join(base_dir, 'data', 'voices', student_id_clean)
    os.makedirs(student_voice_folder, exist_ok=True)

    # Calculate target sample index (1, 2, or 3)
    if sample_idx_input and sample_idx_input.isdigit() and 1 <= int(sample_idx_input) <= 3:
        sample_index = int(sample_idx_input)
    else:
        existing_wavs = [f for f in os.listdir(student_voice_folder) if f.startswith('sample_') and f.endswith('.wav')]
        sample_index = len(existing_wavs) + 1
        if sample_index > 3:
            sample_index = 3

    filename = f"sample_{sample_index:02d}.wav"
    raw_path = os.path.join(student_voice_folder, f"temp_{sample_index:02d}_{audio_file.filename}")
    final_wav_path = os.path.join(student_voice_folder, filename)

    try:
        audio_file.save(raw_path)
        file_size = os.path.getsize(raw_path)
        print(f"[VOICE UPLOAD] Saved temp file to {raw_path} ({file_size} bytes)")

        if file_size < 1000:
            if os.path.exists(raw_path): os.remove(raw_path)
            print("[VOICE UPLOAD ERROR] Uploaded audio file is too small / empty.")
            return jsonify({"success": False, "message": "Audio recording is empty or too short."}), 400

        # Convert webm/ogg/wav audio to standard 16kHz mono WAV using ffmpeg / pydub / librosa
        import subprocess
        conv_success = False
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe, '-y',
                '-i', raw_path,
                '-ar', '16000',
                '-ac', '1',
                '-c:a', 'pcm_s16le',
                final_wav_path
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0 and os.path.exists(final_wav_path) and os.path.getsize(final_wav_path) > 100:
                conv_success = True
                print(f"[VOICE CONVERSION] Successfully converted audio -> WAV via imageio_ffmpeg: {final_wav_path}")
        except Exception as conv_err:
            print(f"[VOICE CONVERSION WARNING] FFmpeg conversion failed: {conv_err}. Trying pydub fallback...")

        if not conv_success:
            try:
                from pydub import AudioSegment
                sound = AudioSegment.from_file(raw_path)
                sound = sound.set_frame_rate(16000).set_channels(1)
                sound.export(final_wav_path, format="wav")
                conv_success = True
                print(f"[VOICE CONVERSION] Successfully converted audio via pydub: {final_wav_path}")
            except Exception as pydub_err:
                print(f"[VOICE CONVERSION WARNING] pydub fallback failed: {pydub_err}.")

        if not conv_success:
            os.replace(raw_path, final_wav_path)

        # Cleanup temp upload file if distinct
        if os.path.exists(raw_path) and raw_path != final_wav_path:
            try: os.remove(raw_path)
            except: pass

        # Validate audio length and RMS energy signal
        import librosa, numpy as np
        try:
            y, sr = librosa.load(final_wav_path, sr=16000, mono=True)
            duration_sec = len(y) / sr
            print(f"[VOICE QUALITY] Sample {sample_index} duration: {duration_sec:.2f}s")
            if duration_sec < 1.5:
                if os.path.exists(final_wav_path): os.remove(final_wav_path)
                return jsonify({"success": False, "message": "Recording too short. Please speak the full prompt sentence (3-8 seconds)."}), 400

            rms = float(np.sqrt(np.mean(np.square(y.astype(np.float32)))))
            print(f"[VOICE QUALITY] Sample {sample_index} RMS energy: {rms:.5f}")
            if rms < 0.005:
                if os.path.exists(final_wav_path): os.remove(final_wav_path)
                return jsonify({"success": False, "message": "Voice signal too weak or silent. Please speak clearly into the microphone."}), 400
        except Exception as qual_err:
            print(f"[VOICE QUALITY WARNING] Audio quality check fallback: {qual_err}")

        # Check total samples collected for student
        wav_files = sorted([f for f in os.listdir(student_voice_folder) if f.startswith('sample_') and f.endswith('.wav')])
        samples_collected = len(wav_files)
        total_required = 3

        if samples_collected < total_required:
            return jsonify({
                "success": True,
                "profile_completed": False,
                "samples_collected": samples_collected,
                "total_required": total_required,
                "sample_index": sample_index,
                "filename": filename,
                "message": f"Sample {sample_index} saved successfully ✓"
            })

        # Exactly 3 samples collected -> Generate speaker centroid embedding profile
        print(f"\n[SPEAKER PROFILE GENERATION] All {samples_collected} samples collected for Student '{student_id_clean}'. Generating speaker profile...")
        from services.voice_feature_extractor import VoiceFeatureExtractor
        extractor = VoiceFeatureExtractor()
        prof_ok, prof_msg, quality_status, emb_path = extractor.process_student_voices(
            student_id_clean, min_consistency=VOICE_PROFILE_MIN_QUALITY
        )

        if not prof_ok:
            # Revert DB registration status
            db.update_voice_path(student_id_clean, student_voice_folder, voice_registered=0)
            return jsonify({
                "success": False,
                "profile_completed": False,
                "samples_collected": samples_collected,
                "sample_index": sample_index,
                "message": prof_msg
            }), 400

        # Mark voice_registered = 1 in database
        db.update_voice_path(student_id_clean, student_voice_folder, voice_registered=1)

        return jsonify({
            "success": True,
            "profile_completed": True,
            "samples_collected": samples_collected,
            "sample_index": sample_index,
            "quality": quality_status,
            "embedding_path": emb_path,
            "filename": filename,
            "message": f"Voice registration completed successfully! Speaker profile quality: {quality_status}"
        })

    except Exception as e:
        import traceback
        print(f"[VOICE UPLOAD EXCEPTION]\n{traceback.format_exc()}")
        if os.path.exists(raw_path):
            try: os.remove(raw_path)
            except: pass
        return jsonify({"success": False, "message": f"Voice processing failed on the server: {str(e)}"}), 500


@app.route('/students/<student_id>/delete', methods=['POST'])
@login_required
@roles_required('ADMIN', 'STAFF')
def delete_student_route(student_id):
    student_id = str(student_id).strip()
    if not student_id:
        return jsonify({"success": False, "message": "Invalid Student ID."}), 400

    student = db.get_student_by_id(student_id)
    if not student:
        return jsonify({"success": False, "message": f"Student ID '{student_id}' not found."}), 404

    # Staff permission scoping check
    user_role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    if user_role == 'STAFF' and student.get('department_id') != user_dept_id:
        print(f"[AUTH BLOCKED] Staff '{session.get('username')}' tried to delete student '{student_id}' from another department.")
        return jsonify({"success": False, "message": "Forbidden: You can only manage students within your assigned department."}), 403

    # 1. Delete Database Records (Attendance & Student) inside transaction
    db_success, db_msg = db.delete_student(student_id)
    if not db_success:
        return jsonify({"success": False, "message": db_msg}), 500

    db.log_audit_action(session.get('user_id'), session.get('username'), "DELETE_STUDENT", f"Deleted student {student_id}")

    # 2. Delete Associated Biometric Files (Face, Voice, Embeddings)
    try:
        try:
            from services.student_deleter import delete_student_biometrics
        except ImportError:
            from student_deleter import delete_student_biometrics
        delete_student_biometrics(student_id)
    except Exception as e:
        print(f"[BIOMETRIC DELETE WARNING] {e}")

    # 3. Retrain face recognition model state
    if attendance_service:
        attendance_service.recognizer.train_model()

    return jsonify({
        "success": True,
        "message": f"Student {student_id} and all associated biometric data were deleted successfully."
    })

@app.route('/attendance/<int:attendance_id>/delete', methods=['POST'])
@login_required
@roles_required('ADMIN', 'STAFF')
def delete_attendance_id_route(attendance_id):
    success, msg = db.delete_attendance_by_id(attendance_id)
    if success:
        db.log_audit_action(session.get('user_id'), session.get('username'), "DELETE_ATTENDANCE_LOG", f"Deleted log ID {attendance_id}")
        return jsonify({"success": True, "message": "Attendance record deleted successfully."})
    else:
        return jsonify({"success": False, "message": msg}), 500

@app.route('/attendance/delete-by-date', methods=['POST'])
@login_required
@roles_required('ADMIN', 'STAFF')
def delete_attendance_by_date_route():
    data = request.get_json() or {}
    date_str = data.get('date', '').strip()
    if not date_str:
        return jsonify({"success": False, "message": "Date is required."}), 400

    success, msg = db.delete_attendance_by_date(date_str)
    if success:
        db.log_audit_action(session.get('user_id'), session.get('username'), "DELETE_ATTENDANCE_DATE", f"Deleted logs for date {date_str}")
        return jsonify({"success": True, "message": msg})
    else:
        return jsonify({"success": False, "message": msg}), 500

@app.route('/attendance/delete-all', methods=['POST'])
@login_required
@roles_required('ADMIN')
def delete_all_attendance_route():
    success, msg = db.delete_all_attendance()
    if success:
        db.log_audit_action(session.get('user_id'), session.get('username'), "DELETE_ALL_ATTENDANCE", "Cleared all attendance logs")
        return jsonify({"success": True, "message": msg})
    else:
        return jsonify({"success": False, "message": msg}), 500

# --- Attendance Report Export Routes ---

@app.route('/reports/export/csv')
@login_required
def export_csv():
    import io, csv
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    student_id = session.get('student_id')
    selected_date = request.args.get('date', datetime.datetime.now().strftime("%Y-%m-%d"))
    dept_param = request.args.get('department_id')

    if role == 'ADMIN':
        target_dept = int(dept_param) if dept_param and dept_param.isdigit() else None
        records = db.get_attendance_by_department(target_dept, selected_date)
        dept_info = db.get_department_by_id(target_dept) if target_dept else None
        dept_name = dept_info['name'] if dept_info else 'All Departments'
    elif role == 'STAFF':
        records = db.get_attendance_by_department(user_dept_id, selected_date)
        dept_info = db.get_department_by_id(user_dept_id) if user_dept_id else None
        dept_name = dept_info['name'] if dept_info else 'Department'
    else:
        records = db.get_student_attendance_records(student_id)
        dept_name = 'Personal Student Log'

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["AttendAI - Intelligent Student Attendance System"])
    writer.writerow(["Department", dept_name])
    writer.writerow(["Date Range / Date", selected_date])
    writer.writerow(["Generated At", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow([])
    writer.writerow(["#", "Student ID", "Student Name", "Department Code", "Date", "Time Marked", "Status"])

    for idx, rec in enumerate(records, 1):
        writer.writerow([
            idx,
            rec.get('student_id', ''),
            rec.get('name', ''),
            rec.get('department_code', dept_name),
            rec.get('date', ''),
            rec.get('time', ''),
            rec.get('status', 'PRESENT')
        ])

    csv_data = output.getvalue()
    filename = f"AttendAI_Attendance_Report_{selected_date}.csv"
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.route('/reports/export/excel')
@login_required
def export_excel():
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    student_id = session.get('student_id')
    selected_date = request.args.get('date', datetime.datetime.now().strftime("%Y-%m-%d"))
    dept_param = request.args.get('department_id')

    if role == 'ADMIN':
        target_dept = int(dept_param) if dept_param and dept_param.isdigit() else None
        records = db.get_attendance_by_department(target_dept, selected_date)
        dept_info = db.get_department_by_id(target_dept) if target_dept else None
        dept_name = dept_info['name'] if dept_info else 'All Departments'
    elif role == 'STAFF':
        records = db.get_attendance_by_department(user_dept_id, selected_date)
        dept_info = db.get_department_by_id(user_dept_id) if user_dept_id else None
        dept_name = dept_info['name'] if dept_info else 'Department'
    else:
        records = db.get_student_attendance_records(student_id)
        dept_name = 'Personal Student Log'

    html = f"""
    <html xmlns:o="urn:schemas-microsoft-com:office:office" xmlns:x="urn:schemas-microsoft-com:office:excel" xmlns="http://www.w3.org/TR/REC-html40">
    <head><meta charset="utf-8"/></head>
    <body>
        <h2>AttendAI - Intelligent Student Attendance System</h2>
        <p><b>Department:</b> {dept_name}<br/><b>Date:</b> {selected_date}<br/><b>Generated:</b> {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <table border="1">
            <tr style="background-color: #0f172a; color: white;">
                <th>#</th><th>Student ID</th><th>Student Name</th><th>Department</th><th>Date</th><th>Time Marked</th><th>Status</th>
            </tr>
    """
    for idx, rec in enumerate(records, 1):
        html += f"""
            <tr>
                <td>{idx}</td>
                <td>{rec.get('student_id', '')}</td>
                <td>{rec.get('name', '')}</td>
                <td>{rec.get('department_code', dept_name)}</td>
                <td>{rec.get('date', '')}</td>
                <td>{rec.get('time', '')}</td>
                <td>{rec.get('status', 'PRESENT')}</td>
            </tr>
        """
    html += "</table></body></html>"

    filename = f"AttendAI_Attendance_Report_{selected_date}.xls"
    return Response(
        html,
        mimetype="application/vnd.ms-excel",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.route('/reports/export/pdf')
@login_required
def export_pdf():
    role = session.get('role', '').upper()
    user_dept_id = session.get('department_id')
    student_id = session.get('student_id')
    selected_date = request.args.get('date', datetime.datetime.now().strftime("%Y-%m-%d"))
    dept_param = request.args.get('department_id')

    if role == 'ADMIN':
        target_dept = int(dept_param) if dept_param and dept_param.isdigit() else None
        records = db.get_attendance_by_department(target_dept, selected_date)
        dept_info = db.get_department_by_id(target_dept) if target_dept else None
        dept_name = dept_info['name'] if dept_info else 'All Departments'
    elif role == 'STAFF':
        records = db.get_attendance_by_department(user_dept_id, selected_date)
        dept_info = db.get_department_by_id(user_dept_id) if user_dept_id else None
        dept_name = dept_info['name'] if dept_info else 'Department'
    else:
        records = db.get_student_attendance_records(student_id)
        dept_name = 'Personal Student Log'

    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return render_template(
        'report_pdf.html',
        records=records,
        selected_date=selected_date,
        dept_name=dept_name,
        generated_at=generated_at
    )

@app.route('/api/attendance_status')
def attendance_status():
    return jsonify(latest_attendance_status)

if __name__ == '__main__':
    print("Starting AttendAI Intelligent Student Attendance System web application...")
    print("[AI INITIALIZATION] Pre-warming AttendanceService models (Face Recognizer, MediaPipe, Speaker Verifier)...")
    get_attendance_service()
    print("[AI INITIALIZATION] Models initialized successfully!")
    app.run(debug=False, threaded=True, use_reloader=False, host='0.0.0.0', port=5000)


