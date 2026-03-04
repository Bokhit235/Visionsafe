from flask import Flask, render_template, redirect, Response, send_file, request, session
import csv
import os
import subprocess
import cv2
import json
from ultralytics import YOLO
from datetime import datetime
import time
import threading
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, HRFlowable
from reportlab.platypus import Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from werkzeug.security import generate_password_hash, check_password_hash
import io
import platform

app = Flask(__name__)
app.secret_key = "visionsafe_secret_2026"

model = YOLO("runs/detect/train/weights/best.pt")
USERS_FILE = "users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)
csv_file = "violations/violations_log.csv"

if not os.path.exists("violations"):
    os.makedirs("violations")

if not os.path.exists(csv_file):
    with open(csv_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["date", "time", "type"])

last_capture_time = 0
camera = None
camera_lock = threading.Lock()
detection_active = True
camera_index = 0
def get_camera():
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(camera_index)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 15)
            time.sleep(1)
        return camera
def generate_frames():
    global last_capture_time, detection_active

    while True:
        if not detection_active:
            time.sleep(0.5)
            continue

        cam = get_camera()

        with camera_lock:
            success, frame = cam.read()

        if not success:
            time.sleep(0.1)
            continue

        try:
            results = model(frame, verbose=False)
        except Exception:
            continue

        alert = False
        detected_types = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]

                if label in ["NO-Hardhat", "NO-Mask", "NO-Safety Vest"]:
                    alert = True
                    detected_types.append(label)

        annotated_frame = results[0].plot()

        if alert:
            now = datetime.now()
            date_str = now.strftime("%Y-%m-%d")
            time_str = now.strftime("%H-%M-%S")

            cv2.putText(annotated_frame, "ALERT: SAFETY VIOLATION!",
                        (40, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 3)

            current_time = time.time()

            if current_time - last_capture_time > 3:
                last_capture_time = current_time
                filename = f"violations/violation_{date_str}_{time_str}.jpg"
                cv2.imwrite(filename, frame)

                with open(csv_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    for vtype in detected_types:
                        writer.writerow([date_str, time_str, vtype])

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' +
               frame_bytes + b'\r\n')
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username").strip()
        password = request.form.get("password")
        confirm = request.form.get("confirm_password")
        secret_code = request.form.get("secret_code").strip()

        users = load_users()

        if username in users:
            return render_template("register.html", error="Username already exists")

        if password != confirm:
            return render_template("register.html", error="Passwords do not match")

        users[username] = {
            "password": generate_password_hash(password),
            "secret_code": secret_code
        }

        save_users(users)
        return redirect("/login")

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username").strip()
        password = request.form.get("password")

        users = load_users()

        if username in users:
            stored_password = users[username]["password"]
            if stored_password == password or check_password_hash(stored_password, password):
                session["logged_in"] = True
                session["username"] = username
                return redirect("/dashboard")

        return render_template("login.html", error=True)

    return render_template("login.html", error=False)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")
@app.route("/")
def home():
    return redirect("/login")
@app.route("/dashboard")
def dashboard():
    if not session.get("logged_in"):
        return redirect("/login")

    violations = []

    if os.path.exists(csv_file):
        with open(csv_file, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                violations.append(row)

    total = len(violations)

    return render_template(
        "dashboard.html",
        total=total,
        violations=violations,
        detection_active=detection_active,
        camera_index=camera_index
    )

@app.route("/toggle")
def toggle():
    global detection_active
    detection_active = not detection_active
    return redirect("/dashboard")   # ✅ MODIFIÉ

@app.route("/switch_camera")
def switch_camera():
    global camera, camera_index

    with camera_lock:
        camera_index = 1 if camera_index == 0 else 0
        if camera:
            camera.release()
            camera = None

    return redirect("/dashboard")   # ✅ MODIFIÉ

@app.route("/reset")
def reset():
    with open(csv_file, "w") as f:
        f.write("date,time,type\n")
    return redirect("/dashboard")   # ✅ MODIFIÉ

@app.route("/open_folder")
def open_folder():
    folder_path = os.path.abspath("violations")

    system = platform.system()

    if system == "Darwin":
        subprocess.call(["open", folder_path])
    elif system == "Windows":
        os.startfile(folder_path)
    else:
        subprocess.call(["xdg-open", folder_path])

    return redirect("/dashboard")   # ✅ MODIFIÉ

@app.route('/video_feed')
def video_feed():
    if not session.get("logged_in"):
        return redirect("/login")

    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
if __name__ == "__main__":
    app.run(debug=False, port=5002, use_reloader=False, threaded=True)