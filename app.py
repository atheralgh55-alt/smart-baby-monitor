from flask import Flask, render_template, jsonify, request, Response
import cv2
import smtplib
from email.message import EmailMessage
import os
import ssl
import threading
import time

from darkness_module import detect_darkness

app = Flask(__name__)

# Load environment variables from a local .env file if present
if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(
                    key.strip(),
                    value.strip().strip('"').strip("'")
                )

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465

SENDER_EMAIL = os.environ.get("MONITOR_SENDER_EMAIL", "").strip()
SENDER_APP_PASSWORD = os.environ.get("MONITOR_APP_PASSWORD", "").strip()

notification_config = {
    "parent_email": "",
    "email_enabled": False
}

sent_alert_flags = {
    "dark_alert": False,
    "crying": False,
    "absence": False
}

runtime_state = {
    "camera_active": False,
    "status": "NORMAL",
    "brightness": 0.0,
    "crying": False,
    "child_detected": True,
    "checking_presence": False
}

camera = None
camera_thread = None
latest_frame = None
latest_jpeg = None

alert_lock = threading.Lock()
state_lock = threading.Lock()
frame_lock = threading.Lock()


def set_crying_state(is_crying: bool):
    with state_lock:
        runtime_state["crying"] = bool(is_crying)


def set_presence_state(child_detected: bool, checking_presence: bool = False):
    with state_lock:
        runtime_state["child_detected"] = bool(child_detected)
        runtime_state["checking_presence"] = bool(checking_presence)


def camera_worker():
    global camera, latest_frame, latest_jpeg

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        with state_lock:
            runtime_state["camera_active"] = False
        print("[Camera Warning]: Could not open camera index 0.")
        return

    with state_lock:
        runtime_state["camera_active"] = True

    while True:
        success, frame = camera.read()
        if not success or frame is None:
            with state_lock:
                runtime_state["camera_active"] = False
            time.sleep(0.2)
            continue

        dark_res = detect_darkness(frame)
        encoded, buffer = cv2.imencode(".jpg", frame)

        with frame_lock:
            latest_frame = frame.copy()
            if encoded:
                latest_jpeg = buffer.tobytes()

        with state_lock:
            runtime_state["camera_active"] = True
            runtime_state["status"] = str(dark_res.get("status", "NORMAL")).upper()
            runtime_state["brightness"] = dark_res.get("brightness", 0.0)

        time.sleep(0.05)


def start_camera_once():
    global camera_thread
    if camera_thread is None or not camera_thread.is_alive():
        camera_thread = threading.Thread(target=camera_worker, daemon=True)
        camera_thread.start()


def get_detection_state():
    start_camera_once()
    with state_lock:
        return dict(runtime_state)


def send_alert_email(subject, body_text):
    recipient = notification_config.get("parent_email", "").strip()
    sender = os.environ.get("MONITOR_SENDER_EMAIL", "").strip() or SENDER_EMAIL
    app_password = os.environ.get("MONITOR_APP_PASSWORD", "").strip() or SENDER_APP_PASSWORD

    if not notification_config.get("email_enabled"):
        return False, "Email notifications are disabled."

    if not recipient:
        return False, "Parent email is not set."

    if not sender or not app_password:
        return False, "Server email environment variables are not configured."

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(body_text)

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, context=context, timeout=15) as server:
            server.login(sender, app_password)
            server.send_message(msg)
        return True, "Email sent successfully."
    except Exception as e:
        return False, str(e)


def _dispatch_background_alert(flag_key, subject, body_text):
    ok, err_msg = send_alert_email(subject, body_text)
    with alert_lock:
        if ok:
            sent_alert_flags[flag_key] = True
            print(f"[Email Alert Sent - {flag_key}]")
        else:
            sent_alert_flags[flag_key] = False
            print(f"[Email Alert Skipped/Failed - {flag_key}]: {err_msg}")


def _queue_alert_if_needed(flag_key, condition_met, subject, body_text):
    with alert_lock:
        if not condition_met:
            sent_alert_flags[flag_key] = False
            return

        if sent_alert_flags[flag_key]:
            return

        sent_alert_flags[flag_key] = True

    worker = threading.Thread(
        target=_dispatch_background_alert,
        args=(flag_key, subject, body_text),
        daemon=True
    )
    worker.start()


def handle_email_alerts(state):
    camera_active = bool(state.get("camera_active", False))
    dark_status = str(state.get("status", "NORMAL")).upper()

    is_dark_alert = camera_active and (dark_status == "DARK ALERT")
    _queue_alert_if_needed(
        "dark_alert",
        is_dark_alert,
        "Smart Baby Monitor Alert: DARK ALERT",
        f"Attention Required: Prolonged low lighting detected (brightness: {state.get('brightness', 0)})."
    )

    is_crying = bool(state.get("crying", False))
    _queue_alert_if_needed(
        "crying",
        is_crying,
        "Smart Baby Monitor Alert: Crying Detected",
        "Attention Required: Crying sound has been detected."
    )

    is_absent = (
        camera_active
        and not bool(state.get("child_detected", True))
        and not bool(state.get("checking_presence", False))
    )
    _queue_alert_if_needed(
        "absence",
        is_absent,
        "Smart Baby Monitor Alert: Child Not Detected",
        "Attention Required: Child has not been detected for the required period."
    )


@app.route("/")
def home():
    start_camera_once()
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    start_camera_once()

    def generate():
        while True:
            with frame_lock:
                frame_bytes = latest_jpeg

            if frame_bytes is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )
            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/status")
def system_status():
    state = get_detection_state()
    normalized_dark_state = "DARK_ALERT" if state["status"] == "DARK ALERT" else state["status"]
    payload = {
        "camera_active": state["camera_active"],
        "status": state["status"],
        "darkness_state": normalized_dark_state,
        "darkness": state["status"] == "DARK ALERT",
        "brightness": state["brightness"],
        "crying": state["crying"],
        "child_detected": state["child_detected"],
        "checking_presence": state["checking_presence"]
    }

    handle_email_alerts(payload)
    return jsonify(payload)


@app.route("/api/update-state", methods=["POST"])
def update_state():
    data = request.get_json(silent=True) or {}
    with state_lock:
        for key in ["camera_active", "status", "brightness", "crying", "child_detected", "checking_presence"]:
            if key in data:
                runtime_state[key] = data[key]
        current = dict(runtime_state)
    return jsonify({"status": "updated", "state": current})


@app.route("/api/email-settings", methods=["GET", "POST"])
def email_settings():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        notification_config["parent_email"] = str(data.get("parent_email", "")).strip()
        notification_config["email_enabled"] = bool(data.get("email_enabled", False))
        return jsonify({"status": "saved", **notification_config})
    return jsonify(notification_config)


@app.route("/api/test-email", methods=["POST"])
def test_email():
    data = request.get_json(silent=True) or {}
    parent_email = str(data.get("parent_email", "")).strip()
    if not parent_email:
        return jsonify({"ok": False, "message": "Please enter an email address first."}), 400

    notification_config["parent_email"] = parent_email
    notification_config["email_enabled"] = True

    ok, msg = send_alert_email(
        "Smart Baby Monitor: Test Alert Notification",
        "This is a test notification from Smart Baby Monitoring System."
    )
    if ok:
        return jsonify({"ok": True, "message": msg})
    return jsonify({"ok": False, "message": msg}), 400


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)