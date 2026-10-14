from flask import Flask, Response, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pickle
from collections import deque, Counter
import json
import threading

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

app = Flask(__name__)
CORS(app)

MODEL_PATH = "models/sign_model.keras"
ENCODER_PATH = "models/label_encoder.pkl"
HAND_MODEL_PATH = "hand_landmarker.task"

model = tf.keras.models.load_model(MODEL_PATH)
with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

# Initialize new HandLandmarker tasks API
base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.6)
detector = vision.HandLandmarker.create_from_options(options)

# Connections for drawing the hand skeleton
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), 
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
                    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

state = {
    "label": "—",
    "confidence": 0.0,
    "sentence": "",
    "buffer": deque(maxlen=15),
    "last_added": "",
    "hold_counter": 0,
    "lock": threading.Lock()
}

cap = cv2.VideoCapture(0)

def extract_landmarks(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None, None
    lm_list = result.hand_landmarks[0]
    wrist = lm_list[0]
    row = np.array([
        coord
        for point in lm_list
        for coord in [point.x - wrist.x, point.y - wrist.y, point.z - wrist.z]
    ], dtype=np.float32)
    points = row.reshape(21, 3)
    scale = np.max(np.linalg.norm(points[1:], axis=1))
    if scale < 1e-6:
        scale = 1.0
    row = row / scale
    return row, lm_list

def draw_landmarks(frame, lm_list):
    h, w, _ = frame.shape
    for connection in HAND_CONNECTIONS:
        p1 = lm_list[connection[0]]
        p2 = lm_list[connection[1]]
        x1, y1 = int(p1.x * w), int(p1.y * h)
        x2, y2 = int(p2.x * w), int(p2.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
    for point in lm_list:
        x, y = int(point.x * w), int(point.y * h)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

def gen_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        landmarks, hand_lm = extract_landmarks(frame)

        with state["lock"]:
            if hand_lm:
                draw_landmarks(frame, hand_lm)
                probs = model.predict(landmarks.reshape(1, -1), verbose=0)[0]
                idx = np.argmax(probs)
                conf = float(probs[idx])
                label = le.classes_[idx]
                state["label"] = label
                state["confidence"] = conf
                if conf >= 0.75:
                    state["buffer"].append(label)
            else:
                state["label"] = "—"
                state["confidence"] = 0.0

        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/state")
def get_state():
    with state["lock"]:
        buf = list(state["buffer"])
        stable = None
        if len(buf) >= 10:
            most_common, freq = Counter(buf).most_common(1)[0]
            if freq >= 7:
                stable = most_common

        if stable and stable == state["last_added"]:
            state["hold_counter"] += 1
        else:
            state["hold_counter"] = 0

        if state["hold_counter"] == 20 and stable and stable != "NOTHING":
            if stable == "SPACE":
                state["sentence"] += " "
            elif stable == "DEL":
                state["sentence"] = state["sentence"][:-1]
            else:
                state["sentence"] += stable
            state["last_added"] = stable

        return jsonify({
            "label": state["label"],
            "confidence": round(state["confidence"] * 100, 1),
            "sentence": state["sentence"],
            "stable": stable
        })

@app.route("/clear", methods=["POST"])
def clear():
    with state["lock"]:
        state["sentence"] = ""
        state["buffer"].clear()
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)