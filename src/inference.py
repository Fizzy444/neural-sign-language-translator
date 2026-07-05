import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
from collections import deque, Counter
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/sign_model.keras"
ENCODER_PATH = "models/label_encoder.pkl"
HAND_MODEL_PATH = "hand_landmarker.task"

BUFFER_SIZE = 15
CONFIDENCE_THRESHOLD = 0.75
HOLD_FRAMES = 20
NORMALIZATION_EPSILON = 1e-6

# Connections for drawing the hand skeleton
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), 
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
                    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    return model, le

def extract_landmarks(frame, hands_detector):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hands_detector.detect(mp_image)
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
    if scale < NORMALIZATION_EPSILON:
        scale = 1.0
    row = row / scale
    return row, lm_list

def draw_prediction_box(frame, label, confidence, sentence):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 120), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    bar_w = int(w * confidence)
    bar_color = (0, 255, 100) if confidence > 0.85 else (0, 200, 255) if confidence > 0.65 else (0, 100, 255)
    cv2.rectangle(frame, (0, h - 8), (bar_w, h), bar_color, -1)

    cv2.putText(frame, f"{label}", (10, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
    cv2.putText(frame, f"{confidence:.0%}", (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bar_color, 2)
    cv2.putText(frame, f"> {sentence}_", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

    return frame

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

def main():
    print("Loading model...")
    model, le = load_model()
    print(f"Model loaded. Classes: {list(le.classes_)}")
    print("\nControls:")
    print("  SPACE  — add letter to sentence")
    print("  ENTER  — new word (add space)")
    print("  BKSP   — delete last character")
    print("  C      — clear sentence")
    print("  Q      — quit\n")

    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.6)
    detector = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    buffer = deque(maxlen=BUFFER_SIZE)
    sentence = ""
    last_added = ""
    hold_counter = 0
    fps_time = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        landmarks, hand_lm = extract_landmarks(frame, detector)

        current_label = "—"
        current_conf = 0.0

        if hand_lm:
            draw_landmarks(frame, hand_lm)
            probs = model.predict(landmarks.reshape(1, -1), verbose=0)[0]
            pred_idx = np.argmax(probs)
            current_conf = float(probs[pred_idx])
            current_label = le.classes_[pred_idx]

            if current_conf >= CONFIDENCE_THRESHOLD:
                buffer.append(current_label)

        stable = None
        if len(buffer) == BUFFER_SIZE:
            most_common, freq = Counter(buffer).most_common(1)[0]
            if freq >= BUFFER_SIZE * 0.7:
                stable = most_common

        if stable and stable == last_added:
            hold_counter += 1
        else:
            hold_counter = 0

        if hold_counter == HOLD_FRAMES and stable not in ["NOTHING"]:
            if stable == "SPACE":
                sentence += " "
            elif stable == "DEL":
                sentence = sentence[:-1]
            else:
                sentence += stable
            last_added = stable

        frame = draw_prediction_box(frame, current_label, current_conf, sentence[-40:])

        frame_count += 1
        if frame_count % 30 == 0:
            fps = 30 / (time.time() - fps_time)
            fps_time = time.time()
            cv2.putText(frame, f"FPS: {fps:.0f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        cv2.imshow("Sign Language to Text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            if stable and stable not in ["NOTHING", "SPACE", "DEL"]:
                sentence += stable
                print(f"Added: {stable} → '{sentence}'")
        elif key == 13:
            sentence += " "
        elif key == 8:
            sentence = sentence[:-1]
        elif key == ord("c"):
            sentence = ""
            print("Sentence cleared.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nFinal sentence: {sentence}")

if __name__ == "__main__":
    main()