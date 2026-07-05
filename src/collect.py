import concurrent.futures
import csv
import os

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
IMAGE_DATASET_PATH = "data/camera_dataset"
OUTPUT_CSV = "data/landmarks.csv"
MAX_IMAGES_PER_LABEL = 500
NORMALIZATION_EPSILON = 1e-6


def _image_sort_key(filename):
    stem, _ = os.path.splitext(filename)
    parts = stem.split("_")
    if parts and parts[-1].isdigit():
        return (0, int(parts[-1]))
    return (1, stem)


def _create_detector():
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def _normalize_row(row):
    points = row.reshape(21, 3)
    scale = np.max(np.linalg.norm(points[1:], axis=1))
    if scale < NORMALIZATION_EPSILON:
        scale = 1.0
    return (row / scale).astype(np.float32)


def process_label(label):
    """Convert up to MAX_IMAGES_PER_LABEL images from one label folder into CSV rows."""
    label_path = os.path.join(IMAGE_DATASET_PATH, label)
    if not os.path.isdir(label_path):
        return []

    detector = _create_detector()
    print(f"Processing class: {label}...")

    rows = []
    image_names = sorted(
        [name for name in os.listdir(label_path) if name.lower().endswith(".jpg")],
        key=_image_sort_key,
    )

    for img_name in image_names[:MAX_IMAGES_PER_LABEL]:
        img_path = os.path.join(label_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result = detector.detect(mp_image)

        if not result.hand_landmarks:
            continue

        lm_list = result.hand_landmarks[0]
        wrist = lm_list[0]
        row = []
        for point in lm_list:
            row.extend([
                round(point.x - wrist.x, 6),
                round(point.y - wrist.y, 6),
                round(point.z - wrist.z, 6),
            ])
        rows.append([label] + _normalize_row(np.array(row, dtype=np.float32)).tolist())

    print(f"  Finished {label}: {len(rows)} landmarks processed.")
    return rows


def process_images_to_csv():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    if not os.path.exists(IMAGE_DATASET_PATH):
        print(f"Dataset path {IMAGE_DATASET_PATH} not found.")
        return

    labels = sorted(
        [name for name in os.listdir(IMAGE_DATASET_PATH) if os.path.isdir(os.path.join(IMAGE_DATASET_PATH, name))]
    )

    print(f"Found {len(labels)} labels in {IMAGE_DATASET_PATH}.")
    print(f"Starting multiprocessing across {os.cpu_count()} cores...")

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ["x", "y", "z"]]
        writer.writerow(header)

        with concurrent.futures.ProcessPoolExecutor() as executor:
            for result_rows in executor.map(process_label, labels):
                if result_rows:
                    writer.writerows(result_rows)

    print(f"Data collection complete! Saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    process_images_to_csv()