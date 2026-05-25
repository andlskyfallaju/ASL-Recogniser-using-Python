import os
import numpy as np
import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CLIPS_ROOT = "data/clips"
OUTPUT_PATH = "data/sequence_data.npz"
MODEL_PATH = "models/hand_landmarker.task"
SEQUENCE_LENGTH = 20

def normalize_landmarks(landmarks):
    points = np.array(landmarks, dtype=np.float32)
    points = points - points[0]

    max_value = np.max(np.abs(points))
    if max_value != 0:
        points = points / max_value

    return points.flatten()

if not os.path.exists(CLIPS_ROOT):
    raise FileNotFoundError(f"Missing clips folder: {CLIPS_ROOT}")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

X = []
y = []

with vision.HandLandmarker.create_from_options(options) as landmarker:
    for label in sorted(os.listdir(CLIPS_ROOT)):
        label_dir = os.path.join(CLIPS_ROOT, label)
        if not os.path.isdir(label_dir):
            continue

        print(f"Processing class: {label}")
        saved_for_class = 0

        for clip_name in sorted(os.listdir(label_dir)):
            clip_dir = os.path.join(label_dir, clip_name)
            if not os.path.isdir(clip_dir):
                continue

            frame_files = sorted(
                [f for f in os.listdir(clip_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            )

            sequence = []

            for frame_file in frame_files:
                frame_path = os.path.join(clip_dir, frame_file)
                image_bgr = cv2.imread(frame_path)
                if image_bgr is None:
                    continue

                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

                result = landmarker.detect(mp_image)

                if not result.hand_landmarks:
                    sequence = []
                    break

                hand_landmarks = result.hand_landmarks[0]
                coords = [[lm.x, lm.y] for lm in hand_landmarks]
                features = normalize_landmarks(coords)
                sequence.append(features)

            if len(sequence) == SEQUENCE_LENGTH:
                X.append(sequence)
                y.append(label)
                saved_for_class += 1

        print(f"  Saved {saved_for_class} usable clips")

if not X:
    raise ValueError("No usable sequences found.")

X = np.array(X, dtype=np.float32)
y = np.array(y)

os.makedirs("data", exist_ok=True)
np.savez(OUTPUT_PATH, X=X, y=y)

print(f"\nSaved dataset to {OUTPUT_PATH}")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")