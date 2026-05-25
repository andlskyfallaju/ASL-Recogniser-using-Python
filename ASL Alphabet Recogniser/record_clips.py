import os
import cv2
import time

SAVE_ROOT = "data/clips"
CLASS_NAME = "NONE"          # change this each time
NUM_CLIPS = 20
FRAMES_PER_CLIP = 20
COUNTDOWN_SECONDS = 2

class_dir = os.path.join(SAVE_ROOT, CLASS_NAME)
os.makedirs(class_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

existing = [d for d in os.listdir(class_dir) if os.path.isdir(os.path.join(class_dir, d))]
clip_index = len(existing)

print(f"Recording class: {CLASS_NAME}")
print("Press SPACE to start recording a clip.")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(frame, f"Class: {CLASS_NAME}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Saved clips: {clip_index}/{NUM_CLIPS}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, "SPACE = record clip, Q = quit", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Record Clips", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord(" ") and clip_index < NUM_CLIPS:
        for sec in range(COUNTDOWN_SECONDS, 0, -1):
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                cv2.putText(frame, f"Recording in {sec}...", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.imshow("Record Clips", frame)
                if cv2.waitKey(1000) != -1:
                    break
                else:
                    break

        clip_folder = os.path.join(class_dir, f"clip_{clip_index:03d}")
        os.makedirs(clip_folder, exist_ok=True)

        print(f"Recording {clip_folder}...")
        for frame_num in range(FRAMES_PER_CLIP):
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            display = frame.copy()
            cv2.putText(display, f"REC {frame_num + 1}/{FRAMES_PER_CLIP}", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.imshow("Record Clips", display)

            filepath = os.path.join(clip_folder, f"{frame_num:03d}.jpg")
            cv2.imwrite(filepath, frame)

            cv2.waitKey(50)

        clip_index += 1
        print(f"Saved clip {clip_index}/{NUM_CLIPS}")

        if clip_index >= NUM_CLIPS:
            print("Target number of clips reached.")

cap.release()
cv2.destroyAllWindows()