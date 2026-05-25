import cv2
import time
import numpy as np
import mediapipe as mp
from collections import deque, Counter
from tensorflow import keras
from PIL import Image, ImageDraw, ImageFont

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SEQUENCE_MODEL_PATH = "models/sign_sequence_model.keras"
LABELS_PATH = "models/labels.txt"
HAND_MODEL_PATH = "models/hand_landmarker.task"

SEQUENCE_LENGTH = 20
FEATURES_PER_FRAME = 42
CONFIDENCE_THRESHOLD = 0.90
PREDICTION_BUFFER_SIZE = 8
HOLD_TIME = 1.0

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

CAMERA_WIDTH = 760
GUI_WIDTH = WINDOW_WIDTH - CAMERA_WIDTH

FLASH_DURATION = 0.7

COLOR_BG = (18, 18, 18)
COLOR_CARD = (36, 36, 36)
COLOR_BORDER = (110, 110, 110)
COLOR_WHITE = (250, 250, 250)
COLOR_SOFT = (230, 230, 230)
COLOR_GREEN = (0, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_PURPLE = (255, 0, 255)
COLOR_FLASH = (0, 200, 255)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

model = keras.models.load_model(SEQUENCE_MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f.readlines()]


def normalize_landmarks(landmarks):
    points = np.array(landmarks, dtype=np.float32)
    points = points - points[0]
    max_value = np.max(np.abs(points))
    if max_value != 0:
        points = points / max_value
    return points.flatten()


def load_font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]

    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue

    return ImageFont.load_default()


def draw_text_pil(img, text, x, y, size=32, color=(255, 255, 255), bold=False):
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    draw = ImageDraw.Draw(pil_img)
    font = load_font(size, bold=bold)
    draw.text((x, y), text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def wrap_text_for_pil(text, max_width, font):
    words = text.split(" ")
    lines = []
    current_line = ""

    for word in words:
        test_line = word if current_line == "" else current_line + " " + word
        bbox = font.getbbox(test_line)
        text_width = bbox[2] - bbox[0]

        if text_width <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word

    if current_line:
        lines.append(current_line)

    return lines


def draw_wrapped_text_pil(img, text, x, y, max_width, size=32,
                          color=(0, 255, 255), bold=False, line_spacing=14,
                          max_lines=5):
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_img)
    draw = ImageDraw.Draw(pil_img)
    font = load_font(size, bold=bold)

    lines = wrap_text_for_pil(text, max_width, font)
    lines = lines[-max_lines:]

    bbox = font.getbbox("Ay")
    line_height = (bbox[3] - bbox[1]) + line_spacing

    for i, line in enumerate(lines):
        draw.text((x, y + i * line_height), line, font=font, fill=color)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def draw_progress_bar(frame, x, y, width, height, progress, label="Confirming"):
    progress = max(0.0, min(1.0, progress))

    frame = draw_text_pil(frame, label, x, y - 34, size=24, color=COLOR_WHITE, bold=True)

    cv2.rectangle(frame, (x, y), (x + width, y + height), COLOR_BORDER, 2)

    fill_width = int(width * progress)
    if fill_width > 0:
        cv2.rectangle(frame, (x, y), (x + fill_width, y + height), COLOR_GREEN, -1)

    frame = draw_text_pil(
        frame,
        f"{int(progress * 100)}%",
        x + width - 75,
        y - 34,
        size=22,
        color=COLOR_WHITE,
        bold=True
    )

    return frame


def draw_card(panel, x1, y1, x2, y2):
    cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_CARD, -1)
    cv2.rectangle(panel, (x1, y1), (x2, y2), COLOR_BORDER, 2)


def create_gui_panel(stable_label, confidence, frames_text, typed_text,
                     hold_letter, hold_progress, flash_letter, flash_active):
    panel = np.zeros((WINDOW_HEIGHT, GUI_WIDTH, 3), dtype=np.uint8)
    panel[:] = COLOR_BG

    panel = draw_text_pil(panel, "ASL Translator", 24, 14, size=38, color=COLOR_WHITE, bold=True)
    panel = draw_text_pil(panel, "Sequence-based sign recognition", 24, 56, size=22, color=COLOR_SOFT)

    draw_card(panel, 20, 95, GUI_WIDTH - 20, 245)

    panel = draw_text_pil(panel, "Current Prediction", 36, 108, size=24, color=COLOR_WHITE, bold=True)
    panel = draw_text_pil(panel, stable_label, 36, 145, size=44, color=COLOR_GREEN, bold=True)
    panel = draw_text_pil(panel, f"Confidence: {confidence:.2f}", 36, 200, size=26, color=COLOR_YELLOW, bold=True)
    panel = draw_text_pil(panel, frames_text, 300, 200, size=26, color=COLOR_WHITE, bold=True)

    if hold_letter is not None:
        panel = draw_progress_bar(
            panel,
            x=36,
            y=285,
            width=GUI_WIDTH - 72,
            height=24,
            progress=hold_progress,
            label=f"Holding {hold_letter}"
        )
    else:
        panel = draw_text_pil(panel, "Holding: ---", 36, 265, size=24, color=COLOR_WHITE, bold=True)

    draw_card(panel, 20, 325, GUI_WIDTH - 20, 610)

    panel = draw_text_pil(panel, "Typed Output", 36, 338, size=26, color=COLOR_WHITE, bold=True)

    visible_text = typed_text[-140:] if typed_text else ""
    panel = draw_wrapped_text_pil(
        panel,
        visible_text if visible_text else "...",
        x=36,
        y=390,
        max_width=GUI_WIDTH - 72,
        size=32,
        color=COLOR_YELLOW if visible_text else COLOR_SOFT,
        bold=False,
        line_spacing=14,
        max_lines=5
    )

    def get_text_size(text, size=32, bold=False):
        font = load_font(size, bold=bold)
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    def draw_text_centered_pil(img, text, box_x1, box_y1, box_x2, box_y2,
                               size=32, color=(255, 255, 255), bold=False):
        font = load_font(size, bold=bold)

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        draw = ImageDraw.Draw(pil_img)

        bbox = font.getbbox(text)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        box_w = box_x2 - box_x1
        box_h = box_y2 - box_y1

        x = box_x1 + (box_w - text_w) // 2
        y = box_y1 + (box_h - text_h) // 2

        draw.text((x, y), text, font=font, fill=color)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def wrap_text_lines(text, max_width, size=24, bold=False):
        font = load_font(size, bold=bold)
        words = text.split(" ")
        lines = []
        current = ""

        for word in words:
            test = word if current == "" else current + " " + word
            bbox = font.getbbox(test)
            w = bbox[2] - bbox[0]

            if w <= max_width:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word

        if current:
            lines.append(current)

        return lines

    def draw_multiline_centered_pil(img, text, box_x1, box_y1, box_x2, box_y2,
                                    size=24, color=(255, 255, 255), bold=False,
                                    line_spacing=10):
        font = load_font(size, bold=bold)

        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        draw = ImageDraw.Draw(pil_img)

        max_width = (box_x2 - box_x1) - 20

        paragraphs = text.split("\n")
        lines = []
        for para in paragraphs:
            lines.extend(wrap_text_lines(para, max_width, size=size, bold=bold))

        line_heights = []
        line_widths = []

        for line in lines:
            bbox = font.getbbox(line)
            line_widths.append(bbox[2] - bbox[0])
            line_heights.append(bbox[3] - bbox[1])

        total_height = sum(line_heights) + line_spacing * (len(lines) - 1)
        y = box_y1 + ((box_y2 - box_y1) - total_height) // 2

        for i, line in enumerate(lines):
            text_w = line_widths[i]
            text_h = line_heights[i]
            x = box_x1 + ((box_x2 - box_x1) - text_w) // 2
            draw.text((x, y), line, font=font, fill=color)
            y += text_h + line_spacing

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if flash_active and flash_letter:
        cv2.rectangle(panel, (GUI_WIDTH - 145, 340), (GUI_WIDTH - 40, 410), COLOR_FLASH, -1)
        cv2.rectangle(panel, (GUI_WIDTH - 145, 340), (GUI_WIDTH - 40, 410), COLOR_WHITE, 2)
        panel = draw_text_pil(panel, flash_letter, GUI_WIDTH - 107, 345, size=44, color=(20, 20, 20), bold=True)

    draw_card(panel, 20, 620, GUI_WIDTH - 20, 710)

    panel = draw_multiline_centered_pil(
        panel,
        "Q Quit | C Clear | SPACE Space\n | BACKSPACE Delete",
        20, 660, GUI_WIDTH - 20, 650,
        size=20,
        color=COLOR_SOFT,
        bold=False,
        line_spacing=6
    )

    return panel


base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
prediction_buffer = deque(maxlen=PREDICTION_BUFFER_SIZE)

typed_text = ""

hold_letter = None
hold_start_time = None
last_committed_letter = None
hold_progress = 0.0

flash_letter = None
flash_time = 0.0

cv2.namedWindow("ASL Sequence Recognition", cv2.WINDOW_NORMAL)
cv2.resizeWindow("ASL Sequence Recognition", WINDOW_WIDTH, WINDOW_HEIGHT)

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        camera_frame = cv2.resize(frame, (CAMERA_WIDTH, WINDOW_HEIGHT))
        display_frame = camera_frame.copy()

        rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = landmarker.detect(mp_image)

        current_prediction = "No sign"
        confidence = 0.0

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]
            h, w, _ = display_frame.shape

            coords = []
            pixel_points = []
            xs = []
            ys = []

            for lm in hand_landmarks:
                coords.append([lm.x, lm.y])
                cx, cy = int(lm.x * w), int(lm.y * h)
                pixel_points.append((cx, cy))
                xs.append(cx)
                ys.append(cy)

            features = normalize_landmarks(coords)
            sequence_buffer.append(features)

            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            cv2.rectangle(
                display_frame,
                (x_min - 20, y_min - 20),
                (x_max + 20, y_max + 20),
                COLOR_BLUE,
                2
            )

            for start, end in HAND_CONNECTIONS:
                cv2.line(display_frame, pixel_points[start], pixel_points[end], COLOR_BLUE, 2)

            for cx, cy in pixel_points:
                cv2.circle(display_frame, (cx, cy), 4, COLOR_PURPLE, -1)

            if len(sequence_buffer) == SEQUENCE_LENGTH:
                sequence_input = np.array(sequence_buffer, dtype=np.float32).reshape(
                    1, SEQUENCE_LENGTH, FEATURES_PER_FRAME
                )

                preds = model.predict(sequence_input, verbose=0)[0]
                class_id = int(np.argmax(preds))
                predicted_label = labels[class_id]
                confidence = float(preds[class_id])

                if confidence >= CONFIDENCE_THRESHOLD:
                    current_prediction = predicted_label
                else:
                    current_prediction = "No sign"
            else:
                current_prediction = "Reading..."
        else:
            sequence_buffer.clear()
            current_prediction = "No sign"

        prediction_buffer.append(current_prediction)

        stable_label = "No sign"
        if prediction_buffer:
            stable_label = Counter(prediction_buffer).most_common(1)[0][0]

        now = time.time()
        hold_progress = 0.0

        valid_letter = stable_label not in ["No sign", "Reading...", "NONE"]

        if valid_letter:
            if hold_letter != stable_label:
                hold_letter = stable_label
                hold_start_time = now
            else:
                elapsed = now - hold_start_time
                hold_progress = min(elapsed / HOLD_TIME, 1.0)

                if elapsed >= HOLD_TIME:
                    if hold_letter != last_committed_letter:
                        typed_text += hold_letter
                        last_committed_letter = hold_letter
                        flash_letter = hold_letter
                        flash_time = now

                    hold_start_time = now
                    hold_progress = 0.0
        else:
            hold_letter = None
            hold_start_time = None
            last_committed_letter = None
            hold_progress = 0.0

        flash_active = (now - flash_time) <= FLASH_DURATION if flash_letter else False

        gui_panel = create_gui_panel(
            stable_label=stable_label,
            confidence=confidence,
            frames_text=f"Frames: {len(sequence_buffer)}/{SEQUENCE_LENGTH}",
            typed_text=typed_text,
            hold_letter=hold_letter,
            hold_progress=hold_progress,
            flash_letter=flash_letter,
            flash_active=flash_active
        )

        combined = np.hstack((display_frame, gui_panel))
        cv2.imshow("ASL Sequence Recognition", combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            typed_text = ""
        elif key == ord(" "):
            typed_text += " "
        elif key == 8:
            typed_text = typed_text[:-1]

cap.release()
cv2.destroyAllWindows()