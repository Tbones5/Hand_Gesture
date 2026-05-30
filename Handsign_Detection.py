import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Popup window size (width x height in pixels).
# Every character image is scaled to fit inside this box.
DISPLAY_WIDTH = 480
DISPLAY_HEIGHT = 640

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

img_dir = SCRIPT_DIR / "Images"
Image = [img_dir / "Denji_Pose.jpeg", img_dir / "Vegita_Pose.jpg", img_dir / "Reed_Pose.jpeg"]


def resize_to_fit(image, max_width: int, max_height: int):
    """Scale image to fit inside a box without stretching it."""
    height, width = image.shape[:2]
    scale = min(max_width / width, max_height / height)
    new_width = int(width * scale)
    new_height = int(height * scale)

    # INTER_AREA = best when shrinking. INTER_LINEAR = fine when enlarging.
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def resize_and_pad(image, target_width: int, target_height: int, color=(0, 0, 0)):
    """Fit image inside target size, then center it on a solid background."""
    fitted = resize_to_fit(image, target_width, target_height)
    canvas = np.full((target_height, target_width, 3), color, dtype=np.uint8)

    fitted_height, fitted_width = fitted.shape[:2]
    x = (target_width - fitted_width) // 2
    y = (target_height - fitted_height) // 2
    canvas[y : y + fitted_height, x : x + fitted_width] = fitted
    return canvas


def load_character_images(paths, display_width: int, display_height: int):
    images = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            images.append(None)
            continue
        images.append(resize_and_pad(image, display_width, display_height))
    return images


Characters = {
    "Names": ["Denji", "Vegita", "Reed"],
    "Id": load_character_images(Image, DISPLAY_WIDTH, DISPLAY_HEIGHT),
}


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return
    print(f"Downloading hand landmarker model to {MODEL_PATH}...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def create_detector() -> vision.HandLandmarker:
    ensure_model()
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.8,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_landmarks(frame, hand_landmarks) -> None:
    height, width = frame.shape[:2]
    points = []
    for landmark in hand_landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))
        cv2.circle(frame, (x, y), 2, (255, 220, 255), -1)
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)


def detect_gesture(marks):
    peace = (
        marks[8].y < marks[6].y
        and marks[12].y < marks[10].y
        and marks[16].y > marks[14].y
        and marks[20].y > marks[18].y
    )
    fist = (
        marks[8].y > marks[5].y
        and marks[12].y > marks[9].y
        and marks[16].y > marks[13].y
        and marks[20].y > marks[17].y
    )
    four = marks[4].y > marks[5].y and marks[5].x <= marks[4].x <= marks[17].x

    if peace:
        return 0
    if fist:
        return 1
    if four:
        return 2
    return None


CHARACTER_WINDOW = "Character"


def update_character_window(active_index: int | None, shown_index: int | None) -> int | None:
    if active_index is None:
        if shown_index is not None:
            try:
                cv2.destroyWindow(CHARACTER_WINDOW)
            except cv2.error:
                pass
        return None

    image = Characters["Id"][active_index]
    if image is None:
        return shown_index

    if active_index != shown_index:
        cv2.imshow(CHARACTER_WINDOW, image)

    return active_index


def main() -> None:
    capture = cv2.VideoCapture(0)
    detector = create_detector()
    frame_timestamp_ms = 0
    shown_character = None

    try:
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 33

            active_gesture = None
            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    draw_landmarks(frame, hand_landmarks)
                    active_gesture = detect_gesture(hand_landmarks)
                    if active_gesture is not None:
                        break

            shown_character = update_character_window(active_gesture, shown_character)

            cv2.imshow("Webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
