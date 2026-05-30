# Hand Sign Detection

Real-time webcam app that recognizes hand gestures and shows a matching character image in a second window. Built with **MediaPipe Hand Landmarker** and **OpenCV** for a university practical (MATA2754-style hand-pose project).

## What it does

1. Opens your webcam and mirrors the feed.
2. Detects up to **2 hands** and draws 21 landmark points per hand (knuckles, fingertips, etc.).
3. Classifies the pose into one of three gestures using simple finger geometry.
4. Opens a **Character** popup with the image tied to that gesture.
5. Press **`q`** to quit.

| Gesture | Hand shape | Character |
|---------|------------|-----------|
| Peace ✌️ | Index + middle up, ring + pinky down | Denji |
| Fist ✊ | All fingers curled down | Vegita |
| Four 🖖 | Thumb tucked, four fingers extended sideways | Reed |

## How it works

```text
Webcam frame
    → MediaPipe Hand Landmarker (21 points per hand)
    → detect_gesture() compares fingertip vs knuckle Y/X positions
    → matching character image shown in second OpenCV window
```

### Pipeline

```mermaid
flowchart LR
    A[Webcam] --> B[Flip + RGB]
    B --> C[MediaPipe Hand Landmarker]
    C --> D[21 landmarks per hand]
    D --> E[detect_gesture]
    E --> F{Peace / Fist / Four?}
    F -->|yes| G[Show character image]
    F -->|no| H[Close character window]
    D --> I[Draw skeleton on webcam]
    I --> J[Webcam window]
```

### Gesture logic (no ML classifier)

Gestures are **rule-based**, not a trained neural network. MediaPipe only finds hand landmarks; your code decides the label.

- **Peace** — fingertips 8 and 12 are above knuckles 6 and 10; ring/pinky tips stay below their knuckles.
- **Fist** — all four finger tips are below their base joints.
- **Four** — thumb tip below index base, and thumb X sits between pinky and index bases (thumb tucked, four fingers out).

Each landmark has normalized `(x, y)` in the frame. The rules compare vertical position (`y`) for up/down fingers and horizontal position (`x`) for the four-finger pose.

### Files

| File | Role |
|------|------|
| `Handsign_Detection.py` | Main script — capture, detect, classify, display |
| `hand_landmarker.task` | MediaPipe model (auto-downloaded on first run) |
| `Images/` | Character images shown for each gesture |
| `requirements.txt` | Python dependencies |

## Requirements

- Python **3.10–3.12** recommended (MediaPipe + OpenCV)
- A working **webcam**
- Internet on **first run** (downloads the hand model ~7.5 MB)

## Setup

```powershell
cd Hand_Gesture
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python Handsign_Detection.py
```

On first run, if `hand_landmarker.task` is missing, the script downloads it from Google’s MediaPipe model bucket.

## Customize gestures or characters

Edit the top of `Handsign_Detection.py`:

```python
Image = [img_dir / "Denji_Pose.jpeg", img_dir / "Vegita_Pose.jpg", img_dir / "Reed_Pose.jpeg"]

Characters = {
    "Names": ["Denji", "Vegita", "Reed"],
    "Id": load_character_images(Image, DISPLAY_WIDTH, DISPLAY_HEIGHT),
}
```

- Add images under `Images/`, point `Image` at them, and keep the same order as gesture IDs `0`, `1`, `2` in `detect_gesture()`.
- Adjust `DISPLAY_WIDTH` / `DISPLAY_HEIGHT` to resize the character popup.
- Tune detection in `create_detector()` (`min_hand_detection_confidence`, etc.) if tracking feels jittery.

## Tech stack

| Library | Purpose |
|---------|---------|
| [MediaPipe Tasks](https://developers.google.com/mediapipe) | Hand landmark detection (21 points) |
| [OpenCV](https://opencv.org/) | Webcam, windows, drawing, image resize |
| NumPy | Image canvas / padding |

Uses the **MediaPipe Tasks API** (`mediapipe.tasks.vision.HandLandmarker`), not the older `mp.solutions.hands` API.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `No module named 'mediapipe'` | `pip install -r requirements.txt` |
| Webcam black / fails to open | Close other apps using the camera; try index `1` in `VideoCapture(0)` |
| Gestures not triggering | Improve lighting; hold hand fully in frame; lower `min_hand_detection_confidence` |
| Character window flickers | Normal when gesture is borderline; hold the pose steady |

## License / assets

Character images are for demo/portfolio use. Replace with your own images if you publish publicly.
