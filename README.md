# LIVE PUZZLE 🧩✋

A webcam-based slide puzzle game controlled entirely with hand gestures. Frame a photo of yourself with your hands, snap it, then solve a 3×3 sliding puzzle by pinching and dragging tiles with your fingers!

## Features

- **Hand Gesture Control** — No mouse or keyboard needed during gameplay
- **Real-time Hand Tracking** — MediaPipe-powered hand landmark detection for up to 2 hands
- **Selfie Capture** — Frame a photo using both hands as opposite corners of a rectangle
- **3×3 Slide Puzzle** — Pinch to pick up tiles, drag to swap positions
- **Leaderboard** — Local score persistence with top 10 fastest times
- **Full CV UI** — Everything rendered directly on video frames with OpenCV

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Webcam & UI | OpenCV (`opencv-python`) |
| Hand Tracking | MediaPipe |
| Array Ops | NumPy |
| Data Persistence | JSON (stdlib) |

## Setup

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
python main.py
```

## How to Play

### Phase 1: CAPTURE
1. Hold up **both hands** in front of the webcam
2. Position your index fingers to form the opposite corners of a rectangle — this is your photo frame
3. **Pinch both hands** (touch thumb to index finger) simultaneously to snap the photo

### Phase 2: SOLVE
1. **Pinch** (thumb + index finger) on a tile to pick it up
2. **Drag** to another tile position and **release** to swap
3. Arrange all tiles back to the original image to win!
4. **Hold a pinch still** for 1.5+ seconds to reset/reshuffle

### Phase 3: COMPLETE
1. Type your name using the keyboard
2. Press **Enter** to submit to the leaderboard
3. Or press **Tab** / click "Skip & Play Again" to start a new round

## Controls

| Action | Input |
|--------|-------|
| Quit | `Q` or `ESC` |
| Toggle Leaderboard | `L` key or click the leaderboard button |
| Enter Name (complete screen) | Type on keyboard, `Enter` to submit, `Backspace` to delete |
| Skip Name Entry | `Tab` key or click "Skip & Play Again" |

## Tuning the Pinch Threshold

The pinch detection threshold (distance between thumb tip and index fingertip) is set to **38 pixels** by default in `hand_tracker.py`:

```python
PINCH_THRESHOLD = 38  # in hand_tracker.py
```

**Adjust this value based on your setup:**
- **Sitting close to webcam** → Lower the value (e.g., 30-35)
- **Sitting far from webcam** → Raise the value (e.g., 45-55)
- **High-res webcam** → May need higher values

You can also adjust `SMOOTHING_ALPHA` (0.0–1.0) to control hand landmark jitter smoothing.

## File Structure

```
puzzle/
├── main.py           # Entry point & state machine
├── hand_tracker.py   # MediaPipe hand tracking wrapper
├── puzzle.py         # 3×3 puzzle logic (slice, shuffle, swap)
├── ui.py             # Reusable drawing helpers (panels, icons, text)
├── requirements.txt  # Python dependencies
├── leaderboard.json  # Auto-created on first score save
└── README.md         # This file
```
