"""
hand_tracker.py — MediaPipe hand-tracking wrapper with pinch detection and smoothing.
Uses the new MediaPipe Tasks API (HandLandmarker) in VIDEO mode for temporal tracking.
"""

import math
import time
import os
import urllib.request
import numpy as np
import cv2

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ─── Hand connection pairs for skeleton drawing ────────────────────────
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17), (0, 5),                        # Palm base
]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def ensure_model():
    """Download the hand landmarker model if not present."""
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


class HandState:
    """Tracks state for a single detected hand, matched by handedness across frames."""

    def __init__(self, handedness="Unknown"):
        self.handedness = handedness        # "Left" or "Right"
        self.landmarks_px = {}              # Raw landmark pixel positions {idx: (x, y)}
        self.smoothed = {}                  # Smoothed landmark positions {idx: (x, y)}
        self.pinching = False
        self.prev_pinching = False
        self.pinch_distance = 999           # Current distance between thumb & index
        self.pinch_threshold = 50           # Adaptive threshold for this hand
        self.pinch_start_time = None
        self.pinch_start_pos = None         # Position when pinch started
        self.held_tile = None               # Tile index being dragged
        self.active = False                 # Whether this hand was detected this frame
        self.frames_missing = 0             # Frames since last detection (for grace period)
        self.hand_size = 100                # Estimated hand size in pixels (for adaptive threshold)

    def clear_pinch(self):
        """Clear pinch state but keep smoothed positions."""
        self.pinching = False
        self.prev_pinching = False
        self.pinch_start_time = None
        self.pinch_start_pos = None
        self.held_tile = None
        self.pinch_distance = 999


class HandTracker:
    """Wraps MediaPipe HandLandmarker for up to 2 hands with pinch detection."""

    # Pinch threshold as a fraction of hand size (wrist-to-middle-fingertip distance)
    # This makes it work at any distance from the camera
    PINCH_RATIO = 0.28                # ~28% of hand size
    PINCH_MIN_PX = 20                 # Absolute minimum threshold (pixels)
    PINCH_MAX_PX = 70                 # Absolute maximum threshold (pixels)

    SMOOTHING_ALPHA = 0.5             # EMA factor (higher = follows faster, lower = smoother)
    PINCH_HOLD_RESET_TIME = 1.5       # Seconds to hold pinch for reset
    PINCH_HOLD_MOVE_TOL = 35          # Max movement during hold to count as "still"
    MISSING_GRACE_FRAMES = 8          # Keep hand state alive this many frames after losing detection

    # All 21 landmarks
    ALL_LANDMARKS = list(range(21))

    def __init__(self):
        ensure_model()

        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.40,
            running_mode=mp_vision.RunningMode.VIDEO,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)

        # Persistent hand states keyed by handedness
        self._left = HandState("Left")
        self._right = HandState("Right")
        self._frame_shape = None
        self._timestamp_ms = 0

    def _get_state(self, handedness_name):
        """Get the HandState for a given handedness."""
        if handedness_name == "Left":
            return self._left
        return self._right

    def process(self, frame_bgr):
        """
        Process a frame and update hand states.
        Returns list of active HandState objects (0-2 items).
        """
        self._frame_shape = frame_bgr.shape
        h, w = frame_bgr.shape[:2]

        # Convert BGR to RGB and create MediaPipe Image
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Use monotonically increasing timestamps for VIDEO mode
        self._timestamp_ms += 33  # ~30fps

        # Detect
        try:
            result = self.landmarker.detect_for_video(mp_image, self._timestamp_ms)
        except Exception:
            # On any detection error, increment missing counters
            self._left.frames_missing += 1
            self._right.frames_missing += 1
            return self._get_active_states()

        # Track which hands were seen this frame
        seen_hands = set()

        if result.hand_landmarks and result.handedness:
            for hand_lms, hand_info in zip(result.hand_landmarks, result.handedness):
                handedness_name = hand_info[0].category_name  # "Left" or "Right"
                seen_hands.add(handedness_name)

                state = self._get_state(handedness_name)
                state.active = True
                state.frames_missing = 0

                # Convert normalized landmarks to pixel coords
                state.landmarks_px = {}
                for idx in self.ALL_LANDMARKS:
                    if idx < len(hand_lms):
                        lm = hand_lms[idx]
                        px, py = int(lm.x * w), int(lm.y * h)

                        # Apply EMA smoothing
                        if idx in state.smoothed:
                            sx, sy = state.smoothed[idx]
                            px = int(sx + self.SMOOTHING_ALPHA * (px - sx))
                            py = int(sy + self.SMOOTHING_ALPHA * (py - sy))

                        state.smoothed[idx] = (px, py)
                        state.landmarks_px[idx] = (px, py)

                # ─── Estimate hand size for adaptive pinch threshold ───
                # Use distance from wrist (0) to middle fingertip (12)
                if 0 in state.smoothed and 12 in state.smoothed:
                    wrist = state.smoothed[0]
                    mid_tip = state.smoothed[12]
                    hand_size = math.hypot(wrist[0] - mid_tip[0], wrist[1] - mid_tip[1])
                    # Smooth the hand size too
                    state.hand_size = state.hand_size * 0.7 + hand_size * 0.3
                    # Compute adaptive threshold
                    adaptive = state.hand_size * self.PINCH_RATIO
                    state.pinch_threshold = max(self.PINCH_MIN_PX,
                                                 min(self.PINCH_MAX_PX, adaptive))

                # ─── Pinch detection (thumb tip 4 <-> index tip 8) ─────
                if 4 in state.smoothed and 8 in state.smoothed:
                    thumb = state.smoothed[4]
                    index = state.smoothed[8]
                    dist = math.hypot(thumb[0] - index[0], thumb[1] - index[1])
                    state.pinch_distance = dist

                    state.prev_pinching = state.pinching
                    state.pinching = dist < state.pinch_threshold

                    if state.pinching and not state.prev_pinching:
                        # Pinch just started
                        mid = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)
                        state.pinch_start_time = time.time()
                        state.pinch_start_pos = mid

                    if not state.pinching:
                        state.pinch_start_time = None

        # Handle hands that were NOT seen this frame
        for state in [self._left, self._right]:
            if state.handedness not in seen_hands:
                state.frames_missing += 1
                state.active = False

                if state.frames_missing > self.MISSING_GRACE_FRAMES:
                    # Hand has been gone too long — reset
                    state.clear_pinch()
                    state.landmarks_px = {}
                    state.smoothed.clear()
                else:
                    # Grace period — keep prev state but mark as not pinching
                    # (prevents ghost pinch releases)
                    state.prev_pinching = state.pinching
                    state.pinching = False

        return self._get_active_states()

    def _get_active_states(self):
        """Return list of hand states that are currently active or in grace period."""
        result = []
        for state in [self._left, self._right]:
            if state.smoothed and state.frames_missing <= self.MISSING_GRACE_FRAMES:
                result.append(state)
        return result

    def get_pinch_midpoint(self, state):
        """Get the midpoint between thumb and index for a hand state."""
        if 4 in state.smoothed and 8 in state.smoothed:
            t = state.smoothed[4]
            i = state.smoothed[8]
            return ((t[0] + i[0]) // 2, (t[1] + i[1]) // 2)
        return None

    def get_index_tip(self, state):
        """Get the index fingertip position."""
        return state.smoothed.get(8, None)

    def is_pinch_held_still(self, state):
        """Check if pinch has been held still long enough for a reset action."""
        if not state.pinching or state.pinch_start_time is None:
            return False
        elapsed = time.time() - state.pinch_start_time
        if elapsed < self.PINCH_HOLD_RESET_TIME:
            return False
        # Check movement
        current = self.get_pinch_midpoint(state)
        if current and state.pinch_start_pos:
            dist = math.hypot(
                current[0] - state.pinch_start_pos[0],
                current[1] - state.pinch_start_pos[1],
            )
            return dist < self.PINCH_HOLD_MOVE_TOL
        return False

    def draw_hands(self, frame, active_states):
        """Draw hand skeletons with pinch debug visualization."""
        for state in active_states:
            if not state.landmarks_px:
                continue

            # Choose skeleton color: green if pinching, white otherwise
            skel_color = (77, 255, 200) if state.pinching else (255, 255, 255)

            # Draw connections
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx in state.smoothed and end_idx in state.smoothed:
                    pt1 = state.smoothed[start_idx]
                    pt2 = state.smoothed[end_idx]
                    cv2.line(frame, pt1, pt2, skel_color, 1, cv2.LINE_AA)

            # Draw joint dots
            for idx, pos in state.smoothed.items():
                dot_color = skel_color
                dot_size = 2
                if idx == 4 or idx == 8:
                    # Highlight thumb tip and index tip
                    dot_color = (0, 255, 255) if not state.pinching else (77, 255, 200)
                    dot_size = 4
                cv2.circle(frame, pos, dot_size, dot_color, -1, cv2.LINE_AA)

            # Draw pinch indicator
            if 4 in state.smoothed and 8 in state.smoothed:
                thumb = state.smoothed[4]
                index = state.smoothed[8]
                mid = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)

                if state.pinching:
                    # Pinch active — bright green circle
                    cv2.circle(frame, mid, 10, (77, 255, 200), 2, cv2.LINE_AA)
                    cv2.circle(frame, mid, 3, (77, 255, 200), -1, cv2.LINE_AA)
                else:
                    # Show distance line between thumb and index
                    cv2.line(frame, thumb, index, (100, 100, 100), 1, cv2.LINE_AA)

                # Debug: show pinch distance and threshold
                dist_text = f"{int(state.pinch_distance)}/{int(state.pinch_threshold)}"
                text_pos = (mid[0] - 20, mid[1] - 15)
                cv2.putText(frame, dist_text, text_pos,
                            cv2.FONT_HERSHEY_PLAIN, 0.8,
                            (77, 255, 200) if state.pinching else (150, 150, 150),
                            1, cv2.LINE_AA)

    def release(self):
        self.landmarker.close()
