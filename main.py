"""
main.py — LIVE PUZZLE: A webcam-based slide puzzle game controlled with hand gestures.
State machine: CAPTURE -> SHUFFLE -> SOLVE -> COMPLETE
"""

import cv2
import numpy as np
import json
import time
import os
import math

from hand_tracker import HandTracker
from puzzle import PuzzleGame
from ui import (
    draw_title_bar, draw_phase_panel, draw_leaderboard_button,
    draw_leaderboard_overlay, draw_complete_card, draw_capture_frame_rect,
    draw_video_container, draw_text_centered, draw_clock_icon, draw_reset_icon,
    draw_pill, draw_semi_panel, draw_trophy_icon, point_in_rect,
    LIME_GREEN, WHITE, YELLOW, LIGHT_GRAY, DARK_PANEL, BLACK,
    FONT_BOLD, FONT_REGULAR, FONT_SMALL, GREEN_SUCCESS,
)

# ─── Constants ──────────────────────────────────────────────────────────
WINDOW_NAME = "LIVE PUZZLE"
LEADERBOARD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leaderboard.json")
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720

# States
CAPTURE = "CAPTURE"
SHUFFLE = "SHUFFLE"
SOLVE = "SOLVE"
COMPLETE = "COMPLETE"


# ─── Leaderboard I/O ───────────────────────────────────────────────────
def load_leaderboard():
    """Load leaderboard from JSON file."""
    if os.path.exists(LEADERBOARD_FILE):
        try:
            with open(LEADERBOARD_FILE, "r") as f:
                data = json.load(f)
            return sorted(data, key=lambda e: e.get("time_seconds", 999999))[:10]
        except (json.JSONDecodeError, IOError):
            return []
    return []


def save_leaderboard(entries):
    """Save leaderboard to JSON file."""
    entries = sorted(entries, key=lambda e: e.get("time_seconds", 999999))[:10]
    try:
        with open(LEADERBOARD_FILE, "w") as f:
            json.dump(entries, f, indent=2)
    except IOError:
        pass
    return entries


def cam_to_canvas(cam_pt, cam_w, cam_h, vid_x, vid_y, vid_w, vid_h):
    """Convert a camera-space pixel coordinate to canvas-space coordinate."""
    sx = vid_w / cam_w
    sy = vid_h / cam_h
    return (int(vid_x + cam_pt[0] * sx), int(vid_y + cam_pt[1] * sy))


# ─── Main Application ──────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Please check your camera connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tracker = HandTracker()
    puzzle = PuzzleGame()
    leaderboard = load_leaderboard()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WINDOW_WIDTH, WINDOW_HEIGHT)

    # ─── State ──────────────────────────────────────────────────────
    state = CAPTURE
    show_leaderboard = False
    player_name = ""
    cursor_blink = True
    last_blink = time.time()

    # Capture state
    both_pinch_start = None       # Timestamp when both-hands-pinching was first detected

    # Solve state: held tile per handedness ("Left" / "Right")
    held_tiles = {}  # {handedness: grid_position}

    # Mouse callback for click support
    mouse_click = [None]  # Mutable container: (x, y) or None

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            mouse_click[0] = (x, y)

    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    # ─── Main Loop ──────────────────────────────────────────────────
    while True:
        ret, raw_frame = cap.read()
        if not ret:
            break

        # Mirror for selfie view
        raw_frame = cv2.flip(raw_frame, 1)
        cam_h, cam_w = raw_frame.shape[:2]

        # Process hands on the raw camera frame
        active_hands = tracker.process(raw_frame)

        # Create the app canvas (black background)
        canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)

        # Calculate video container dimensions (centered, with margins)
        margin_top = 72
        margin_side = 40
        margin_bottom = 20
        vid_w = WINDOW_WIDTH - 2 * margin_side
        vid_h = WINDOW_HEIGHT - margin_top - margin_bottom
        vid_x = margin_side
        vid_y = margin_top

        # Draw hand skeletons on raw frame before placing in container
        tracker.draw_hands(raw_frame, active_hands)

        # ─── State-specific rendering ───────────────────────────────
        if state == CAPTURE:
            video_display = raw_frame.copy()

            # Track hand points for framing rectangle (use index fingertip)
            hand_points = []
            for hs in active_hands:
                tip = tracker.get_index_tip(hs)
                if tip is not None:
                    hand_points.append(tip)

            if len(hand_points) >= 2:
                p1_cam = hand_points[0]
                p2_cam = hand_points[1]

                # Draw rectangle on camera frame
                x1 = min(p1_cam[0], p2_cam[0])
                y1 = min(p1_cam[1], p2_cam[1])
                x2 = max(p1_cam[0], p2_cam[0])
                y2 = max(p1_cam[1], p2_cam[1])

                draw_capture_frame_rect(video_display, (x1, y1), (x2, y2))

                # "PINCH TO CAPTURE" label
                label_x = (x1 + x2) // 2
                label_y = y1 - 12 if y1 > 30 else y2 + 20
                draw_text_centered(video_display, "PINCH TO CAPTURE", label_x, label_y,
                                    font=FONT_REGULAR, scale=0.45, color=YELLOW, thickness=1)

                # Check both hands pinching
                pinch_count = sum(1 for hs in active_hands if hs.pinching)

                if pinch_count >= 2:
                    # Show capture countdown feedback
                    if both_pinch_start is None:
                        both_pinch_start = time.time()
                    else:
                        hold_time = time.time() - both_pinch_start
                        # Show progress
                        progress = min(hold_time / 0.3, 1.0)
                        bar_w = int((x2 - x1) * progress)
                        cv2.rectangle(video_display, (x1, y2 + 5), (x1 + bar_w, y2 + 10),
                                       (77, 255, 200), -1)

                        if hold_time >= 0.3:
                            # Capture!
                            cx1 = max(0, x1)
                            cy1 = max(0, y1)
                            cx2 = min(cam_w, x2)
                            cy2 = min(cam_h, y2)

                            crop_w = cx2 - cx1
                            crop_h = cy2 - cy1

                            if crop_w > 30 and crop_h > 30:
                                # Force square
                                side = max(crop_w, crop_h)
                                center_x = (cx1 + cx2) // 2
                                center_y = (cy1 + cy2) // 2
                                sq_x1 = max(0, center_x - side // 2)
                                sq_y1 = max(0, center_y - side // 2)
                                sq_x2 = min(cam_w, sq_x1 + side)
                                sq_y2 = min(cam_h, sq_y1 + side)
                                actual_side = min(sq_x2 - sq_x1, sq_y2 - sq_y1)
                                sq_x2 = sq_x1 + actual_side
                                sq_y2 = sq_y1 + actual_side

                                captured = raw_frame[sq_y1:sq_y2, sq_x1:sq_x2].copy()

                                puzzle.init_from_image(captured, display_size=min(vid_w, vid_h) - 80)
                                state = SHUFFLE
                                both_pinch_start = None
                                held_tiles = {}
                                continue
                else:
                    both_pinch_start = None

                # Show pinch status per hand
                for hs in active_hands:
                    tip = tracker.get_index_tip(hs)
                    if tip:
                        status = "PINCHED" if hs.pinching else "open"
                        color = (77, 255, 200) if hs.pinching else (100, 100, 255)
                        cv2.putText(video_display, status,
                                    (tip[0] - 20, tip[1] + 25),
                                    cv2.FONT_HERSHEY_PLAIN, 0.8, color, 1, cv2.LINE_AA)
            else:
                both_pinch_start = None

            # Place video in container
            draw_video_container(canvas, video_display, vid_x, vid_y, vid_w, vid_h)

            # Phase panel
            draw_phase_panel(canvas, WINDOW_WIDTH, "PHASE 1: CAPTURE", [
                "1. Form a frame with two hands",
                "2. Pinch both hands to shoot",
            ])

        elif state == SHUFFLE:
            state = SOLVE

        elif state == SOLVE:
            video_display = raw_frame.copy()
            draw_video_container(canvas, video_display, vid_x, vid_y, vid_w, vid_h)

            # Puzzle center
            pcx = WINDOW_WIDTH // 2
            pcy = WINDOW_HEIGHT // 2 + 15

            # Determine held tile positions for rendering
            held_pos_0 = None
            held_pos_1 = None
            held_keys = list(held_tiles.keys())
            if len(held_keys) >= 1:
                held_pos_0 = held_tiles[held_keys[0]]
            if len(held_keys) >= 2:
                held_pos_1 = held_tiles[held_keys[1]]

            puzzle.render(canvas, pcx, pcy, held_tile_pos=held_pos_0, held_tile_pos_2=held_pos_1)

            prx, pry, prw, prh = puzzle.puzzle_rect

            # Timer pill above puzzle
            timer_str = puzzle.get_elapsed_str()
            timer_pill_w = 90
            timer_pill_h = 28
            timer_px = pcx - timer_pill_w // 2
            timer_py = pry - 40
            draw_pill(canvas, timer_px, timer_py, timer_pill_w, timer_pill_h,
                       color=DARK_PANEL, alpha=0.8)
            draw_clock_icon(canvas, timer_px + 16, timer_py + 14, size=7, color=WHITE)
            cv2.putText(canvas, timer_str, (timer_px + 30, timer_py + 20),
                        FONT_REGULAR, 0.48, WHITE, 1, cv2.LINE_AA)

            # Reset hint (R key only)
            reset_cx = prx + 18
            reset_cy = pry + prh + 25
            cv2.putText(canvas, "Press R to reset", (reset_cx, reset_cy + 5),
                        FONT_SMALL, 0.8, (80, 80, 80), 1, cv2.LINE_AA)

            # ─── Gesture logic for SOLVE ────────────────────────────
            for hs in active_hands:
                hand_id = hs.handedness  # "Left" or "Right"

                pinch_mid = tracker.get_pinch_midpoint(hs)
                if pinch_mid is None:
                    continue

                # Convert to canvas coordinates
                screen_pt = cam_to_canvas(pinch_mid, cam_w, cam_h,
                                           vid_x, vid_y, vid_w, vid_h)
                screen_x, screen_y = screen_pt

                # Pinch start -> pick up tile
                if hs.pinching and not hs.prev_pinching:
                    grid_pos = puzzle.pixel_to_grid(screen_x, screen_y)
                    if grid_pos >= 0:
                        held_tiles[hand_id] = grid_pos
                        # Visual feedback
                        cv2.circle(canvas, (screen_x, screen_y), 8, YELLOW, -1, cv2.LINE_AA)

                # Pinch release -> drop and swap
                elif not hs.pinching and hs.prev_pinching:
                    if hand_id in held_tiles:
                        drop_pos = puzzle.pixel_to_grid(screen_x, screen_y)
                        if drop_pos >= 0 and drop_pos != held_tiles[hand_id]:
                            puzzle.swap_tiles(held_tiles[hand_id], drop_pos)

                            if puzzle.is_solved:
                                state = COMPLETE
                                player_name = ""
                                held_tiles = {}
                                break

                        del held_tiles[hand_id]

                # Draw pinch cursor while holding
                if hs.pinching and hand_id in held_tiles:
                    cv2.circle(canvas, (screen_x, screen_y), 6, YELLOW, 2, cv2.LINE_AA)
                    # Draw line from held tile center to current position
                    held_pos = held_tiles[hand_id]
                    row, col = divmod(held_pos, 3)
                    tile_cx = prx + col * puzzle.tile_size + puzzle.tile_size // 2
                    tile_cy = pry + row * puzzle.tile_size + puzzle.tile_size // 2
                    cv2.line(canvas, (tile_cx, tile_cy), (screen_x, screen_y),
                             (0, 255, 255), 1, cv2.LINE_AA)

            # Phase panel
            draw_phase_panel(canvas, WINDOW_WIDTH, "PHASE 2: SOLVE", [
                "1. Pinch to pick up",
                "2. Drag & drop to swap",
            ])

        elif state == COMPLETE:
            video_display = raw_frame.copy()
            draw_video_container(canvas, video_display, vid_x, vid_y, vid_w, vid_h)

            # Cursor blink
            now = time.time()
            if now - last_blink > 0.5:
                cursor_blink = not cursor_blink
                last_blink = now

            elapsed_str = puzzle.get_elapsed_str()
            submit_rect, skip_rect = draw_complete_card(
                canvas, WINDOW_WIDTH, WINDOW_HEIGHT, elapsed_str,
                player_name, cursor_visible=cursor_blink,
            )

            # Check mouse clicks
            click = mouse_click[0]
            mouse_click[0] = None
            if click:
                cx, cy = click
                sx, sy, sw, sh = submit_rect
                if point_in_rect(cx, cy, sx, sy, sw, sh):
                    if player_name.strip():
                        entry = {
                            "name": player_name.strip(),
                            "time_seconds": round(puzzle.get_elapsed(), 2),
                        }
                        leaderboard.append(entry)
                        leaderboard = save_leaderboard(leaderboard)
                        state = CAPTURE
                        player_name = ""
                        held_tiles = {}
                        continue

                sx2, sy2, sw2, sh2 = skip_rect
                if point_in_rect(cx, cy, sx2, sy2, sw2, sh2):
                    state = CAPTURE
                    player_name = ""
                    held_tiles = {}
                    continue

        # ─── Global UI chrome ───────────────────────────────────────
        draw_title_bar(canvas, WINDOW_WIDTH)
        lb_rect = draw_leaderboard_button(canvas)

        # Check leaderboard toggle (mouse click)
        click = mouse_click[0]
        mouse_click[0] = None
        if click:
            cx, cy = click
            if point_in_rect(cx, cy, *lb_rect):
                show_leaderboard = not show_leaderboard

        # Leaderboard overlay
        if show_leaderboard:
            draw_leaderboard_overlay(canvas, leaderboard, WINDOW_WIDTH, WINDOW_HEIGHT)

        # ─── Hand count indicator (bottom-left debug) ───────────────
        hand_info = f"Hands: {len(active_hands)}"
        for hs in active_hands:
            p = "P" if hs.pinching else "-"
            hand_info += f" | {hs.handedness}:{p}"
        cv2.putText(canvas, hand_info, (15, WINDOW_HEIGHT - 15),
                    cv2.FONT_HERSHEY_PLAIN, 0.9, (100, 100, 100), 1, cv2.LINE_AA)

        # ─── Display ────────────────────────────────────────────────
        cv2.imshow(WINDOW_NAME, canvas)

        # ─── Key handling ───────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == 27 or key == ord('q'):
            break

        # Complete state: keyboard input for name
        if state == COMPLETE:
            if key == 13:  # Enter
                if player_name.strip():
                    entry = {
                        "name": player_name.strip(),
                        "time_seconds": round(puzzle.get_elapsed(), 2),
                    }
                    leaderboard.append(entry)
                    leaderboard = save_leaderboard(leaderboard)
                    state = CAPTURE
                    player_name = ""
                    held_tiles = {}
            elif key == 8:  # Backspace
                player_name = player_name[:-1]
            elif key == 9:  # Tab -> skip
                state = CAPTURE
                player_name = ""
                held_tiles = {}
            elif 32 <= key <= 126:
                if len(player_name) < 20:
                    player_name += chr(key)

        # Toggle leaderboard with 'L' key
        if key == ord('l') or key == ord('L'):
            show_leaderboard = not show_leaderboard

        # Manual reset with 'R' key (only during SOLVE)
        if state == SOLVE and (key == ord('r') or key == ord('R')):
            puzzle.shuffle()
            held_tiles = {}

    # ─── Cleanup ────────────────────────────────────────────────────
    tracker.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
