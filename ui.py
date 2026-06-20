"""
ui.py — Reusable drawing helpers for the LIVE PUZZLE app.
All rendering is done directly on OpenCV frames.
"""

import cv2
import numpy as np
import math


# ─── Color Palette (BGR) ───────────────────────────────────────────────
LIME_GREEN = (77, 255, 200)       # #C8FF4D in BGR
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 255, 255)
LIGHT_GRAY = (200, 200, 200)
DARK_GRAY = (60, 60, 60)
CHARCOAL = (40, 40, 40)
GREEN_SUCCESS = (80, 200, 80)
DARK_PANEL = (35, 35, 35)
TROPHY_GOLD = (50, 215, 255)


# ─── Font Constants ────────────────────────────────────────────────────
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX
FONT_REGULAR = cv2.FONT_HERSHEY_SIMPLEX
FONT_SMALL = cv2.FONT_HERSHEY_PLAIN


def get_text_size(text, font=FONT_REGULAR, scale=0.5, thickness=1):
    """Get text size and baseline."""
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    return tw, th, baseline


def draw_text_centered(frame, text, cx, cy, font=FONT_REGULAR, scale=0.5,
                        color=WHITE, thickness=1):
    """Draw text centered at (cx, cy)."""
    tw, th, _ = get_text_size(text, font, scale, thickness)
    x = cx - tw // 2
    y = cy + th // 2
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return tw, th


def draw_rounded_rect(frame, x, y, w, h, radius=12, color=DARK_PANEL, alpha=0.7,
                       border_color=None, border_thickness=1):
    """
    Draw a rounded rectangle with optional alpha blending and border.
    """
    overlay = frame.copy()

    # Clamp radius
    radius = min(radius, w // 2, h // 2)

    # Draw filled rounded rect using rectangles + circles
    # Main body
    cv2.rectangle(overlay, (x + radius, y), (x + w - radius, y + h), color, -1)
    cv2.rectangle(overlay, (x, y + radius), (x + w, y + h - radius), color, -1)
    # Corners
    cv2.circle(overlay, (x + radius, y + radius), radius, color, -1)
    cv2.circle(overlay, (x + w - radius, y + radius), radius, color, -1)
    cv2.circle(overlay, (x + radius, y + h - radius), radius, color, -1)
    cv2.circle(overlay, (x + w - radius, y + h - radius), radius, color, -1)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    if border_color is not None:
        # Draw border outline
        pts = []
        # Top
        for angle in range(180, 271):
            rad = math.radians(angle)
            pts.append((int(x + radius + radius * math.cos(rad)),
                         int(y + radius + radius * math.sin(rad))))
        for angle in range(270, 361):
            rad = math.radians(angle)
            pts.append((int(x + w - radius + radius * math.cos(rad)),
                         int(y + radius + radius * math.sin(rad))))
        for angle in range(0, 91):
            rad = math.radians(angle)
            pts.append((int(x + w - radius + radius * math.cos(rad)),
                         int(y + h - radius + radius * math.sin(rad))))
        for angle in range(90, 181):
            rad = math.radians(angle)
            pts.append((int(x + radius + radius * math.cos(rad)),
                         int(y + h - radius + radius * math.sin(rad))))

        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(frame, [pts], True, border_color, border_thickness, cv2.LINE_AA)


def draw_pill(frame, x, y, w, h, color=DARK_PANEL, alpha=0.75):
    """Draw a pill-shaped (fully rounded) semi-transparent rectangle."""
    radius = h // 2
    draw_rounded_rect(frame, x, y, w, h, radius=radius, color=color, alpha=alpha)


def draw_semi_panel(frame, x, y, w, h, alpha=0.7):
    """Draw a dark semi-transparent panel."""
    draw_rounded_rect(frame, x, y, w, h, radius=10, color=DARK_PANEL, alpha=alpha)


def draw_trophy_icon(frame, cx, cy, size=20, color=TROPHY_GOLD):
    """Draw a simple trophy icon."""
    s = size
    # Cup
    pts_cup = np.array([
        [cx - s, cy - s],
        [cx + s, cy - s],
        [cx + s // 2, cy + s // 3],
        [cx - s // 2, cy + s // 3],
    ], dtype=np.int32)
    cv2.fillPoly(frame, [pts_cup], color, cv2.LINE_AA)
    # Stem
    cv2.rectangle(frame, (cx - s // 4, cy + s // 3), (cx + s // 4, cy + s * 2 // 3), color, -1)
    # Base
    cv2.rectangle(frame, (cx - s // 2, cy + s * 2 // 3), (cx + s // 2, cy + s * 3 // 4 + 2), color, -1)


def draw_clock_icon(frame, cx, cy, size=8, color=WHITE):
    """Draw a small clock icon."""
    cv2.circle(frame, (cx, cy), size, color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy), (cx, cy - size + 2), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy), (cx + size - 3, cy), color, 1, cv2.LINE_AA)


def draw_reset_icon(frame, cx, cy, size=12, color=WHITE):
    """Draw a circular reset/refresh icon."""
    cv2.circle(frame, (cx, cy), size, color, 1, cv2.LINE_AA)
    # Arrow head
    cv2.line(frame, (cx + size - 2, cy - 4), (cx + size + 2, cy), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx + size - 6, cy), (cx + size + 2, cy), color, 1, cv2.LINE_AA)


def draw_check_icon(frame, cx, cy, size=14, color=GREEN_SUCCESS):
    """Draw a checkmark icon."""
    cv2.line(frame, (cx - size, cy), (cx - size // 3, cy + size * 2 // 3), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx - size // 3, cy + size * 2 // 3), (cx + size, cy - size // 2), color, 2, cv2.LINE_AA)


def draw_arrow_icon(frame, cx, cy, size=10, color=WHITE):
    """Draw a right-arrow submit icon."""
    cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx + size // 2, cy - size // 2), (cx + size, cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx + size // 2, cy + size // 2), (cx + size, cy), color, 2, cv2.LINE_AA)


def draw_title_bar(frame, fw):
    """Draw the top title bar with app name and subtitle."""
    # Title: LIVE PUZZLE
    draw_text_centered(frame, "LIVE PUZZLE", fw // 2, 32,
                        font=FONT_BOLD, scale=1.0, color=LIME_GREEN, thickness=2)
    # Subtitle
    draw_text_centered(frame, "Frame it to Snap. Pinch & Drag to Swap.", fw // 2, 56,
                        font=FONT_REGULAR, scale=0.42, color=LIGHT_GRAY, thickness=1)


def draw_phase_panel(frame, fw, phase_name, instructions, footer=None):
    """
    Draw the top-right info panel showing current phase and instructions.
    """
    panel_w = 260
    panel_h = 28 + len(instructions) * 22 + (22 if footer else 0)
    px = fw - panel_w - 15
    py = 12

    draw_semi_panel(frame, px, py, panel_w, panel_h, alpha=0.72)

    # Phase name
    cv2.putText(frame, phase_name, (px + 12, py + 22),
                FONT_BOLD, 0.48, YELLOW, 1, cv2.LINE_AA)

    # Instructions
    for i, line in enumerate(instructions):
        cv2.putText(frame, line, (px + 12, py + 44 + i * 22),
                    FONT_REGULAR, 0.38, LIGHT_GRAY, 1, cv2.LINE_AA)

    # Footer
    if footer:
        y_foot = py + 44 + len(instructions) * 22
        cv2.putText(frame, footer, (px + 12, y_foot),
                    FONT_SMALL, 0.85, (150, 150, 150), 1, cv2.LINE_AA)


def draw_leaderboard_button(frame):
    """Draw the top-left leaderboard pill button. Returns (x, y, w, h) for hit testing."""
    bx, by, bw, bh = 15, 12, 160, 32
    draw_pill(frame, bx, by, bw, bh, color=DARK_PANEL, alpha=0.75)
    # Trophy mini icon
    draw_trophy_icon(frame, bx + 18, by + 16, size=8, color=TROPHY_GOLD)
    # Text
    cv2.putText(frame, "LEADERBOARD", (bx + 32, by + 22),
                FONT_REGULAR, 0.42, WHITE, 1, cv2.LINE_AA)
    return bx, by, bw, bh


def draw_leaderboard_overlay(frame, entries, fw, fh):
    """Draw the leaderboard overlay panel."""
    panel_w = 340
    panel_h = min(380, 60 + len(entries) * 30 + 30)
    px = (fw - panel_w) // 2
    py = 80

    draw_rounded_rect(frame, px, py, panel_w, panel_h, radius=14,
                       color=(25, 25, 25), alpha=0.92, border_color=LIME_GREEN, border_thickness=1)

    # Title
    draw_text_centered(frame, "LEADERBOARD", fw // 2, py + 28,
                        font=FONT_BOLD, scale=0.65, color=LIME_GREEN, thickness=1)

    # Header
    header_y = py + 52
    cv2.putText(frame, "RANK", (px + 15, header_y), FONT_REGULAR, 0.35, LIGHT_GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, "NAME", (px + 70, header_y), FONT_REGULAR, 0.35, LIGHT_GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, "TIME", (px + panel_w - 70, header_y), FONT_REGULAR, 0.35, LIGHT_GRAY, 1, cv2.LINE_AA)

    # Separator
    cv2.line(frame, (px + 10, header_y + 6), (px + panel_w - 10, header_y + 6), DARK_GRAY, 1)

    if not entries:
        draw_text_centered(frame, "No entries yet", fw // 2, py + 100,
                            font=FONT_REGULAR, scale=0.4, color=DARK_GRAY, thickness=1)
    else:
        for i, entry in enumerate(entries[:10]):
            ey = header_y + 28 + i * 28
            rank_color = TROPHY_GOLD if i == 0 else (WHITE if i < 3 else LIGHT_GRAY)
            cv2.putText(frame, f"#{i + 1}", (px + 18, ey), FONT_REGULAR, 0.4, rank_color, 1, cv2.LINE_AA)

            name = entry.get("name", "???")[:14]
            cv2.putText(frame, name, (px + 70, ey), FONT_REGULAR, 0.4, WHITE, 1, cv2.LINE_AA)

            t = entry.get("time_seconds", 0)
            mins = int(t) // 60
            secs = int(t) % 60
            cv2.putText(frame, f"{mins}:{secs:02d}", (px + panel_w - 60, ey),
                        FONT_REGULAR, 0.4, LIME_GREEN, 1, cv2.LINE_AA)


def draw_complete_card(frame, fw, fh, elapsed_str, player_name, cursor_visible=True):
    """Draw the completion overlay card."""
    # Darken + blur background
    blurred = cv2.GaussianBlur(frame, (31, 31), 0)
    dark = np.zeros_like(frame)
    cv2.addWeighted(blurred, 0.4, dark, 0.6, 0, frame[:])

    # Card
    card_w, card_h = 360, 310
    cx = (fw - card_w) // 2
    cy = (fh - card_h) // 2

    draw_rounded_rect(frame, cx, cy, card_w, card_h, radius=18,
                       color=(30, 30, 30), alpha=0.95, border_color=GREEN_SUCCESS, border_thickness=2)

    # Trophy
    draw_trophy_icon(frame, fw // 2, cy + 40, size=22, color=GREEN_SUCCESS)

    # COMPLETE!
    draw_text_centered(frame, "COMPLETE!", fw // 2, cy + 85,
                        font=FONT_BOLD, scale=0.9, color=GREEN_SUCCESS, thickness=2)

    # Time
    draw_clock_icon(frame, fw // 2 - 40, cy + 115, size=7, color=WHITE)
    draw_text_centered(frame, f"Time: {elapsed_str}", fw // 2, cy + 115,
                        font=FONT_REGULAR, scale=0.55, color=WHITE, thickness=1)

    # Name input field
    field_x = cx + 30
    field_y = cy + 145
    field_w = card_w - 60
    field_h = 40

    draw_rounded_rect(frame, field_x, field_y, field_w, field_h, radius=8,
                       color=(50, 50, 50), alpha=0.9, border_color=LIGHT_GRAY, border_thickness=1)

    if player_name:
        display_name = player_name
        if cursor_visible:
            display_name += "|"
        cv2.putText(frame, display_name, (field_x + 12, field_y + 27),
                    FONT_REGULAR, 0.5, WHITE, 1, cv2.LINE_AA)
    else:
        placeholder = "YOUR NAME"
        if cursor_visible:
            placeholder += " |"
        cv2.putText(frame, placeholder, (field_x + 12, field_y + 27),
                    FONT_REGULAR, 0.5, (100, 100, 100), 1, cv2.LINE_AA)

    # Submit button (green circle with arrow)
    btn_cx = cx + card_w - 55
    btn_cy = field_y + field_h // 2
    btn_r = 18
    cv2.circle(frame, (btn_cx, btn_cy), btn_r, GREEN_SUCCESS, -1, cv2.LINE_AA)
    draw_arrow_icon(frame, btn_cx, btn_cy, size=8, color=WHITE)

    # "Skip & Play Again" link
    skip_y = cy + card_h - 30
    tw, th = draw_text_centered(frame, "Skip & Play Again", fw // 2, skip_y,
                                 font=FONT_REGULAR, scale=0.42, color=LIME_GREEN, thickness=1)
    # Underline
    ux = fw // 2 - tw // 2
    cv2.line(frame, (ux, skip_y + 5), (ux + tw, skip_y + 5), LIME_GREEN, 1, cv2.LINE_AA)

    # Return hit areas
    submit_rect = (btn_cx - btn_r, btn_cy - btn_r, btn_r * 2, btn_r * 2)
    skip_rect = (fw // 2 - tw // 2 - 5, skip_y - th - 5, tw + 10, th + 15)

    return submit_rect, skip_rect


def draw_capture_frame_rect(frame, pt1, pt2):
    """Draw the yellow capture frame rectangle between two hand points."""
    x1, y1 = pt1
    x2, y2 = pt2

    # Draw dashed-style yellow rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), YELLOW, 2, cv2.LINE_AA)

    # Corner markers
    corner_len = 15
    corners = [
        (x1, y1, 1, 1), (x2, y1, -1, 1),
        (x1, y2, 1, -1), (x2, y2, -1, -1),
    ]
    for cx, cy, dx, dy in corners:
        cv2.line(frame, (cx, cy), (cx + corner_len * dx, cy), YELLOW, 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + corner_len * dy), YELLOW, 3, cv2.LINE_AA)


def draw_video_container(frame, video, vx, vy, vw, vh, radius=16):
    """
    Place the video feed into a rounded-corner container on the frame.
    Returns the video region coordinates.
    """
    resized = cv2.resize(video, (vw, vh))

    # Create mask for rounded corners
    mask = np.zeros((vh, vw), dtype=np.uint8)
    cv2.rectangle(mask, (radius, 0), (vw - radius, vh), 255, -1)
    cv2.rectangle(mask, (0, radius), (vw, vh - radius), 255, -1)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    cv2.circle(mask, (vw - radius, radius), radius, 255, -1)
    cv2.circle(mask, (radius, vh - radius), radius, 255, -1)
    cv2.circle(mask, (vw - radius, vh - radius), radius, 255, -1)

    # Apply mask
    roi = frame[vy:vy + vh, vx:vx + vw]
    mask_3ch = cv2.merge([mask, mask, mask])
    np.copyto(roi, resized, where=(mask_3ch > 0))

    return vx, vy, vw, vh


def point_in_rect(px, py, rx, ry, rw, rh):
    """Check if point (px, py) is inside rectangle (rx, ry, rw, rh)."""
    return rx <= px <= rx + rw and ry <= py <= ry + rh
