"""
puzzle.py — 3x3 sliding puzzle logic: slicing, shuffling, swap, and solve check.
"""

import random
import time
import cv2
import numpy as np


class PuzzleGame:
    """Manages the 3x3 tile puzzle state."""

    GRID_SIZE = 3

    def __init__(self):
        self.source_image = None       # Original captured square image
        self.tiles = []                # List of tile images (index = original position)
        self.order = list(range(9))    # Current tile arrangement (order[pos] = tile_id)
        self.solved_order = list(range(9))
        self.tile_size = 0
        self.timer_start = 0
        self.timer_elapsed = 0
        self.is_solved = False
        self.puzzle_rect = (0, 0, 0, 0)  # (x, y, w, h) on screen

    def init_from_image(self, image, display_size=360):
        """
        Slice a square image into 3x3 tiles and shuffle.
        display_size: pixel size for the puzzle on screen.
        """
        self.source_image = image
        self.tile_size = display_size // self.GRID_SIZE
        actual_display = self.tile_size * self.GRID_SIZE

        resized = cv2.resize(image, (actual_display, actual_display), interpolation=cv2.INTER_AREA)

        self.tiles = []
        ts = self.tile_size
        for row in range(self.GRID_SIZE):
            for col in range(self.GRID_SIZE):
                tile = resized[row * ts:(row + 1) * ts, col * ts:(col + 1) * ts].copy()
                self.tiles.append(tile)

        self.shuffle()
        self.timer_start = time.time()
        self.is_solved = False

    def shuffle(self):
        """Randomly shuffle tile order, ensuring it's not already solved."""
        self.order = list(range(9))
        while self.order == self.solved_order:
            random.shuffle(self.order)
        self.timer_start = time.time()
        self.is_solved = False

    def swap_tiles(self, pos_a, pos_b):
        """Swap tiles at two grid positions."""
        if pos_a == pos_b:
            return
        if 0 <= pos_a < 9 and 0 <= pos_b < 9:
            self.order[pos_a], self.order[pos_b] = self.order[pos_b], self.order[pos_a]
            self.check_solved()

    def check_solved(self):
        """Check if current order matches solved order."""
        if self.order == self.solved_order:
            self.is_solved = True
            self.timer_elapsed = time.time() - self.timer_start
        return self.is_solved

    def get_elapsed(self):
        """Get elapsed time in seconds."""
        if self.is_solved:
            return self.timer_elapsed
        return time.time() - self.timer_start

    def get_elapsed_str(self):
        """Get formatted elapsed time string (m:ss)."""
        elapsed = self.get_elapsed()
        mins = int(elapsed) // 60
        secs = int(elapsed) % 60
        return f"{mins}:{secs:02d}"

    def pixel_to_grid(self, px, py):
        """Convert a screen pixel position to grid position (0-8) or -1 if outside."""
        rx, ry, rw, rh = self.puzzle_rect
        if px < rx or py < ry or px >= rx + rw or py >= ry + rh:
            return -1
        col = (px - rx) // self.tile_size
        row = (py - ry) // self.tile_size
        col = min(col, self.GRID_SIZE - 1)
        row = min(row, self.GRID_SIZE - 1)
        return row * self.GRID_SIZE + col

    def render(self, frame, cx, cy, held_tile_pos=None, held_tile_pos_2=None):
        """
        Draw the puzzle grid centered at (cx, cy) on frame.
        held_tile_pos: grid position of tile being held (highlighted).
        Returns the puzzle rect (x, y, w, h).
        """
        ts = self.tile_size
        total = ts * self.GRID_SIZE
        x0 = cx - total // 2
        y0 = cy - total // 2
        self.puzzle_rect = (x0, y0, total, total)

        # Draw dark background behind puzzle
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0 - 4, y0 - 4), (x0 + total + 4, y0 + total + 4),
                       (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        held_positions = set()
        if held_tile_pos is not None and held_tile_pos >= 0:
            held_positions.add(held_tile_pos)
        if held_tile_pos_2 is not None and held_tile_pos_2 >= 0:
            held_positions.add(held_tile_pos_2)

        for pos in range(9):
            tile_id = self.order[pos]
            row, col = divmod(pos, self.GRID_SIZE)
            tx = x0 + col * ts
            ty = y0 + row * ts

            tile_img = self.tiles[tile_id]

            if pos in held_positions:
                # Held tile: slight scale-up + yellow border
                scale = 1.08
                new_size = int(ts * scale)
                offset = (new_size - ts) // 2
                scaled = cv2.resize(tile_img, (new_size, new_size), interpolation=cv2.INTER_LINEAR)

                # Drop shadow
                shadow_x = tx - offset + 3
                shadow_y = ty - offset + 3
                sh, sw = frame.shape[:2]
                s_x1 = max(0, shadow_x)
                s_y1 = max(0, shadow_y)
                s_x2 = min(sw, shadow_x + new_size)
                s_y2 = min(sh, shadow_y + new_size)
                if s_x2 > s_x1 and s_y2 > s_y1:
                    shadow_overlay = frame.copy()
                    cv2.rectangle(shadow_overlay, (s_x1, s_y1), (s_x2, s_y2), (0, 0, 0), -1)
                    cv2.addWeighted(shadow_overlay, 0.35, frame, 0.65, 0, frame)

                # Draw scaled tile
                draw_x = tx - offset
                draw_y = ty - offset
                fh, fw = frame.shape[:2]
                src_x1 = max(0, -draw_x)
                src_y1 = max(0, -draw_y)
                src_x2 = min(new_size, fw - draw_x)
                src_y2 = min(new_size, fh - draw_y)
                dst_x1 = max(0, draw_x)
                dst_y1 = max(0, draw_y)
                dst_x2 = dst_x1 + (src_x2 - src_x1)
                dst_y2 = dst_y1 + (src_y2 - src_y1)
                if src_x2 > src_x1 and src_y2 > src_y1:
                    frame[dst_y1:dst_y2, dst_x1:dst_x2] = scaled[src_y1:src_y2, src_x1:src_x2]

                # Yellow highlight border
                cv2.rectangle(frame, (tx - offset, ty - offset),
                              (tx - offset + new_size, ty - offset + new_size),
                              (77, 255, 200), 2)
            else:
                # Normal tile
                fh, fw = frame.shape[:2]
                dst_x1 = max(0, tx)
                dst_y1 = max(0, ty)
                dst_x2 = min(fw, tx + ts)
                dst_y2 = min(fh, ty + ts)
                src_x1 = dst_x1 - tx
                src_y1 = dst_y1 - ty
                src_x2 = src_x1 + (dst_x2 - dst_x1)
                src_y2 = src_y1 + (dst_y2 - dst_y1)
                if dst_x2 > dst_x1 and dst_y2 > dst_y1:
                    frame[dst_y1:dst_y2, dst_x1:dst_x2] = tile_img[src_y1:src_y2, src_x1:src_x2]

        # Grid lines
        for i in range(self.GRID_SIZE + 1):
            # Vertical
            lx = x0 + i * ts
            cv2.line(frame, (lx, y0), (lx, y0 + total), (255, 255, 255), 1, cv2.LINE_AA)
            # Horizontal
            ly = y0 + i * ts
            cv2.line(frame, (x0, ly), (x0 + total, ly), (255, 255, 255), 1, cv2.LINE_AA)

        # Outer border
        cv2.rectangle(frame, (x0 - 1, y0 - 1), (x0 + total + 1, y0 + total + 1),
                       (255, 255, 255), 2, cv2.LINE_AA)

        return self.puzzle_rect
