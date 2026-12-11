"""MediaPipe Hand 21-landmark set: names and skeleton connections (per hand)."""

from __future__ import annotations

HAND_SET_ID = "mediapipe_hand_21"

NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)
NUM_HAND_LANDMARKS = len(NAMES)

# finger name -> landmark indices from base to tip
FINGERS: dict[str, tuple[int, ...]] = {
    "thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20),
}

CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

# BGR colours per finger for the overlay
FINGER_COLORS: dict[str, tuple[int, int, int]] = {
    "thumb": (60, 120, 255), "index": (60, 220, 255), "middle": (80, 220, 80),
    "ring": (255, 180, 60), "pinky": (220, 80, 220),
}
