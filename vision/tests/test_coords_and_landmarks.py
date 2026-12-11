import numpy as np
import pytest

from xdms_vision import coords
from xdms_vision.landmarks import CONNECTIONS, INDEX, NAMES, NUM_LANDMARKS


def test_mediapipe_to_canonical_flips_y_and_z():
    # MediaPipe: y down, z away from camera. Canonical: y up, z toward camera.
    assert coords.mediapipe_world_to_canonical((0.1, -0.5, 0.2)) == (0.1, 0.5, -0.2)


def test_conversions_preserve_handedness():
    assert np.isclose(np.linalg.det(coords.MEDIAPIPE_WORLD_TO_CANONICAL), 1.0)
    assert np.isclose(np.linalg.det(coords.CANONICAL_TO_BLENDER), 1.0)


def test_canonical_to_blender_up_axis():
    # Canonical +Y (up) becomes Blender +Z (up); canonical +Z (toward camera) becomes Blender -Y.
    assert coords.canonical_to_blender((0, 1, 0)) == (0, 0, 1)
    assert coords.canonical_to_blender((0, 0, 1)) == (0, -1, 0)


def test_mirror_is_display_only_involution():
    assert coords.mirror_image_x(coords.mirror_image_x(0.3)) == pytest.approx(0.3)


def test_landmark_set():
    assert NUM_LANDMARKS == 33 and len(set(NAMES)) == 33
    assert INDEX["left_hip"] == 23 and INDEX["right_foot_index"] == 32
    assert all(0 <= a < 33 and 0 <= b < 33 for a, b in CONNECTIONS)
