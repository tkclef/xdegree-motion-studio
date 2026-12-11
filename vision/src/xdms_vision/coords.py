"""THE single coordinate-convention module (see docs/architecture.md).

Canonical xDMS frame (``xdms_canonical_v1``):
    right-handed, +X to the camera's right, +Y up, +Z toward the camera,
    units metres, origin at the midpoint of the hips.
    3D values from a single RGB camera are ESTIMATES (no measured depth/scale/root translation).

MediaPipe world landmarks: x right, y down, z away from camera, metres, hip-centred.
    -> canonical: (x, -y, -z). Two axes flipped, so handedness is preserved (det = +1).

Image landmarks stay in MediaPipe image space: normalized [0,1], origin top-left, +y down, UNMIRRORED.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

CANONICAL_FRAME = "xdms_canonical_v1"

MEDIAPIPE_WORLD_TO_CANONICAL = np.diag([1.0, -1.0, -1.0])
# Canonical (Y-up) -> Blender (Z-up, -Y forward). Used by the Blender add-on in a later phase.
CANONICAL_TO_BLENDER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

COORDINATES_MANIFEST = {
    "frame": CANONICAL_FRAME,
    "units": "metres",
    "up": "+Y",
    "handedness": "right",
    "origin": "hip_midpoint",
    "world_3d": "estimated_monocular",
    "image_mirrored": False,
}


def mediapipe_world_to_canonical(xyz: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = xyz
    return (float(x), float(-y), float(-z))


def canonical_to_blender(xyz: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = xyz
    return (float(x), float(-z), float(y))


def mirror_image_x(x_norm: float) -> float:
    """Display-only horizontal mirroring of a normalized image x coordinate."""
    return 1.0 - x_norm
