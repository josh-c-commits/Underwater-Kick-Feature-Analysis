"""Fixed, full-frame color experiments for the tracked landmark model."""

from __future__ import annotations

from functools import partial

import cv2
import numpy as np


def apply(frame, *, matrix):
    """Apply a spatially uniform affine transform with a single uint8 saturation."""
    return cv2.transform(frame, matrix)


def variants():
    """Use the same coefficients for every pixel, frame and swim.

    The blue and green ranges are compressed by the water, and very little
    red remains in the shadows. The two mixes estimate red from the other
    channels. These are model inputs, not estimates of true surface colors.
    """
    original = np.eye(3, 4)
    warm = np.array([[2.10, 0, 0, -335], [0, 1.56, 0, -116], [-1.10, 2.40, .04, 0]])
    rose = np.array([[2.40, 0, 0, -394], [0, 1.55, 0, -127], [-.42, 1.53, .16, 0]])
    gray = np.tile([.114, .587, .299, 0], (3, 1))

    def contrast(matrix):
        # Increase contrast around level 160, before any clipping.
        return 1.55 * matrix - np.array([0., 0., 0., 88.])

    for name, matrix in (
        ("mild", (original + warm) / 2),
        ("warm", warm),
        ("rose", rose),
        ("warm_contrast", contrast(warm)),
        ("contrast", contrast(original)),
        ("gray", gray),
    ):
        fn = partial(apply, matrix=matrix.astype(np.float32))
        yield name, fn, dict(bgr_affine=matrix.tolist(), dtype="uint8", scope="full_frame")
