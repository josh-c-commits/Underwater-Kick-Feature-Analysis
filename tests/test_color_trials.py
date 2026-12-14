"""Color changes must not change spatial inputs or leak between trials."""

import numpy as np

from analysis.color_trials import variants


def test_receipts_reproduce_full_frame_transform_on_unmodified_input():
    # Include dark borders, water, a shadow, and a bright highlight.
    pixels = np.array([[[0, 0, 0], [250, 188, 18]],
                       [[207, 154, 11], [255, 250, 237]]], dtype=np.uint8)
    original = pixels.copy()
    outputs = set()
    for _, apply, params in variants():
        result = apply(pixels)
        assert params["scope"] == "full_frame"
        assert np.array_equal(pixels, original)
        assert not np.shares_memory(result, pixels)
        assert result.dtype == pixels.dtype and result.shape == pixels.shape
        matrix = np.array(params["bgr_affine"])
        expected = original @ matrix[:, :3].T + matrix[:, 3]
        np.testing.assert_allclose(result, np.clip(expected, 0, 255), atol=.6)
        outputs.add(result.tobytes())
    assert len(outputs) == 6


def test_unchanging_control_channels_and_deterministic_replay():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (16, 24, 3), dtype=np.uint8)
    settings = {name: fn for name, fn, _ in variants()}
    gray = settings["gray"](image)
    assert np.array_equal(gray[:, :, 0], gray[:, :, 1])
    assert np.array_equal(gray[:, :, 1], gray[:, :, 2])
    neutral = np.full_like(image, 160)
    assert np.array_equal(settings["contrast"](neutral), neutral)
    a = settings["warm"](image)
    settings["rose"](image)
    assert np.array_equal(a, settings["warm"](image))
    assert not np.array_equal(a, settings["mild"](image))
