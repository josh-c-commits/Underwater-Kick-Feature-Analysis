"""Estimated markers must never become measured landmarks."""

import numpy as np
import pandas as pd
import pytest

from analysis.annotate import ESTIMATE_COLOUR, draw_estimates
from analysis.export import follow_crop
from analysis.joint_trajectories import estimate, trajectories


def test_default_is_linear_only_in_intervals_bounded_by_clean_flanks():
    t = np.array([0., .02, .05, .12, .16, .50, .62, .66, .7, .74])
    xy = np.column_stack((100 + 20*t, 61 + 3*t))
    obs = xy.copy()
    obs[[0, 2, 4, 7, 9]] = np.nan
    clean = np.ones(len(t), bool)
    clean[7] = False
    result, sources = estimate(t, obs, clean, "hip")
    assert list(sources) == ["unsupported", "observed", "linear", "observed", "unsupported",
                             "observed", "observed", "unsupported", "observed", "unsupported"]
    np.testing.assert_allclose(result[2], xy[2])
    np.testing.assert_array_equal(result[sources=="observed"], obs[sources=="observed"])
    assert np.isnan(result[sources=="unsupported"]).all()
    with pytest.raises(ValueError, match="increasing"):
        estimate(t[::-1], obs, clean, "hip")


@pytest.mark.parametrize("joint", ["hip", "ankle"])
def test_rts_does_not_cross_a_merge_long_loss_or_timestamp_break(joint):
    t = np.arange(120)/60.
    t[90:] += 1.
    xy = np.column_stack([t, np.sin(8*t)])*100
    xy[5:10] = np.nan
    xy[50:73] = np.nan
    clean = np.ones(len(t), bool)
    clean[30] = False
    def smooth(positions):
        return estimate(t, positions, clean, joint, rts=True, scale=400)
    result, sources = smooth(xy)
    assert (sources[5:10] == "rts_gap").all()
    assert np.isnan(result[30]).all() and np.isnan(result[50:73]).all()
    assert (sources[73:] == "smoothed").all()
    for i in (31, 73, 90):
        changed = xy.copy()
        changed[i:] += 10000
        np.testing.assert_allclose(result[:i], smooth(changed)[0][:i], equal_nan=True)


def test_ankle_rts_reduces_noise_while_preserving_a_kick():
    t = np.arange(240)/60.
    y = 200 + 60*np.sin(3*np.pi*t)
    noisy = y + np.random.default_rng(7).normal(0., 5., len(y))
    fit, _ = estimate(t, np.column_stack([200+100*t, noisy]), np.ones(len(t), bool),
                      "ankle", scale=400, rts=True)
    assert np.mean((fit[:, 1]-y)**2) < np.mean((noisy-y)**2)
    assert .9 < np.ptp(fit[:, 1])/np.ptp(y) < 1.1


def test_joint_sources_are_independent_and_camera_motion_is_restored():
    n = 9
    t = np.arange(n)/60
    camera = np.array([0., 2., 4., 6., 20., 5., 3., 1., 0.])
    frames = np.arange(1, n+1)
    boxes = pd.DataFrame(dict(frame=frames, found=True, cam_dx=camera, cam_dy=0.,
                              conflict=False, merged=False, box_w=200))
    boxes.loc[6, "merged"] = True
    poses = pd.DataFrame(dict(frame=frames, right_hip_x=(145+camera)/320., right_hip_y=.5,
                              right_ankle_x=(230+camera)/320., right_ankle_y=.6,
                              right_hip_visibility=.8, right_ankle_visibility=.9))
    poses.loc[4, "right_hip_visibility"] = .1
    before = poses.copy()
    for rts in (False, True):
        out = trajectories(poses, boxes, (320, 180), t, eligible=frames > 1, rts=rts)
        assert out.side.eq("right").all()
        assert out.hip_x_px[4] == pytest.approx(165)
        assert not out.hip_observed[4] and out.ankle_observed[4]
        assert out.hip_source[4] == ("rts_gap" if rts else "linear")
        assert out.ankle_source[4] == ("smoothed" if rts else "observed")
        assert not out.hip_observed[0] and not out.ankle_observed[6]
        assert out.hip_source[6] == "unsupported"
        assert "hip_x_m" not in out
    pd.testing.assert_frame_equal(before, poses)


def test_estimated_marker_uses_actual_sliding_crop_and_ignores_unsupported_points():
    frame = np.zeros((240, 400, 3), np.uint8)
    row = dict(hip_source="linear", hip_x_px=360, hip_y_px=120, ankle_source="unsupported")
    image = follow_crop(frame, (390, 120), (160, 120), output_size=(320, 240),
                        hud=False, trajectory=row)
    green = (image == ESTIMATE_COLOUR).all(axis=2)
    assert green[108:132, 228:252].any()
    assert not frame.any()
    draw_estimates(frame, row, (0, 0, 200, 240))
    assert not frame.any()
