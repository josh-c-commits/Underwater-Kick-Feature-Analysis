"""Regression tests for the optional joint search and axis-specific diagnostics."""
import numpy as np
import pandas as pd
import pytest

from analysis.axis_study import drift, matched_errors
from analysis.pose_experiment import BASE, reference, search
from analysis.reconstruction import AXES, AXIS_METHODS, bridge, gaps, residuals


@pytest.mark.parametrize("degree", [2, 3])
def test_polynomial_uses_original_flanks_and_actual_time_only(degree):
    t = 90 + np.cumsum(np.linspace(.012, .019, 90))
    u = t - t.mean()
    truth = np.column_stack([u**degree + 2*u, .75 - 3*u**2 + .12*u])
    obs = truth.copy()
    obs[:2] = obs[15:18] = obs[20:25] = obs[35:39] = obs[49:70] = obs[-2:] = np.nan
    clean = np.ones(len(t), bool)
    clean[37] = False
    result = bridge(t, obs, clean, .25, degree=degree)
    np.testing.assert_allclose(result[15:25], truth[15:25], atol=1e-10)
    assert np.isnan(result[[0, 1, 35, 36, 37, 38, 49, 65, 69, 88, 89]]).all()
    np.testing.assert_array_equal(result[np.isfinite(obs)], obs[np.isfinite(obs)])
    with pytest.raises(ValueError):
        bridge(t, obs, clean, .25, 2., degree=degree)


def test_polynomial_refuses_one_sided_or_too_little_support():
    t = np.arange(15) / 60.
    xy = np.column_stack([t, t**2])
    xy[1:4] = np.nan
    clean = np.ones(len(t), bool)
    assert np.isnan(bridge(t, xy, clean, .25, degree=3)[1:4]).all()
    xy[5:7] = np.nan
    clean[10] = False
    assert np.isnan(bridge(t, xy, clean, .25, degree=2)[5:7]).all()


def test_one_common_axis_choice_and_threshold_for_all_training_swims():
    def clip(preferred):
        estimates = {}
        for m in AXES:
            err = .1 if m == preferred else .2 if m == 'quadratic_lomb' else 1.
            r = residuals(np.array([err]), np.array([False]))
            estimates[m] = dict(position=r, speed=r)
        return dict(estimates=estimates, gaps=gaps([0, .1], [True, True]))

    clips = dict(front=clip("quadratic"), back=clip("lomb"))
    good = (.8, .5)
    def evaluate(point):
        both = dict(front=clip("linear"), back=clip("linear"))
        both["back"]["gaps"] = gaps([0, .1], [True, False])
        return dict(original_loss=1., grid={BASE: both, good: clips})

    result = search(evaluate, 2, 0, [BASE, good], reference(clips, 2), 1., .5, joint=True)
    for key in ("joint", "maximin_joint"):
        assert result['selected'][key]['axes'] == ('quadratic', 'lomb')
        assert result['selected'][key]['thresholds'] == good
    assert result['selected']['control']['method'] == 'direct'


def test_per_axis_matching_does_not_reward_missing_hard_targets():
    rows = []
    for m in AXIS_METHODS:
        for frame in (1, 2):
            x = .03 if frame == 1 else np.nan if m == 'lomb' else .9
            rows.append(dict(frame=frame, landmark="hip", block_frames=5, method=m,
                             error_x_m=x, error_depth_m=.04, error_m=np.hypot(x, .04)))
    result = matched_errors(pd.DataFrame(rows), "hip")
    assert (result.common == 1).all() and (result.targets == 2).all()
    np.testing.assert_allclose(result.x_cm, 3.)
    np.testing.assert_allclose(result.depth_cm, 4.)
    assert (result[result.method == 'lomb'].supported == 1).all()


def test_whole_curve_diagnostic_holds_each_click_out():
    t = np.linspace(0., 3., 12)
    hip = np.column_stack([t, t**2 + 1])
    hip[5] = np.nan
    hip[3, 1] += .1
    result = drift(t, hip)
    assert set(result.frame) == set(range(2, 12)) - {6}
    test = result.loc[(result.frame == 4) & (result.method == 'quadratic')].iloc[0]
    assert test.error_depth_m == pytest.approx(-.1)
    assert test.error_x_m == pytest.approx(0., abs=1e-12)
