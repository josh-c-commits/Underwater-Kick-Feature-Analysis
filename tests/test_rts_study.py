"""Independent checks of the offline length smoother and the position comparison."""
import numpy as np
import pandas as pd

from analysis.hybrid_study import combine
from analysis.reach_filter import estimate, masking_check, variants
from test_stable_crop import scene


def test_two_times_match_direct_gaussian_conditioning():
    # Condition the first state on the second noisy position measurement.
    dt = .37
    t = np.array([0., dt])
    initial = np.array([400., 0.])
    p0 = np.diag([16.**2, 80.**2])
    f = np.array([[1., .6 * (1 - np.exp(-dt/.6))], [0., np.exp(-dt/.6)]])
    cross = (p0 @ f.T)[:, 0]
    variance = (f @ p0 @ f.T)[0, 0] + (.14*400)**2 * dt**3/3 + 16.**2
    expected = initial + cross / variance * 20
    expected_sd = np.sqrt(p0[0, 0] - cross[0]**2/variance)
    z = [400., 420.]
    result = estimate(t, z, z, rts=True)
    np.testing.assert_allclose([result.rts_length[0], result.rts_rate[0]], expected)
    np.testing.assert_allclose(result.rts_sd[0], expected_sd)
    np.testing.assert_allclose(result[['rts_length', 'rts_rate', 'rts_sd']].iloc[-1],
                               result[['filter_length', 'length_rate', 'length_sd']].iloc[-1])


def test_smoothing_leaves_forward_pass_and_prior_alone():
    t = np.arange(80) / 60.
    z = np.r_[np.nan, np.full(27, 400.), np.full(24, np.nan), np.full(28, 430.)]
    z[35] = 5000.
    base = np.full(len(t), 370.)
    forward = estimate(t, z, base)
    r = estimate(t, z, base, rts=True)
    pd.testing.assert_frame_equal(forward, r[forward.columns], check_exact=True)
    assert r.rts_length[0] == 370 and np.isnan(r.rts_sd[0])
    assert r.length_source[35] == 'outlier'
    assert 400 < r.rts_length[35] < 430
    assert (r.rts_sd.iloc[1:] <= r.length_sd.iloc[1:] + 1e-10).all()
    z[35] = np.nan
    np.testing.assert_allclose(r.rts_length, estimate(t, z, base, rts=True).rts_length)


def test_empty_prefix_only_or_one_valid_update():
    for z in ([np.nan, np.nan], [np.nan, 410.], [400., np.nan]):
        res = estimate([0., .15], z, [355., 355.], rts=True)
        np.testing.assert_allclose(res.rts_length, res.filter_length)
        np.testing.assert_allclose(res.rts_sd, res.length_sd)


def test_rts_crop_protects_endpoints_and_does_not_earn_coverage():
    evidence, initial = scene(130)
    evidence.loc[61:76, "clean"] = False
    evidence.loc[61:76, "observed_length"] = np.nan
    evidence.loc[65, "left"] -= 90
    for name, windows, trace in variants(evidence, (1600, 800), initial, rts=True):
        assert name in ("rts", "rts_pad")
        assert (windows[:, 2] == windows[:, 3]).all()
        assert not trace.missed_pilot.any()
        assert trace.clean.equals(evidence.clean)
        assert trace.length_source[65] == "predicted"
    result = masking_check(evidence, np.ones(130, bool), rts=True)
    assert set(result.method) == {"kalman", "compact", "rts"}
    assert np.allclose(result.sse_px, 0.)
    assert (result.groupby(["start_frame", "duration_s"]).size() == 3).all()


def test_hybrid_keeps_observations_and_requires_both_coordinates():
    linear = np.array([[1., 2.], [3., 4.], [5., 6.], [np.nan, np.nan]])
    lomb = np.array([[1., 2.], [7., 8.], [np.nan, np.nan], [1., 2.]])
    xy = combine(linear, lomb)
    np.testing.assert_array_equal(xy[:2], [[1., 2.], [3., 8.]])
    assert np.isnan(xy[2:]).all()
