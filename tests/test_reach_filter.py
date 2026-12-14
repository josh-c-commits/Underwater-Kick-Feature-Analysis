import numpy as np
import pytest

from analysis.reach_filter import estimate, variants
from test_stable_crop import scene


def test_constant_length_and_uncertainty_during_dropout():
    t = np.arange(180)/60.
    z = np.full(180, 400.)
    z[50:90] = np.nan
    d = estimate(t, z, np.full(180, 200.))
    assert np.allclose(d.filter_length, 400)
    assert d.length_source[55] == "predicted"
    assert d.length_sd[89] > d.length_sd[60] > d.length_sd[49]
    assert 0 < d.pad_px[89] <= 40 and d.pad_px[90] == 0
    assert d.length_sd[90] < d.length_sd[89]


def test_filter_does_not_jump_to_fragment_or_merged_length():
    t = np.arange(60)/60.
    z = np.full(60, 500.)
    z[28:30] = [120., 1200.]
    d = estimate(t, z, z)
    assert d.length_source[28:30].tolist() == ["outlier", "outlier"]
    assert np.allclose(d.filter_length, 500)


def test_irregular_pts_preserve_a_rate_and_damp_it_after_loss():
    t = np.r_[np.arange(100)/60., 2., 3., 4.]
    z = 500 - 25*t
    z[100:] = np.nan
    d = estimate(t, z, np.full(len(t), 500.))
    assert d.length_rate[99] < 0
    assert abs(d.length_rate[102]) < abs(d.length_rate[100])
    assert d.filter_length[102] < d.filter_length[99]
    assert d.unobserved_s[102] == pytest.approx(4.-99/60)
    with pytest.raises(ValueError):
        estimate([0, 0], [1, 1], [2, 2])


def test_no_evidence_and_separate_filter_outputs():
    e, boxes = scene()
    e["observed_length"] = np.nan
    for _, _, meta in variants(e, (1600, 800), boxes):
        assert (meta.length_source == "prior").all()
        assert np.allclose(meta.filter_length, e.local)
    e["observed_length"] = 400.
    e.loc[20:55, "clean"] = False
    e.loc[20:55, "observed_length"] = np.nan
    (a, wa, m), (b, wb, u) = variants(e, (1600, 800), boxes)
    assert a == "kalman" and b == "kalman_pad"
    assert (m.length_source[20:56] == "predicted").all()
    assert wb[50, 2] > wa[50, 2]
    assert m.clean.equals(u.clean) and not m.clean[35]



def test_mask_hides_spans_before_rolling_estimation():
    from analysis.reach_filter import masking_check
    e, _ = scene(130)
    result = masking_check(e, np.ones(len(e), bool))
    assert set(result.duration_s) == {.10, .25, .50}
    assert set(result.method) == {"compact", "kalman"}
    assert np.allclose(result.sse_px, 0)
    assert not len(masking_check(e, np.zeros(len(e), bool)))
