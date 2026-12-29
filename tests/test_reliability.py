"""Tests for opt-in association, confidence and skeleton experiments."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import auto_seeds, tracking_trials as trials
from analysis.association import Keyframe
from analysis.confidence_fit import ANATOMY, PARTS, Calibration, features, smooth
from analysis.overlap_study import choose_path
from test_auto_seeds import FPS, SIZE, baseline, sequence


def test_area_frozen_from_trusted_pilot_reset_in_each_pass():
    prior = trials.AreaPrior({1: 100, 2: 100, 3: 100, 4: 150, 5: 1000, 11: 220})
    assert prior(range(1, 7)) == {1: 100, 2: 100, 3: 100, 4: 100, 5: 110, 6: 110}
    assert prior([10, 11]) == {10: 220, 11: 220}
    assert prior([7, 8, 9]) == {}
    assert prior([5, 4, 3, 2, 1])[3] == 110
    with pytest.raises(ValueError):
        trials.AreaPrior({}, -.1)([1])


def test_straight_screen_requires_nose_finger_and_uncropped_chain():
    data = sequence(loss=False)
    boxes, poses = baseline(data), data["poses"]
    for key in ("nose", "right_index"):
        for k in ("x", "y", "visibility"):
            poses[key+"_"+k] = poses["right_wrist_"+k]
    poses.loc[1, "right_knee_y"] += .085
    poses.loc[2, "right_index_x"] = 1.0
    poses.loc[3, "nose_visibility"] = .1
    poses.loc[4, "box_w"] = 111
    boxes.loc[5, "box_y"] = 0
    boxes.loc[6, "conflict"] = True
    good, ratio = trials.straight_frames(boxes, poses, data["presence"], SIZE, "right")
    assert good[:8].tolist() == [True] + [False]*6 + [True]
    assert ratio[0] == 1 and ratio[1] < .96


def test_uncertainty_splits_at_absence_and_screens_out_untrusted_seeds():
    data = sequence()
    track = baseline(data)
    good = auto_seeds.clean(track)
    sigma = trials.uncertainty(track, FPS, [Keyframe(15)])
    assert np.isnan(sigma[14]) and np.isnan(sigma[50:]).all()
    assert np.isfinite(sigma[20])
    _, rejected = auto_seeds.refine(**data, trigger=~good, seed_ok=np.zeros_like(good))
    _, accepted = auto_seeds.refine(**data, trigger=~good, seed_ok=good)
    assert not rejected["automatic_frames"] and accepted["automatic_frames"]
    with pytest.raises(ValueError):
        auto_seeds.refine(**data, trigger=good[:-1])


def test_fragment_union_replaces_constituents_without_double_counting_or_crossing_absence():
    data = sequence(loss=False)
    track = baseline(data)
    i = 35
    track.loc[i, "found"] = False
    row = data["blobs"].iloc[i].to_dict()
    center = row["centroid_x"]
    pieces = pd.DataFrame([dict(row, area=600, box_x=x-20, box_w=40, centroid_x=x)
                           for x in (center-22, center+22, center+200)])
    good = auto_seeds.clean(track)
    grouped, log = trials.regroup(pieces, track, good, data["times"], [])
    assert sorted(grouped.area) == [600, 1200]
    assert log[0]["parts"] == 2 and log[0]["max_single"] < log[0]["reference_area"]/3
    assert grouped.area.sum() == pieces.area.sum()
    assert not trials.regroup(pieces, track, good, data["times"], [Keyframe(i+1)])[1]
    assert not trials.regroup(pieces, track, np.zeros_like(good), data["times"], [])[1]


def test_features_are_label_free_and_keep_rejected_samples():
    data = sequence(loss=False)
    boxes = baseline(data)
    poses = data["poses"]
    raw = dict(crop=poses[["box_x", "box_y", "box_w", "box_h"]].to_numpy(),
               time_s=data["times"], frame=poses.frame.to_numpy(), presence=data["presence"])
    raw["presence"][3] = .3
    d = SimpleNamespace(size=SIZE, side="right", eligible=np.ones(len(boxes), bool), boxes=boxes)
    table = features(d, raw, poses)
    hips = table.loc[table.part == "hip"]
    assert hips.valid.all() and not hips.trusted.iloc[3]
    assert not (table.part == "ankle").any()
    assert not table.loc[table.part == "nose", "valid"].any()


def test_cross_clip_calibration_fallback_and_monotone_parametric_variance():
    train = pd.DataFrame(dict(part=["hip"]*6, presence=[.1, .2, .4, .6, .85, .95],
                              visibility=.7, dx=[25, 24, 18, 10, 4, 2], dy=2, scale=100))
    test = train.assign(part="knee")
    for mode in ["parametric", "constant", "empirical"]:
        fit = Calibration.fit(train, mode)
        variance = fit.predict(test)
        assert np.allclose(variance, fit.predict(train))
        assert np.allclose(variance[:, 1], .02**2)
        if mode == "empirical":
            # A singleton cell shrinks more toward the overall mean than a full cell.
            assert variance[-1, 0] == pytest.approx((.02**2+5*np.mean((train.dx/100)**2))/6)
        else:
            assert (np.diff(variance[:, 0]) <= 1e-10).all()
        assert (variance[0, 0] > variance[-1, 0]) == (mode != "constant")
    with pytest.raises(ValueError):
        Calibration.fit(train.iloc[:0], "constant")


def series(n=15):
    rows = [pd.DataFrame(dict(part=p, x=np.full(n, i/10), y=np.zeros(n),
                              valid=True, trusted=True)) for i, p in enumerate(PARTS)]
    return pd.concat(rows, ignore_index=True), np.arange(n)/60, np.ones(n, bool), np.full((n*len(PARTS), 2), .02**2)


def test_weak_samples_cannot_extend_endpoints_or_bridge_bad_track():
    table, t, clean, variance = series()
    table.loc[[0, 4, 6, 14], "trusted"] = False
    table.loc[4, "x"] = 1.
    clean[6] = False
    hard = smooth(table, t, clean, variance, soft=False)
    soft = smooth(table, t, clean, variance, soft=True)
    assert np.isnan(soft[0, [0, 6, 14]]).all() and np.isnan(soft[:, 6]).all()
    assert abs(hard[0, 4, 0]) < 1e-7 < soft[0, 4, 0]
    variance[4] = .5**2
    weak = smooth(table, t, clean, variance)
    assert 0 < weak[0, 4, 0] < soft[0, 4, 0]/10
    assert np.isnan(smooth(table, t, clean, variance, limit=.025)[0, 4]).all()


def test_anatomy_pulls_a_displaced_knee_toward_its_neighbors():
    table, t, clean, variance = series()
    table.loc[4*len(t)+7, "x"] += .3
    independent = smooth(table, t, clean, variance)
    linked = smooth(table, t, clean, variance, anatomy=ANATOMY)
    assert 0 < ANATOMY < 1
    assert .4 < linked[4, 7, 0] < independent[4, 7, 0]
    assert np.allclose(linked[..., 1], 0)


def test_smoother_works_on_isolated_observations_and_rejects_bad_times():
    rows, t, clean, var = series()
    clean[:] = False
    assert np.isnan(smooth(rows, t, clean, var)).all()
    clean[4] = True
    assert np.allclose(smooth(rows, t, clean, var)[:, 4, 0], np.arange(6)/10)
    with pytest.raises(ValueError):
        smooth(rows, t[::-1], clean, var)


def test_pose_path_handles_slot_swaps_and_no_evidence():
    guide = np.zeros((6, 4))
    choices = np.ones((6, 2, 4))
    choices[[0, 2, 3], 0] = .1
    choices[1, 1] = .1
    choices[2, 1] = 0.
    choices[4, 0] = np.nan
    guide[5] = np.nan
    control = np.array([0, 0, 1, 0, 0, 1])
    assert choose_path(guide, choices, control, 1.).tolist() == [0, 1, 0, 0, 1, 1]
    assert choose_path(guide, choices, control, 1., 0.).tolist() == [0, 1, 1, 0, 1, 1]
