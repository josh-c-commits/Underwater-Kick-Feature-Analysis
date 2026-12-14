"""Crop geometry is independent of scoring, clips and labels."""
import numpy as np
import pandas as pd
import pytest
from analysis.stable_crop import plan, envelope, reference_length


def scene(n=90):
    frame = np.arange(n)
    mid = 820 - 3.0 * frame
    df = pd.DataFrame(dict(
        frame=frame + 1, time_s=frame/60., sign=1., track_x=mid, track_y=350.,
        local=400., observed_length=400., available=True, clean=True, offset=.4,
        hand_weight=1., toe_weight=1., torso_weight=1., hand_x=mid-200,
        foot_x=mid+200, torso_x=mid-40, torso_y=350., left=mid-200, right=mid+200,
        top=260., bottom=450.))
    return df, np.tile((300, 100, 350, 350), (n, 1))


def test_zoom_constraint_is_bidirectional_and_time_based():
    t = np.array([0, .05, .1, .6, .61])
    needed = np.array([400., 400., 735., 510., 300.])
    width = envelope(needed, t, .7)
    assert np.all(width >= needed-1e-8)
    assert np.all(abs(np.diff(np.log(width))) <= .7*np.diff(t) + 1e-8)
    assert width[1] > needed[1] and width[3] > needed[3]


def test_margin_protects_hand_and_foot_during_switches():
    e, old = scene()
    e.loc[::2, "hand_weight"] = 0
    e.loc[1::2, "toe_weight"] = 0
    e.loc[38:45, "right"] += 100
    e.loc[15, "left"] -= 50
    w, log = plan(e, (1600, 800), old)
    assert (w[:, 2] == w[:, 3]).all()
    assert not log.missed_pilot.any()
    assert abs(log.centre_x.diff()).max() < 5
    assert abs(log.width.pct_change()).max() < .025


def test_collapse_in_silhouette_cannot_reset_observed_length():
    e, old = scene()
    e.loc[30:62, ["hand_weight","toe_weight","torso_weight"]] = 0.
    e.loc[30:62, "observed_length"] = np.nan
    e.loc[30:62, "local"] = 100
    e.loc[50, "hand_x"] = 1e6
    assert np.allclose(reference_length(e), 400)
    _, trace = plan(e, (1600, 800), old)
    assert trace.width.min() >= 480
    assert abs(trace.centre_x.diff()).max() < 5


def test_source_edge_and_full_loss_are_explicit():
    e, old = scene()
    e.loc[20, "left"] = 0.
    e.loc[24, "available"] = False
    w, log = plan(e, (1600, 800), old)
    assert np.all(w[24] == 0) and log.missed_pilot[20]
    assert np.all(w[:, :2] >= 0)
    assert np.all(w[:, :2] + w[:, 2:] <= [1600,800])
    e.loc[1, "time_s"] = 0.
    with pytest.raises(ValueError, match="timestamps"):
        plan(e,(1600,800),old)



def test_hand_space_is_direction_aware_and_cannot_pull_centre():
    e, old = scene()
    e["nose_x"] = e.track_x - 140
    _, standard = plan(e, (1600, 800), old, margin=.06)
    _, hand = plan(e, (1600, 800), old, margin=.06, hand_guard=True)
    assert (hand.width > standard.width).all()
    assert (hand.centre_x - standard.centre_x).abs().max() <= 1
    mirror = e.copy()
    mirror["sign"] = -1
    for key in ["nose_x", "hand_x", "foot_x", "torso_x", "track_x"]:
        mirror[key] = 1600 - e[key]
    mirror["left"], mirror["right"] = 1600 - e.right, 1600 - e.left
    _, opposite = plan(mirror, (1600, 800), old, margin=.06, hand_guard=True)
    assert (opposite.width - hand.width).abs().max() <= 1
    assert (opposite.centre_x + hand.centre_x - 1600).abs().max() <= 1


def test_short_clip_and_no_qualified_length_use_local_scale():
    data, prior = scene(1)
    data["observed_length"] = np.nan
    data["hand_weight"] = data["toe_weight"] = data["torso_weight"] = 0.
    data["hand_x"] = data["foot_x"] = data["torso_x"] = np.nan
    data["torso_y"] = np.nan
    assert reference_length(data)[0] == 400
    _, track = plan(data, (1600, 800), prior)
    assert np.isfinite(track.centre_x[0])


def test_tracking_loss_adds_space_without_making_an_observation():
    e, old = scene()
    e.loc[22:68, "clean"] = False
    _, plain = plan(e, (1600, 800), old)
    _, safe = plan(e, (1600, 800), old, protect_loss=True)
    assert safe.width[45] > plain.width[45]
    assert not safe.clean[45]
    assert (safe.centre_x - plain.centre_x).abs().max() < 1
