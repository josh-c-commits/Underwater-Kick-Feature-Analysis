"""Controlled changes in reach, partial visibility and crop review alignment."""
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import write_video
from test_pose_extraction import moving_boxes
from test_pose_experiment import sample

from analysis.cache import read_json
from analysis.crop_guidance import PARTS, contain, guide, motion_ok
from analysis.experiment_review import HEIGHT, WIDTH, Review, render_reviews
from analysis.pose_experiment import BASE, reference, search
from analysis.landmarks import LANDMARK_NAMES


def test_motion_relative_to_torso_allows_vertical_kick_and_no_probation():
    xy = np.zeros((6, len(PARTS), 2))
    xy[:, :, 0] = np.arange(6)[:, None] * 20
    xy[1, 4, 1] += 6
    xy[3, 4, 0] += 6
    seen = np.ones(xy.shape[:2], bool)
    seen[4, 4] = False
    ok = motion_ok(xy, seen, np.arange(6) / 60, np.full(6, 100.0))
    assert ok[:, 4].tolist() == [True, True, True, False, False, True]
    assert ok[:, :2].all()
    # More elapsed time makes the same horizontal displacement plausible.
    assert motion_ok(xy, seen, np.arange(6) / 20, np.full(6, 100.0))[3, 4]


def fixture(turn):
    n = 61
    sign = 1 if turn == "cw" else -1
    b = moving_boxes(frames=n, speed=-2 * sign)
    b["edge_left"] = b.box_x
    b["edge_right"] = b.box_x + 100
    pilot = pd.DataFrame({"frame": b.frame})
    for name, offset in zip(PARTS, (-26, 0, -50, 18, 41, 50)):
        pilot["left_" + name + "_x"] = (b.centroid_x + sign * offset) / 1920
        pilot["left_" + name + "_y"] = 300 / 1080
        pilot["left_" + name + "_visibility"] = 1.
    raw = dict(crop=np.column_stack([b.centroid_x - 80, np.tile([220, 160, 160], (n, 1))]),
               time_s=np.arange(n) / 60, presence=np.ones(n))
    return b, pilot, raw


@pytest.mark.parametrize("turn", ["cw", "ccw"])
def test_reach_respects_direction_and_excludes_clipped_bad_or_missing_evidence(turn):
    b, pilot, raw = fixture(turn)
    b.loc[5, "box_x"] = 0
    b.loc[5, "edge_right"] += 500
    b.loc[6, "merged"] = True
    pilot.loc[8, "left_foot_index_visibility"] = 0
    pilot.loc[9, "left_wrist_visibility"] = 0
    pilot.loc[10, ["left_foot_index_visibility", "left_wrist_visibility"]] = 0
    raw["presence"][11] = 0
    b.loc[12, "found"] = False
    g = guide(b, pilot, raw, (1920, 1080), turn)
    assert g.anchor.iloc[7:13].tolist() == ["both", "wrist", "toe", "torso", "carried", "track"]
    assert g.anchor[6] == "track" and not g.reference[6]
    assert g.span_px[5] == 100
    for i in [8, 9, 10]:
        assert g.left[i] == pytest.approx(b.centroid_x[i] - 55)
        assert g.right[i] == pytest.approx(b.centroid_x[i] + 55)
    raw["presence"][:] = 0
    assert (guide(b, pilot, raw, (1920, 1080), turn).anchor == "track").all()


@pytest.mark.parametrize("displacement", [-20, 20])
def test_anatomy_catches_persistent_error_even_when_velocity_matches(displacement):
    b, pilot, raw = fixture("cw")
    pilot.loc[15:25, "left_ankle_x"] += displacement / 1920
    g = guide(b, pilot, raw, (1920, 1080), "cw", "anatomy")
    assert g.ankle_anatomy_flag[23] and not g.ankle_used[23]
    assert g.anchor[23] == "wrist"
    assert g.anchor[26] == "both"
    assert guide(b, pilot, raw, (1920, 1080), "cw", "reach").anchor[23] == "both"


def test_shift_before_growing_and_preserve_square_at_edges():
    box = (100, 200, 100, 100)
    size = (400, 350)
    assert contain(box, (134, 216, 224, 260), size) == (116, 200, 100, 100)
    assert contain(box, (90, 210, 224, 260), size) == (90, 190, 120, 120)
    assert contain(box, (330, 450, 224, 260), size) == (280, 190, 120, 120)
    assert contain(box, (np.nan,) * 4, size) == box


def test_production_and_control_keep_unguided_poses():
    scales = reference({"a": sample()}, 2)

    def results(err):
        return dict(original_loss=err, grid={BASE: {"a": sample(err)}})

    result = search(lambda _: results(1), 1, 0, [BASE], scales, 1, .5, lambda _: results(2))
    winners = result["selected"]
    assert winners["production"]["loss"] == winners["control"]["loss"] > winners["direct"]["loss"]
    assert result["original_control"][0]["loss"] == 2


def test_review_aligns_actual_crop_keeps_lost_frame_and_reuses_video(tmp_path, monkeypatch):
    image = np.zeros((80, 120, 3), np.uint8)
    image[:, 40:100] = [200, 160, 30]
    video = write_video(tmp_path / "source.mp4", [image] * 3)
    b = moving_boxes(frames=3, lost=(3,))
    d = SimpleNamespace(video=video, size=(120, 80), boxes=b, rate=30, side="left",
                        labels=pd.DataFrame({"frame": b.frame}), eligible=np.ones(3, bool),
                        source={"video": "synthetic"})
    raw = dict(frame=np.arange(1, 4), crop=np.array([[40, 10, 60, 60]] * 2 + [[0] * 4]),
               time_s=np.arange(3) / 30, presence=np.array([.85, .2, np.nan]),
               image_tensor=np.full((3, 39, 5), 128., np.float32))
    path = tmp_path / "raw.npz"
    np.savez(path, **raw)
    review = Review(d, raw, "cw", BASE, "test")
    assert np.allclose(review.xy[0, LANDMARK_NAMES.index("left_hip")], (70, 40))
    assert review.accepted[0].all() and not review.accepted[1:].any()
    selected = {k: dict(thresholds=BASE) for k in ("linear", "lomb")}
    reports = {k: dict(raw=str(path)) for k in selected}
    cache = SimpleNamespace(data=d, guide=None, turn="cw")
    render_reviews(tmp_path, cache, selected, reports)
    index = read_json(tmp_path / "reviews/index.json")
    assert index["linear"] == index["lomb"]
    out = tmp_path / "reviews" / index["linear"]
    capture = cv2.VideoCapture(str(out))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
        frames = [capture.read()[1] for _ in range(3)]
        assert frames[0].shape[:2] == (HEIGHT, WIDTH)
        assert frames[0][320, 10, 0] > 150 and frames[2][320, 10, 0] < 50
    finally:
        capture.release()
    mtime = out.stat().st_mtime_ns
    render_reviews(tmp_path, cache, selected, reports)
    assert out.stat().st_mtime_ns == mtime
