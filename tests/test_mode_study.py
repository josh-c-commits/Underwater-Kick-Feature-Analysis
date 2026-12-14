from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import mode_inference as inference, mode_study as study


def test_timestamps_are_elapsed_and_strict():
    assert inference.timestamps_ms([0., .0171, .0519]).tolist() == [0, 17, 52]
    for times in ([0., .0001], [1., .5], [0., np.nan]):
        with pytest.raises(ValueError):
            inference.timestamps_ms(times)


def test_one_graph_per_mode_same_upright_crop_and_no_fake_observation(monkeypatch):
    from mediapipe.tasks.python import vision

    seen = []
    created = []
    class Graph:
        def __init__(self, options):
            self.mode = options.running_mode
            created.append(self.mode)

        def detect(self, img):
            assert self.mode == vision.RunningMode.IMAGE
            return self.call(img, None)

        def detect_for_video(self, img, ms):
            assert self.mode == vision.RunningMode.VIDEO
            return self.call(img, ms)

        def call(self, img, ms):
            seen.append((ms, img.numpy_view()[0, -1].tolist()))
            return SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])

    monkeypatch.setattr(vision.PoseLandmarker, "create_from_options", lambda opts: nullcontext(Graph(opts)))
    image = np.zeros((20, 30, 3), np.uint8)
    image[5, 10] = (10, 20, 30)
    monkeypatch.setattr(inference.frames, "iter_frames", lambda _: enumerate([image]*3, 1))
    raw = dict(time_s=np.array([0., .020, .045]), frame=np.arange(1, 4),
               crop=np.array([[10, 5, 6, 6], [0]*4, [10, 5, 6, 6]]))
    data = SimpleNamespace(turn="cw", video="clip")
    result = inference._capture(data, raw, lambda im: im+5, "test.task", ["image", "video"])
    assert len(created) == 2
    assert seen == [(t, [35, 25, 15]) for t in [None, 0, None, 45]]
    assert result["video"]["returned"].tolist() == [0, 0, 0]
    assert np.isnan(result["image"]["image"]).all()


@pytest.mark.parametrize("turn, xy", [("cw", [.4, .3]), ("ccw", [.6, .7])])
def test_reprojection_selects_correct_target_and_keeps_missing_rows(turn, xy):
    boxes = pd.DataFrame(dict(frame=[1, 2], found=[True, True], centroid_x=[140, 140],
                              centroid_y=[80, 80]))
    data = SimpleNamespace(turn=turn, boxes=boxes, size=(400, 200))
    people = np.full((2, 2, 33, 5), np.nan)
    people[0, 0] = [.95, .95, 0., .99, .9]
    people[0, 1] = [.70, .40, 0., .88, .9]
    arrays = dict(frame=[1, 2], crop=np.array([[100, 50, 100, 100]]*2),
                  returned=[2, 0], image=people)
    table, choices = inference.project_tasks(arrays, data)
    assert choices == [1, -1]
    assert table.nose_x.iat[0] == pytest.approx((100+100*xy[0])/400)
    assert table.nose_y.iat[0] == pytest.approx((50+100*xy[1])/200)
    assert np.isnan(table.nose_x.iat[1])


def test_gaps_measure_actual_frame_durations_with_both_boundaries():
    t = np.array([0., .01, .06, .09, .2, .3])
    mask = np.array([False, True, True, True, True, True])
    available = np.array([False, False, True, True, False, False])
    holes = study.dropouts(t, 20, mask, available)
    assert [(g['first'], g['last']) for g in holes] == [(2, 2), (5, 6)]
    assert [g['seconds'] for g in holes] == pytest.approx([.05, .15])


def test_jitter_subtracts_camera_motion_and_never_crosses_missing_samples():
    cam = np.array([0., 2., -4., 3., 6., 0.])
    pos = np.arange(6.) + cam
    t = pd.DataFrame(dict(left_hip_x=pos/100, left_ankle_x=(pos+15)/100,
                          left_hip_y=.4, left_ankle_y=.6))
    boxes = pd.DataFrame(dict(cam_dx=cam, cam_dy=0.))
    mask = np.array([1, 1, 1, 0, 1, 1], bool)
    values = study.jitter(t, boxes, (100, 50), "left", mask)
    assert np.isfinite(values).nonzero()[0].tolist() == [1]
    assert values[1] == pytest.approx(0.)


def test_common_support_scores_only_shared_targets_and_reports_missing_speed():
    data = dict(a=dict(position_m=np.array([1., 100.]), speed_m_s=np.array([np.nan])),
                b=dict(position_m=np.array([2., np.nan]), speed_m_s=np.array([1.])))
    a, b = study.matched(data, ["a", "b"])
    assert a["position_m_n"] == 1
    assert (a["position_m_rmse"], b["position_m_rmse"]) == (1., 2.)
    assert a["speed_m_s_n"] == 0 and b["speed_m_s_rmse"] is None


def test_crop_diagnostic_flags_only_finite_points_outside_model_view():
    t = pd.DataFrame(dict(box_x=10., box_y=10., box_w=50., box_h=50.,
                          nose_x=[.3, .65, np.nan], nose_y=[.3, .3, np.nan]))
    assert study.outside_crop(t, (100, 100), "nose").tolist() == [False, True, False]
