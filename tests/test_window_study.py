from types import SimpleNamespace

import numpy as np
import pandas as pd

from analysis import stable_pose, window_study as study


def test_replay_uses_exact_window_and_caches_raw_outputs(tmp_path, monkeypatch):
    model = tmp_path / "test.task"
    model.write_bytes(b"test")
    video = np.zeros((12, 20, 3), np.uint8)
    video[4, 6] = (10, 20, 30)
    seen, transforms = [], []

    class Net:
        def __init__(self, *a, **kw):
            pass

        def infer_raw(self, rgb):
            seen.append(rgb.copy())
            return .04, np.full((39, 5), 2.5), np.zeros((39, 3))

    def correct(frame):
        transforms.append(frame.shape)
        return frame + 5

    d = SimpleNamespace(name="trial", source=dict(video="a", track="b"),
                        boxes=pd.DataFrame({"frame": [1, 2]}), video="test")
    monkeypatch.setattr(stable_pose, "TrackedPose", Net)
    monkeypatch.setattr(stable_pose, "version", lambda _: "test")
    monkeypatch.setattr(stable_pose.frames, "iter_frames", lambda _: enumerate([video]*2, 1))
    pilot = dict(frame=np.array([1, 2]), time_s=np.array([0., .02]), presence=np.zeros(2),
                 image_tensor=np.zeros((2, 39, 5)), world_tensor=np.zeros((2, 39, 3)))
    crops = np.array([[6, 4, 4, 4], [0, 0, 0, 0]])

    def run(level, redo=False):
        return stable_pose.infer(d, model, pilot, "cw", tmp_path, {"v": crops},
                           {"v": (correct, {"level": level})}, redo=redo)["v"]

    raw = run(1)
    assert seen[0][0, -1].tolist() == [35, 25, 15]
    assert transforms == [(12, 20, 3)]
    assert raw["presence"][0] == .04 and np.isnan(raw["presence"][1])
    assert run(1)["image_tensor"][0, 32, 0] == 2.5 and len(seen) == 1
    run(2)
    crops[0, 0] = 8
    run(2)
    assert len(seen) == 3
    run(2, redo=True)
    assert len(seen) == 4
    (tmp_path / "v" / "raw.json").write_text("{")
    run(2)
    assert len(seen) == 5


def test_stable_csv_has_full_frame_and_world_coordinates_and_no_gap_fills(tmp_path):
    raw = dict(frame=np.arange(1, 5), presence=np.array([.6, .59, np.nan, 1.]),
               crop=np.array([[10, 20, 40, 40]]*3 + [[0, 0, 0, 0]]),
               image_tensor=np.tile([64., 128., 16., 0., 0.], (4, 39, 1)),
               world_tensor=np.tile([1., 2., 3.], (4, 39, 1)))
    path = tmp_path / "poses.csv"
    stable_pose.write_poses(path, raw, "cw", (200, 100))
    poses = pd.read_csv(path)
    assert poses.shape == (4, 5+33*7)
    assert poses.frame.tolist() == [1, 2, 3, 4]
    assert poses.box_w.tolist() == [40, 40, 40, 0]
    assert poses.iloc[1:, 5:].isna().all().all()
    assert poses.loc[0, ["nose_x", "nose_y", "nose_z", "nose_visibility"]].tolist() == [
        .15, .5, .0625, .5]
    assert poses.loc[0, ["nose_wx", "nose_wy", "nose_wz"]].tolist() == [2., -1., 3.]


def test_common_errors_exclude_unsupported_and_keep_the_same_labels():
    pos = pd.DataFrame(dict(x_m=[1., 100.], depth_m=[0., 0.],
                            truth_x_m=[1., 0.], truth_depth_m=[1., 0.]))
    spd = pd.DataFrame(dict(mean_m_s=[1., np.nan], truth_mean_m_s=[2., 3.]))
    other = pos.copy()
    other.loc[1, "x_m"] = np.nan
    other.loc[0, "depth_m"] = 1
    out = study.common((pos, spd), (other, spd))
    assert out["position_common"] == out["speed_common"] == 1
    assert out["position_before"] == 1 and out["position_after"] == 0


def test_color_followup_scores_same_arrays_at_production_cutoffs(tmp_path, monkeypatch):
    data = SimpleNamespace(name="test")
    arrays = {name: object() for name in ("kalman", "mild", "compact_mild")}
    for name in arrays:
        (tmp_path / name).mkdir()
        (tmp_path / name / "raw.npz").write_bytes(name.encode())
    pos = pd.DataFrame(dict(x_m=[1.], depth_m=[0.], truth_x_m=[1.], truth_depth_m=[1.]))
    spd = pd.DataFrame(dict(mean_m_s=[1.], truth_mean_m_s=[2.]))
    refs = dict.fromkeys(("previous", "production", "mild"), (pos, spd))
    checked = []

    def replay(d, raw, turn, scales, pair, folder):
        assert raw is arrays[folder.name] and pair == study.BASE
        checked.append(folder.name)
        return {"poses": 1}, (pos, spd)

    videos = []
    monkeypatch.setattr(study, "score_set", replay)
    monkeypatch.setattr(study, "geometry", lambda *_: {})
    monkeypatch.setattr(study, "review", lambda *args: videos.extend(args[-1]))
    study.compare_mild(data, tmp_path, "cw", arrays, {}, {}, None, refs)
    assert set(checked) == set(arrays)
    assert videos == [("kalman", "mild"), ("mild", "compact_mild")]
    folder = tmp_path / "production-cutoffs"
    assert not list(folder.rglob("*.npz"))
    assert set(pd.read_csv(folder / "matched.csv").baseline) == {
        "kalman", "compact_mild", "production", "previous", "mild_original_cutoffs"
    }
