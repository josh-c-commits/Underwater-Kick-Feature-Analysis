from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import groundtruth, label_motion as motion, pointpicker
from analysis.cache import fingerprint, write_json
from analysis.cli import main


def test_dense_queue_clips_and_deduplicates_windows_and_keeps_missed_frames():
    n = 160
    f = np.arange(1, n + 1)
    sample = pd.DataFrame(dict(frame=f, eligible=(f >= 9) & (f <= 149),
                               automatic_turn=None, hip_depth_m=np.nan))
    sample.loc[[0, 9, 10, 147], "automatic_turn"] = ["deep", "shallow", "deep", "shallow"]
    sample.loc[30:32, "hip_depth_m"] = [0., .12, 0.]
    foot = np.full(n, np.nan)
    foot[119:122] = [0., -.1, 0.]
    q = motion.review_frames(sample, 60, .04, foot).set_index("frame")
    assert q.index.tolist() == list(range(9, 150))
    assert q.index[q.centers].tolist() == [10, 11, 32, 121, 148]
    assert q.loc[32, "hip"] == "deep" and q.loc[121, "foot_relative"] == "shallow"
    assert q.loc[9:14, "turns"].all() and not q.loc[15, "turns"]
    assert q.loc[145:149, "turns"].all()
    assert q.index[q.regular].tolist() == list(range(9, 150, 6))
    assert q.index[q.dense].tolist() == list(range(49, 109))
    assert (q["all"] == (q.turns | q.regular | q.dense)).all()
    empty = motion.review_frames(sample.assign(automatic_turn=None, hip_depth_m=np.nan), 60, .04)
    assert not empty.turns.any() and empty.regular.any() and empty.dense.sum() == 60


def test_resumes_missing_only_keeps_old_clicks_and_one_foot(tmp_path, moving_square_video, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = str(moving_square_video)
    original = groundtruth.labels_path(video)
    groundtruth.write_labels(original, {1: {"nose": (20., 20.), "left_hip": (33., 35.),
                                            "left_ankle": (30., 20.), "left_foot_index": None}}, 320, 160)
    original_hash = fingerprint(original)
    folder = tmp_path / "out" / "test"
    folder.mkdir(parents=True)
    data = SimpleNamespace(name="test", video=video, out=folder, size=(320, 160), side="left",
                           source=dict(video="v", labels=original_hash), eligible=np.array([True, True]),
                           boxes=pd.DataFrame(dict(frame=[1, 2])))
    monkeypatch.setattr(motion, "Evaluation", lambda *a: data)
    write_json("workflow.json", {})
    path = folder / "motion-foot_index.csv"
    path.write_text("frame,all\n1,True\n2,True\n")
    write_json(path.with_suffix(".json"), dict(source=data.source, foot="foot_index", queue=fingerprint(path)))
    calls = []

    def place(image, names, existing, **kwargs):
        assert not existing
        calls.append(names)
        if len(calls) == 2:
            return None
        return {name: (70., 70.) for name in names}

    monkeypatch.setattr(pointpicker, "label_keypoints", place)
    args = ["label-motion", "test"]
    main(args)
    assert calls[0] == ["left_wrist", "left_shoulder", "left_knee"]
    main(args + ["--pair-only"])
    assert calls[2] == ["left_hip", "left_foot_index"]
    main(args)
    assert calls[3] == ["nose", "left_wrist", "left_shoulder", "left_knee"]
    main(args)
    assert len(calls) == 4
    saved = groundtruth.read_labels("data/motion-labels/foot_index/test.csv", 320, 160)
    assert saved[1]["left_foot_index"] is None
    assert saved[1]["left_hip"] == pytest.approx((33., 35.))
    assert all(set(points) == set(motion.landmarks("left", "foot_index")) for points in saved.values())
    assert fingerprint(original) == original_hash
    assert "right_foot_index" not in motion.landmarks("right", "ankle")
    path.write_text("frame,all\n1,True\n3,True\n")
    with pytest.raises(ValueError, match="inputs changed"):
        main(args)


def test_bad_windows_receipt_refused(tmp_path):
    path = tmp_path / "test" / "mild" / "raw.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"stale")
    write_json(path.with_suffix(".json"), dict(recipe={}, sha256="unrelated"))
    data = SimpleNamespace(name="test", boxes=pd.DataFrame(dict(centroid_x=np.arange(60))))
    with pytest.raises(ValueError, match="do not match"):
        motion.saved_poses(data, tmp_path)
