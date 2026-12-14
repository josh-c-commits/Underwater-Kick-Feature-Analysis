import json
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from analysis import auto_seeds, seed_study
from analysis.association import Keyframe, save_keyframes
from analysis.landmarks import LANDMARK_NAMES
from analysis.tracking import boxes_from_candidates, candidates_path

from conftest import write_video

SIZE, FPS, COUNT = (640, 240), 30., 90
OFFSETS = [45, 22, 0, -19, -36, -45]


def sequence(reverse=False, direction=1, loss=True):
    """A silhouette fading in contrast. Area eventually falls under the original size gate."""
    blobs, poses = [], []
    for f in range(1, COUNT+1):
        step = COUNT+1-f if reverse else f
        x = 320 + direction * (f-45) * 3
        area = 2400 if step <= 25 or not loss else 1300 if step <= 50 else 600
        blobs.append(dict(frame=f, centroid_x=x, centroid_y=120, box_x=x-50, box_y=105,
                          box_w=100, box_h=30, area=area, edge_left=x-45, edge_right=x+45))
        row = dict(frame=f, box_x=x-65, box_y=55, box_w=130, box_h=130)
        for part, offset in zip(auto_seeds.PARTS, OFFSETS):
            row[f"right_{part}_x"] = (x+direction*offset)/SIZE[0]
            row[f"right_{part}_y"] = .5
            row[f"right_{part}_visibility"] = .95
        poses.append(row)
    first = blobs[-1 if reverse else 0]
    return dict(blobs=pd.DataFrame(blobs), camera=np.zeros((COUNT, 2)), fps=FPS, size=SIZE,
                keyframes=[Keyframe(first["frame"], first["centroid_x"], 120)],
                poses=pd.DataFrame(poses), presence=np.full(COUNT, .99),
                times=np.arange(COUNT)/FPS, side="right")


def baseline(data):
    return boxes_from_candidates(data["blobs"], data["camera"], FPS, SIZE[0], data["keyframes"])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
def test_recover_in_both_passes_and_directions(reverse, direction):
    data = sequence(reverse, direction)
    original = baseline(data)
    track, report = auto_seeds.refine(**data, baseline=original)
    assert (report["clean_before"], report["clean_after"], report["lost"]) == (50, 90, 0)
    assert len(report["automatic_frames"]) == 1
    mark, = report["automatic_frames"]
    assert track.automatic_seed.sum() == 1 and track.automatic_seed.iloc[mark-1]
    assert track.source.iloc[mark-1] == "detected"
    assert (track.source == "keyframe").sum() == len(data["keyframes"]) == 1
    assert np.allclose(track.centroid_x, data["blobs"].centroid_x)
    assert original.found.sum() == 50
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("issue", ["pose", "visibility", "nan", "bad_crop", "inverted",
                                   "too_short", "competing", "wrong_direction", "no_gap"])
def test_skip_unsupported_or_unnecessary_seeds(issue):
    data = sequence(loss=issue != "no_gap")
    poses = data["poses"]
    if issue == "pose":
        data["presence"][:] = .65
    if issue == "visibility":
        poses["right_ankle_visibility"] = .35
    if issue == "nan":
        poses["right_wrist_y"] = np.nan
    if issue == "bad_crop":
        poses["box_w"] = 90
    if issue == "inverted":
        poses["right_knee_x"] = poses["right_shoulder_x"]
    if issue == "too_short":
        for part in auto_seeds.PARTS:
            name = f"right_{part}_x"
            poses[name] = .5 * (poses[name] + poses.right_hip_x)
    if issue == "competing":
        other = data["blobs"].copy()
        other[["centroid_y", "box_y"]] += 9
        data["blobs"] = pd.concat([data["blobs"], other], ignore_index=True)
    if issue == "wrong_direction":
        data["camera"][:, 0] = np.arange(COUNT)*5
    track, report = auto_seeds.refine(**data)
    assert not report["automatic_frames"] and not report["proposals"]
    pd.testing.assert_frame_equal(track.drop(columns="automatic_seed"), baseline(data))


def test_absence_is_an_absolute_boundary():
    data = sequence()
    data["keyframes"].append(Keyframe(62))
    track, report = auto_seeds.refine(**data)
    assert report["automatic_frames"] and report["absent_frames"] == [62]
    assert track.found.iloc[:61].all() and not track.found.iloc[61:].any()


def test_failed_replay_does_not_promote_good_pose_or_invent_missing_blobs():
    data = sequence()
    data["blobs"] = data["blobs"].iloc[:50]
    track, report = auto_seeds.refine(**data)
    assert report["proposals"][0]["decision"] == "no_gain"
    assert not track.found.iloc[50:].any()
    assert not report["automatic_frames"]


def test_reject_missed_identity_and_bad_alignment():
    data = sequence()
    original = baseline(data)
    with pytest.raises(ValueError, match="manual"):
        auto_seeds.refine(**dict(data, keyframes=[]))
    with pytest.raises(ValueError, match="aligned"):
        auto_seeds.refine(**dict(data, times=np.zeros(COUNT)))
    with pytest.raises(ValueError, match="aligned"):
        auto_seeds.refine(**dict(data, poses=data["poses"].iloc[::-1]))
    original.loc[25, "centroid_x"] += 30
    with pytest.raises(ValueError, match="pilot track"):
        auto_seeds.refine(**data, baseline=original)


@pytest.mark.parametrize("error", ["jump", "lost", "conflict"])
def test_reject_regressions_even_with_more_detections(error):
    data = sequence()
    original = baseline(data)
    trial = baseline(sequence(loss=False))
    if error == "jump":
        trial.loc[18, "centroid_x"] += 45
    if error == "lost":
        trial.loc[18, "found"] = False
    if error == "conflict":
        trial.loc[18, "conflict"] = True
    assert auto_seeds._validate_trial(original, trial, 50, 90) != "accepted"


def test_study_keeps_inputs_writes_video_and_reuses_raw_data(tmp_path, monkeypatch):
    data = sequence()
    marks, boxes, out = tmp_path/"seed.json", tmp_path/"boxes.csv", tmp_path/"trial"
    images = []
    for x in data["blobs"].centroid_x:
        image = np.full((SIZE[1], SIZE[0], 3), 170, np.uint8)
        cv2.rectangle(image, (x-50, 105), (x+50, 135), (30, 80, 130), -1)
        images.append(image)
    video = write_video(tmp_path/"clip.mp4", images, FPS)
    save_keyframes(str(marks), data["keyframes"], video)
    baseline(data).to_csv(boxes, index=False)
    data["blobs"].to_csv(candidates_path(str(boxes)), index=False)
    saved = marks.read_bytes(), boxes.read_bytes()
    model = tmp_path/"model.task"
    model.write_bytes(b"test")
    calls = []

    class FakePose:
        def __init__(self, *args):
            self.interpreter = self
            self.presence_index = 1

        def get_tensor(self, index):
            return np.array(.99)

        def detect(self, rgb):
            calls.append(1)
            joints = [SimpleNamespace(x=.5, y=.5, z=0., visibility=.95) for _ in LANDMARK_NAMES]
            for part, offset in zip(auto_seeds.PARTS, OFFSETS):
                joints[LANDMARK_NAMES.index("right_"+part)].y = .5 - offset/125
            return [joints], []

    monkeypatch.setattr(seed_study, "TrackedPose", FakePose)
    args = [video, str(boxes), "--keyframes", str(marks), "--out", str(out), "--model", str(model),
            "--side", "right"]
    seed_study.main(args)
    total = len(calls)
    report = json.loads((out/"seeds.json").read_text())
    assert report["observed_pairs_before"] == 50 and report["observed_pairs_after"] == 90
    assert report["automatic_frames"]
    assert saved == (marks.read_bytes(), boxes.read_bytes())
    assert seed_study.frames.frame_count(str(out/"preview.mp4")) == COUNT
    seed_study.main(args)
    assert total > 0 and len(calls) == total
    with pytest.raises(ValueError, match="separate"):
        seed_study.main(args + ["--out", str(tmp_path)])


def test_reject_an_oncoming_swimmer_after_the_anchor():
    data = sequence()
    trial = baseline(sequence(loss=False))
    trial.loc[50:, "centroid_x"] = trial.centroid_x.iloc[49] - np.arange(1, 41)*3
    assert auto_seeds._validate_trial(baseline(data), trial, 50, 90) == "recovery_jump"


def test_no_seed_from_a_merged_or_conflicting_frame():
    data = sequence()
    boxes = baseline(data)
    boxes.loc[20:39, "merged"] = True
    boxes.loc[40:49, "conflict"] = True
    # Only frames 21-50 have acceptable landmarks, all excluded by the initial track.
    data["presence"][:20] = .1
    options = auto_seeds._proposals(boxes, data["blobs"], data["keyframes"], data["poses"],
                                    data["presence"], data["times"], SIZE, "right",
                                    auto_seeds.SeedPolicy(), Counter())
    assert not list(options)


def test_cached_preview_requires_matching_recording_and_retains_comparison_side(tmp_path, monkeypatch):
    import analysis
    from analysis.cache import fingerprint, write_json
    data = sequence()
    marks, boxes, out = tmp_path/"seed.json", tmp_path/"boxes.csv", tmp_path/"trial"
    save_keyframes(str(marks), data["keyframes"])
    baseline(data).to_csv(boxes, index=False)
    data["blobs"].to_csv(candidates_path(str(boxes)), index=False)
    video, model = tmp_path/"clip.mp4", tmp_path/"model.task"
    video.write_bytes(b"clip")
    model.write_bytes(b"model")
    source = dict(video=fingerprint(video), track=fingerprint(boxes))
    raw = tmp_path/"mild/raw.npz"
    raw.parent.mkdir()
    np.savez(raw, presence=data["presence"], time_s=data["times"])
    recipe = dict(source, backend="tracked", orientation="ccw", model=fingerprint(model))
    write_json(raw.with_suffix(".json"), dict(sha256=fingerprint(raw), recipe=recipe))
    write_json(tmp_path/"preview.json", dict(raw=fingerprint(raw), side="right", turn="ccw",
               thresholds=[.6, .5], trajectory_rts=False, model=fingerprint(model),
               source=source, observed_pairs=50))
    monkeypatch.setattr(seed_study.frames, "fps", lambda _: FPS)
    monkeypatch.setattr(seed_study.frames, "frame_size", lambda _: SIZE)
    def render(args):
        assert not args.trajectory_rts and args.side == "right"
        assert args.boxes != boxes and args.out == out
        assert pd.read_csv(args.boxes).automatic_seed.sum() == 1
        write_json(out/"preview.json", {"observed_pairs": 86})
    monkeypatch.setattr(analysis, "pose_cache",
                        SimpleNamespace(project=lambda *_: data["poses"]), raising=False)
    monkeypatch.setattr(analysis, "pose_preview", SimpleNamespace(run=render), raising=False)
    args = [str(video), str(boxes), "--keyframes", str(marks), "--model", str(model),
            "--out", str(out), "--side", "right", "--preview", str(tmp_path)]
    seed_study.main(args)
    report = json.loads((out/"seeds.json").read_text())
    assert (report["observed_pairs_before"], report["observed_pairs_after"]) == (50, 86)
    video.write_bytes(b"other clip")
    with pytest.raises(ValueError, match="matching"):
        seed_study.main(args)
