"""Exercise the real CLI and video path, substituting only clicks/pose inference."""
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import pointpicker, tracking, workflow
from analysis.cache import fingerprint, read_json, write_json
from analysis.calibration import Calibration
from analysis.cli import main


@pytest.fixture
def project(tmp_path, moving_square_video, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = Path("data/raw/trial.mp4")
    raw.parent.mkdir(parents=True)
    shutil.copy(moving_square_video, raw)
    write_json("workflow.json", dict(marks_m=[0, 2, 4], ignore_top=0.1, stabilize=True,
                                     lens_focal_px=350, max_samples=8))
    calls = []

    def click(image, names, **kwargs):
        calls.append(names[0])
        if names[0].startswith("a point"):
            return dict(zip(names, [(25, 40), (290, 40)]))
        if names[0].startswith("rope"):
            return {n: (25+i*65, 40) for i, n in enumerate(names)}
        return {n: (35+float(n[:-1])*52, 140) for n in names}

    def swim(*args, **kwargs):
        calls.append("swimmer")
        return dict(seed=(8, 94, 92), departure={"push_off_frame": 3})

    monkeypatch.setattr(pointpicker, "label_keypoints", click)
    monkeypatch.setattr(pointpicker, "pick_swim", swim)
    return Path("out/trial"), calls


def test_resume_and_selective_rebuilds(project, monkeypatch):
    out, calls = project
    for name in ("stabilized_background", "detect_candidates", "boxes_from_candidates"):
        raw_fn = getattr(tracking, name)

        def counted(*args, fn=raw_fn, label=name, **kwargs):
            calls.append(label)
            return fn(*args, **kwargs)
        monkeypatch.setattr(tracking, name, counted)

    main(["run", "trial.mp4", "--defer-pose"])
    assert calls.count("stabilized_background") == 1  # same reference at intake and detection
    assert calls.index("swimmer") < calls.index("detect_candidates")
    assert calls.count("swimmer") == 1 and calls.count("rope 1") == 1
    assert not list(out.glob("*.mp4")) and not Path("data/labels").exists()
    summary = read_json(out/"summary.json")
    assert summary["pose_status"] == "deferred" and summary["pose_measurements"] is None
    assert summary["silhouette_baseline"]["speed_units"] == "m/s"
    assert "kick_frequency_hz" not in summary["silhouette_baseline"]
    assert pd.read_csv(out/"kick_phases.csv").empty
    kin = out/"kinematics.csv"
    first_mtime, first_speed = kin.stat().st_mtime_ns, pd.read_csv(kin).speed_m_s.mean()
    before = list(calls)
    main(["run", "trial", "--defer-pose"])
    assert calls == before and kin.stat().st_mtime_ns == first_mtime

    path = Path("data/calibrations/trial.json")
    cal = Calibration.load(path)
    cal.lines[0].knots = [(x, y, w*1.25) for x, y, w in cal.lines[0].knots]
    cal.save(path)
    main(["run", "trial.mp4"])
    assert calls == before and pd.read_csv(kin).speed_m_s.mean() == pytest.approx(1.25*first_speed)

    keys = Path("data/keyframes/trial.json")
    edits = read_json(keys)
    edits["keyframes"].append(dict(frame=20, x=165, y=92))
    write_json(keys, edits)
    main(["run", "trial.mp4"])
    assert calls[len(before):] == ["boxes_from_candidates"]  # no pixels reread for a seed edit
    main(["run", "trial.mp4", "--redo", "detect"])
    assert calls.count("detect_candidates") == 2 and calls.count("stabilized_background") == 1


def landmarks(count=40):
    i = np.arange(count)
    table = pd.DataFrame({"frame": i+1})
    for side, visibility in [("left", 1), ("right", 0)]:
        for joint in ("hip", "ankle"):
            table[f"{side}_{joint}_x"] = (52+6*i-(10 if joint == "ankle" else 0))/320
            table[f"{side}_{joint}_y"] = (92+(10*np.cos(i*2*np.pi/12) if joint=="ankle" else 0))/160
            table[f"{side}_{joint}_visibility"] = visibility
    return table


def test_portable_pose_import_and_push_off_guard(project, monkeypatch):
    out, _ = project
    main(["run", "trial", "--defer-pose"])
    landmarks().to_csv("from-PC.csv", index=False)
    write_json("from-PC.json", dict(video_sha256=fingerprint("data/normalized/trial.mp4"),
               boxes_sha256=fingerprint(out/"boxes.csv"), csv_sha256=fingerprint("from-PC.csv")))
    main(["run", "trial", "--poses", "from-PC.csv", "--push-off-frame", "10", "--guard-seconds", "0.2"])
    phases = pd.read_csv(out/"kick_phases.csv")
    assert not phases.empty and all(phases.start_frame > 16)
    assert "hip_speed_m_s" in pd.read_csv(out/"kinematics.csv")
    summary = read_json(out/"summary.json")
    assert summary["pose_status"] == "measured" and summary["departure"] == {"push_off_frame": 10}
    assert summary["pose_measurements"]["push_off_guard_s"] == 0.2
    # Take the model out of the picture: imported coordinates and the per-clip
    # guard survive on the Mac, without repeating inference or analysis.
    when = (out/"kinematics.csv").stat().st_mtime_ns
    main(["run", "trial", "--defer-pose"])
    assert (out/"kinematics.csv").stat().st_mtime_ns == when
    # A missing/corrupted imported frame cannot silently become a motion event.
    landmarks(39).to_csv("short.csv", index=False)
    with pytest.raises(ValueError, match="one row per frame"):
        main(["run", "trial", "--poses", "short.csv"])
    origin = read_json("from-PC.json")
    origin["video_sha256"] = "different clip"
    write_json("from-PC.json", origin)
    with pytest.raises(SystemExit, match="receipt"):
        main(["run", "trial", "--poses", "from-PC.csv"])


def test_geometry_and_human_inputs_are_protected(project):
    out, _ = project
    main(["run", "trial"])
    path = Path("data/normalized/trial.json")
    new = read_json(path)
    new["ignore_above"] += 5
    write_json(path, new)
    inputs = [Path("data/keyframes/trial.json"), Path("data/calibrations/trial.json")]
    old = [fingerprint(p) for p in inputs]
    with pytest.raises(SystemExit, match="Verify the saved keyframes"):
        main(["run", "trial"])
    assert [fingerprint(p) for p in inputs] == old


def test_unknown_lens_never_publishes_pixel_only_measurements(project):
    out, calls = project
    settings = read_json("workflow.json")
    del settings["lens_focal_px"]
    write_json("workflow.json", settings)
    with pytest.raises(SystemExit, match="Metric depth"):
        main(["run", "trial"])
    assert "swimmer" not in calls and not (out/"summary.json").exists()


def test_missing_surface_only_asks_for_rope(project):
    out, calls = project
    main(["run", "trial"])
    path = Path("data/calibrations/trial.json")
    cal = Calibration.load(path)
    knots = cal.lines[0].sorted_knots()
    cal.surface = []
    cal.save(path)
    calls.clear()
    main(["run", "trial"])
    assert calls == ["rope 1"] and Calibration.load(path).lines[0].sorted_knots() == knots


def test_native_abort_keeps_tracking_and_never_commits_partial_pose(project, monkeypatch):
    out, _ = project
    Path("model.task").write_bytes(b"dummy")

    def abort(video, boxes, model, target, backend):
        Path(target).write_text("partial")
        raise subprocess.CalledProcessError(134, "extract")

    monkeypatch.setattr(workflow, "pose_worker", abort)
    with pytest.raises(SystemExit, match="resume on the PC"):
        main(["run", "trial", "--model", "model.task"])
    assert not (out/"poses.csv").exists() and not (out/"poses.json").exists()
    assert read_json(out/"summary.json")["pose_status"] == "extraction_failed"
    assert "depth_m" in pd.read_csv(out/"kinematics.csv")


def test_pose_cache_distinguishes_backends_and_survives_a_failed_switch(project, monkeypatch):
    out, _ = project
    Path("model.task").write_bytes(b"dummy")
    calls = []

    def infer(video, boxes, model, target, backend):
        calls.append(backend)
        landmarks().to_csv(target, index=False)

    monkeypatch.setattr(workflow, "pose_worker", infer)
    args = ["run", "trial", "--model", "model.task"]
    main(args)
    receipt = out / "poses.json"
    legacy = read_json(receipt)
    del legacy["backend"], legacy["backend_version"]
    write_json(receipt, legacy)
    main(args)
    assert calls == ["mediapipe"]
    main(args + ["--pose-backend", "tracked"])
    settings = read_json("workflow.json")
    settings["pose_backend"] = "tracked"
    write_json("workflow.json", settings)
    main(args)
    assert calls == ["mediapipe", "tracked"]
    assert read_json(receipt)["backend"] == "tracked"

    def fail(video, boxes, model, target, backend):
        Path(target).write_text("incomplete")
        raise subprocess.CalledProcessError(1, "extract")

    monkeypatch.setattr(workflow, "pose_worker", fail)
    saved = [out / name for name in ("poses.csv", "poses.json", "kinematics.csv", "summary.json")]
    before = [fingerprint(p) for p in saved]
    with pytest.raises(SystemExit, match="previous pose"):
        main(args + ["--pose-backend", "mediapipe"])
    assert [fingerprint(p) for p in saved] == before


def test_picker_keeps_seed_independent_of_wall_and_time_jump():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    source = SimpleNamespace(width=200, height=100, get=lambda n: np.zeros((50, 100, 3), np.uint8))
    p = pointpicker._SwimPicker(source, 50., 100, 1, 1., True, True)
    try:
        key = lambda k: p._on_key(SimpleNamespace(key=k))
        assert p.frame == 1
        for k in ("j", ".", "2", "enter", "up", "right", "p"):
            key(k)
        assert p.frame == 12 and p._result() is None
        key("up")
        p._on_click(10, 15)
        key("down")
        assert p._result() == {"seed": (22, 20, 30), "departure": {"push_off_frame": 12}}
    finally:
        plt.close(p.fig)


def test_quality_report_with_real_gaps_is_serializable():
    import json
    boxes = pd.DataFrame(dict(found=[True, False, True, False, True],
                              merged=[False, False, True, False, False], conflict=False))
    report = workflow.tracking_quality(boxes, pd.DataFrame({"filled": [False]*5}))
    assert json.loads(json.dumps(report))["longest_lost_or_merged_frames"] == 3


def test_visuals_run_only_on_request_and_are_reused(project):
    out, _ = project
    main(["run", "trial", "--render", "calibration", "follow"])
    still, movie = out/"calibration.png", out/"follow.mp4"
    assert still.is_file() and movie.stat().st_size > 0 and not (out/"overlay.mp4").exists()
    before = [p.stat().st_mtime_ns for p in (still, movie)]
    main(["run", "trial", "--render", "calibration", "follow"])
    assert [p.stat().st_mtime_ns for p in (still, movie)] == before


def test_close_up_review_uses_the_imported_pose_and_refreshes_after_an_edit(project):
    out, _ = project
    cmd = ["run", "trial", "--render", "pose-follow"]
    with pytest.raises(SystemExit, match="pose-follow needs a completed pose CSV"):
        main(cmd)
    table = landmarks()
    table.to_csv("review.csv", index=False)
    main(cmd + ["--poses", "review.csv"])
    video = out / "pose-follow.mp4"
    stamp, original = video.stat().st_mtime_ns, fingerprint(video)
    assert not (out / "annotated.mp4").exists()
    main(cmd)
    assert video.stat().st_mtime_ns == stamp
    table["left_hip_y"] += .08
    table.to_csv("review.csv", index=False)
    main(cmd + ["--poses", "review.csv"])
    assert fingerprint(video) != original
