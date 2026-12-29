from pathlib import Path

import cv2
import numpy as np
import pytest

from analysis import groundtruth, motion_picker as ui


def test_click_undo_and_zoom_use_full_source_coordinates():
    img = np.zeros((2160, 3840, 3), np.uint8)
    p = ui.Picker(img, ["nose", "left_wrist", "left_hip"], {"nose": (2000, 1000)},
                  "frame 41", (1600, 2880, 720, 1440), True)
    x, y = ui.WIDTH//2, ui.TOP + p.height//2
    assert p.transform(x, y) == (2240, 1080)
    p.zoom(x, y, .6)
    assert p.transform(x, y) == (2240, 1080)
    p.render()
    cached = p.base
    p.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    p.mouse(cv2.EVENT_LBUTTONUP, x, y, 0, None)
    assert p.points["left_wrist"] == (2240, 1080)
    p.render()
    assert p.base is cached
    p.key(ord("u"))
    assert p.points == {"nose": (2000, 1000)} and p.index == 1
    p.key(ord("c"))
    assert not p.points and p.index == 0
    p.key(ord("u"))
    assert p.points["nose"] == (2000, 1000)
    p.key(ord("s"))
    assert p.points["left_wrist"] is None
    p.key(ord("a"))
    assert p.points["left_hip"] is None
    assert p.key(13) == "save"
    assert p.key(27) == "stop"
    p.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
    p.mouse(cv2.EVENT_MOUSEMOVE, x+100, y, 0, None)
    p.mouse(cv2.EVENT_LBUTTONUP, x+100, y, 0, None)
    assert p.points["left_hip"] is None and p.base is None
    p.key(ord("r"))
    assert p.view == p.home


def test_fast_label_edit_first_resume_rewind_and_cancel(tmp_path, moving_square_video, monkeypatch):
    for k in ("namedWindow", "destroyWindow", "waitKey"):
        monkeypatch.setattr(ui.cv2, k, lambda *args: None)
    output = str(tmp_path/"answers.csv")
    initial = {2: {"nose": (10, 10), "left_hip": None, "left_knee": (15, 15)}}
    names = ["nose", "left_hip"]
    frames = []

    def place(p):
        frames.append(p.title.split("Frame ")[1].split()[0])
        if len(frames) == 1:
            p.key(ord("c"))
            p.place((21, 22))
            p.place(None)
            return "save"
        if len(frames) == 2:
            return "back"
        if len(frames) == 3:
            assert p.points["nose"] == pytest.approx((21, 22))
            return "save"
        p.place((99, 10))
        return "stop"

    monkeypatch.setattr(ui.Picker, "run", place)
    args = (str(moving_square_video), output, [1, 2], names, initial, (320, 160))
    assert not ui.label(*args, review_frame=2)
    assert frames == ["2", "1", "2", "1"]
    saved = groundtruth.read_labels(output, 320, 160)
    assert initial[2]["nose"] == (10, 10)
    assert saved[2]["nose"] == pytest.approx((21, 22))
    assert saved[2]["left_knee"] == pytest.approx((15, 15))
    assert 1 not in saved
    before = Path(output).read_bytes()
    assert not ui.label(*args)
    assert frames[-1] == "1" and before == Path(output).read_bytes()


def test_only_first_clip_opens_for_correction(monkeypatch, tmp_path):
    from analysis import label_motion, cli
    from types import SimpleNamespace
    monkeypatch.chdir(tmp_path)
    Path("workflow.json").write_text("{}")
    monkeypatch.setattr(label_motion, "Evaluation", lambda clip, settings: SimpleNamespace(
        video=clip+".mp4", name=clip, out=tmp_path, eligible=[False, True, True],
        size=(30, 10), side="left", source=dict(video=clip, labels="abc")))
    (tmp_path/"motion-foot_index.csv").touch()
    (tmp_path/"motion-foot_index.json").touch()
    monkeypatch.setattr(label_motion, "targets", lambda *args: [2, 3])
    calls = []
    monkeypatch.setattr(ui, "label", lambda *args: calls.append((args[0], args[-1])) or True)
    cli.main(["label-motion", "front", "back", "--fast", "--review-frame", "2"])
    assert calls == [("front.mp4", 2), ("back.mp4", None)]
    with pytest.raises(SystemExit, match="outside"):
        cli.main(["label-motion", "front", "--review-frame", "1"])


def test_picker_skips_answers_between_missing_joints():
    p = ui.Picker(np.zeros((160, 320, 3), np.uint8), ["nose", "wrist", "hip", "knee"],
                  {"nose": (22, 10), "hip": (45, 12)}, "frame")
    assert p.index == 1
    p.place((11, 10))
    assert p.index == 3
    p.place((61, 15))
    assert p.points["hip"] == (45, 12)
