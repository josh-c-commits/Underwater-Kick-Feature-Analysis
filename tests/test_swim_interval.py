"""Human timing annotations on normalized clips, independently of measurement."""

from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.cache import fingerprint, read_json, write_json
from analysis.cli import main
from analysis.swim_interval import IntervalPicker


@pytest.fixture
def picker():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    source = SimpleNamespace(width=160, height=90, get=lambda i: np.full((90, 160, 3), i, np.uint8))
    view = IntervalPicker(source, 60.0, 120, "front", {}, 1.0, 0.15)
    yield view
    plt.close(view.fig)


def keys(view, *names):
    for key in names:
        view.on_key(SimpleNamespace(key=key))


def test_mark_inclusive_frames_and_wall_independently(picker):
    assert picker.frame == 1
    keys(picker, "p", "1", "5", "enter", "s", "enter")
    assert picker.start == 15 and picker._result() is None
    keys(picker, "j", ".", "5", "enter", "up", "right", "e")
    assert picker.frame == 46
    assert picker._result() is None  # closing the window must not commit
    keys(picker, "enter")
    assert picker._result() == dict(start_frame=15, end_frame=46, departure=dict(push_off_frame=1))


def test_scrub_replaces_end_and_rejects_mistimed_selection(picker):
    keys(picker, "e", "up", "s", "enter")
    assert not picker.confirmed
    keys(picker, "p")
    picker._seek(SimpleNamespace(inaxes=picker.timeline, xdata=62.3))
    keys(picker, "e", "enter")
    assert not picker.confirmed
    keys(picker, "u", "end", "e", "a", "enter")
    assert picker._result() == dict(start_frame=61, end_frame=120, departure=dict(already_swimming=True))


def test_cancel_preserves_previous_timing(picker):
    keys(picker, "s", "end", "e", "escape")
    assert picker._result() is None


def test_multiple_clips_save_separately_without_pose_or_calibration(
    tmp_path, monkeypatch, moving_square_video
):
    monkeypatch.chdir(tmp_path)
    normalized = Path("data/normalized")
    normalized.mkdir(parents=True)
    for name in ("front", "back"):
        shutil.copy(moving_square_video, normalized / (name + ".mp4"))
    front = Path("data/events/front.json")
    back = Path("data/events/back.json")
    original = dict(
        video_sha256=fingerprint(normalized / "front.mp4"),
        start_frame=2,
        end_frame=36,
        side="left",
        turns=[dict(frame=23, kind="deep", side="left")],
        departure={"push_off_frame": 3},
        guard_s=0.2,
    )
    write_json(front, original)

    def review(view):
        if view.name == "front":
            assert view.start == 2 and view.end == 36 and view.guard == 0.2
            keys(view, "1", "1", "enter", "s", "end", "e", "enter")
        else:
            assert read_json(front) == dict(original, start_frame=11, end_frame=40)
            assert view.start is None and view.end is None and view.departure is None
            keys(view, "s", "end", "left", "e", "enter")
        return view._result()

    monkeypatch.setattr(IntervalPicker, "run", review)
    main(["mark-swim", "front", "back"])
    assert read_json(back) == dict(
        video_sha256=fingerprint(normalized / "back.mp4"), start_frame=1, end_frame=39, departure=None
    )
    assert not Path("out").exists() and not Path("data/labels").exists()
    assert not Path("data/keyframes").exists()
    write_json(back, dict(read_json(back), video_sha256="different"))
    with pytest.raises(SystemExit, match="another video"):
        main(["mark-swim", "back"])
