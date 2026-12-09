"""Covers the crop -> full-frame coordinate handling without running MediaPipe
(which is what build_row exists to make possible)."""

from types import SimpleNamespace

import pytest

from analysis.landmarks import NUM_LANDMARKS, named_header, world_columns
from analysis.pose_extraction import build_row
from analysis.tracking import crop_to_frame_norm

FRAME_W, FRAME_H = 1624, 320


def landmark(x, y, z=0.0, visibility=0.9):
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility)


def full_pose(x=0.5, y=0.5):
    return [landmark(x, y) for _ in range(NUM_LANDMARKS)]


# ---------- coordinate conversion ----------

def test_crop_to_frame_norm_is_identity_for_a_full_frame_box():
    x, y = crop_to_frame_norm(0.25, 0.75, (0, 0, FRAME_W, FRAME_H), FRAME_W, FRAME_H)
    assert x == pytest.approx(0.25)
    assert y == pytest.approx(0.75)


def test_crop_to_frame_norm_maps_crop_centre_to_box_centre():
    box = (800, 100, 200, 160)  # centre pixel (900, 180)
    x, y = crop_to_frame_norm(0.5, 0.5, box, FRAME_W, FRAME_H)
    assert x * FRAME_W == pytest.approx(900)
    assert y * FRAME_H == pytest.approx(180)


def test_crop_to_frame_norm_maps_corners():
    box = (800, 100, 200, 160)
    x0, y0 = crop_to_frame_norm(0.0, 0.0, box, FRAME_W, FRAME_H)
    x1, y1 = crop_to_frame_norm(1.0, 1.0, box, FRAME_W, FRAME_H)
    assert (x0 * FRAME_W, y0 * FRAME_H) == pytest.approx((800, 100))
    assert (x1 * FRAME_W, y1 * FRAME_H) == pytest.approx((1000, 260))


# ---------- row assembly ----------

def test_row_without_a_box_matches_the_plain_header():
    row = build_row(7, full_pose(), None, None, FRAME_W, FRAME_H, include_world=False)
    assert len(row) == len(named_header())
    assert row[0] == 7


def test_row_with_box_and_world_matches_the_extended_header():
    row = build_row(
        7, full_pose(), full_pose(), (10, 20, 30, 40), FRAME_W, FRAME_H, include_world=True
    )
    assert len(row) == len(named_header(world=True, box=True))
    assert row[1:5] == [10, 20, 30, 40], "box origin must be recorded"


def test_landmarks_are_stored_in_full_frame_coordinates_not_crop_coordinates():
    box = (800, 100, 200, 160)
    # a landmark dead centre of the crop is at pixel (900, 180) of the frame
    row = build_row(1, [landmark(0.5, 0.5)], None, box, FRAME_W, FRAME_H, include_world=False)
    x, y = float(row[5]), float(row[6])  # after frame + 4 box columns

    assert x * FRAME_W == pytest.approx(900)
    assert y * FRAME_H == pytest.approx(180)
    assert x != pytest.approx(0.5), "crop-relative coordinates must not leak through"


def test_missing_pose_produces_blanks_but_keeps_the_row_width():
    plain = build_row(3, None, None, None, FRAME_W, FRAME_H, include_world=False)
    assert len(plain) == len(named_header())
    assert plain[1:] == [""] * (NUM_LANDMARKS * 4)

    with_world = build_row(3, None, None, (0, 0, 0, 0), FRAME_W, FRAME_H, include_world=True)
    assert len(with_world) == len(named_header(world=True, box=True))


def test_world_landmarks_are_stored_unconverted():
    # world landmarks are metres from the hip midpoint, not image coordinates,
    # so cropping must not rescale them
    world = [landmark(0.123, -0.456, 0.789) for _ in range(NUM_LANDMARKS)]
    row = build_row(1, full_pose(), world, (800, 100, 200, 160),
                    FRAME_W, FRAME_H, include_world=True)

    offset = 5 + NUM_LANDMARKS * 4
    assert float(row[offset]) == pytest.approx(0.123)
    assert float(row[offset + 1]) == pytest.approx(-0.456)
    assert float(row[offset + 2]) == pytest.approx(0.789)


def test_world_columns_line_up_with_the_header():
    header = named_header(world=True)
    for i in range(NUM_LANDMARKS):
        for col in world_columns(i):
            assert col in header


def test_pose_landmark_columns_are_unchanged_by_the_world_addition():
    # existing consumers (annotate, ranking) index by name and must not shift
    plain = named_header()
    extended = named_header(world=True)
    assert extended[: len(plain)] == plain


# ---------- crops, turning and choosing the person ----------

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.pose_extraction import (  # noqa: E402
    choose_turn,
    crop_windows,
    pick_pose,
    turn_image,
    unturn_landmarks,
    unturn_world,
)


def moving_boxes(frames=200, lost=(), speed=-4.0, width=100.0):
    rows = []
    for f in range(1, frames + 1):
        found = f not in lost
        x = 1500.0 + speed * (f - 1)
        rows.append({"frame": f, "found": found, "centroid_x": x if found else np.nan,
                     "centroid_y": 300.0 if found else np.nan,
                     "box_x": x - width / 2 if found else np.nan, "box_y": 280.0 if found else np.nan,
                     "box_w": width if found else np.nan, "box_h": 40.0 if found else np.nan,
                     "source": "detected" if found else "lost", "merged": False})
    return pd.DataFrame(rows)


def test_crops_are_square_two_body_lengths_and_follow_a_smooth_path():
    boxes = moving_boxes(lost=list(range(50, 60)) + list(range(120, 200)))
    windows = crop_windows(boxes, 60.0, 1920, 1080)
    assert windows[10][2:] == (200, 200), "square, 2 x the box width"
    assert 55 in windows, "a short gap is bridged by the gap filling"
    assert 150 not in windows, "a long loss is skipped"
    centres = np.array([windows[f][0] + 100 for f in range(2, 48)], float)
    assert np.abs(np.diff(centres, 2)).max() <= 2, "no jumps: the centre moves smoothly"
    assert all(0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080
               for x, y, w, h in windows.values())


def test_an_explicit_crop_size_wins():
    windows = crop_windows(moving_boxes(), 60.0, 1920, 1080, crop_size=(300, 120))
    assert windows[1][2:] == (300, 120)


def test_turning_back_undoes_the_turn_exactly():
    """A marked pixel, turned by OpenCV and found again, maps back to where it was."""
    w, h, x, y = 60, 40, 45, 10
    crop = np.zeros((h, w, 3), np.uint8)
    crop[y, x] = 255
    for turn in ("cw", "ccw"):
        turned = turn_image(crop, turn)
        ty, tx = np.argwhere(turned[:, :, 0] == 255)[0]
        found = SimpleNamespace(x=(tx + 0.5) / turned.shape[1], y=(ty + 0.5) / turned.shape[0],
                                z=0.0, visibility=1.0)
        back = unturn_landmarks([found], turn)[0]
        assert (back.x, back.y) == pytest.approx(((x + 0.5) / w, (y + 0.5) / h)), turn


def test_world_landmarks_turn_back_the_same_way():
    """A limb pointing right in the crop points down once turned clockwise; MediaPipe
    reports it in the turned image's axes, and turning back points it right again."""
    down = SimpleNamespace(x=0.0, y=0.4, z=0.1)
    assert (lambda p: (p.x, p.y, p.z))(unturn_world([down], "cw")[0]) == pytest.approx((0.4, 0.0, 0.1))
    up = SimpleNamespace(x=0.0, y=-0.4, z=0.0)
    assert (lambda p: (p.x, p.y))(unturn_world([up], "ccw")[0]) == pytest.approx((0.4, 0.0))


def test_head_up_turn_follows_the_swimming_direction():
    assert choose_turn(moving_boxes(speed=-4.0)) == "cw"    # heading left: head on the left
    assert choose_turn(moving_boxes(speed=4.0)) == "ccw"


def test_the_pose_nearest_the_tracked_swimmer_is_kept():
    someone_else = [landmark(0.1, 0.1) for _ in range(NUM_LANDMARKS)]
    swimmer = [landmark(0.52, 0.48) for _ in range(NUM_LANDMARKS)]
    assert pick_pose([someone_else, swimmer], (0.5, 0.5), (200, 200)) == 1
    faint = [landmark(0.5, 0.5, visibility=0.1)] * 30 + [landmark(0.1, 0.1)] * 3
    assert pick_pose([faint, swimmer], (0.5, 0.5), (200, 200)) == 1, \
        "judged by its visible landmarks"


def test_extract_crops_turns_and_keeps_the_right_person(tmp_path, moving_square_video, monkeypatch):
    """End to end with MediaPipe replaced: every frame 'detects' the swimmer (all
    landmarks slightly above the turned crop's centre, i.e. toward the head) and a
    second person in the corner. The saved rows must hold the swimmer, turned back
    and placed in full-frame coordinates."""
    from analysis import pose_extraction
    from analysis.association import Keyframe
    from analysis.tracking import detect_boxes
    from mediapipe.tasks.python import vision

    boxes_csv = str(tmp_path / "boxes.csv")
    detect_boxes(moving_square_video, keyframes=[Keyframe(1, 52, 92)],
                 progress=False).to_csv(boxes_csv, index=False)
    seen = {}

    class FakeLandmarker:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def detect_for_video(self, image, timestamp_ms):
            seen.setdefault("shapes", set()).add(image.numpy_view().shape[:2])
            swimmer = [landmark(0.5, 0.25) for _ in range(NUM_LANDMARKS)]
            other = [landmark(0.95, 0.95) for _ in range(NUM_LANDMARKS)]
            world = [SimpleNamespace(x=0.0, y=0.3, z=0.0) for _ in range(NUM_LANDMARKS)]
            return SimpleNamespace(pose_landmarks=[other, swimmer], pose_world_landmarks=[world, world])

    def create(options):
        seen["num_poses"] = options.num_poses
        return FakeLandmarker()

    monkeypatch.setattr(vision.PoseLandmarker, "create_from_options", create)
    out = str(tmp_path / "poses.csv")
    pose_extraction.extract(moving_square_video, out, "fake.task", normalize=False,
                            boxes_csv=boxes_csv, turn="auto")
    assert seen["num_poses"] == 2
    assert len(seen["shapes"]) == 1, "one crop size for the whole clip"
    table = pd.read_csv(out).set_index("frame")
    row = table.loc[20]
    side = int(row["box_w"])
    # heading right: turned anticlockwise, so 'above centre' turns back to 'right of centre'
    assert row["nose_x"] * 320 == pytest.approx(row["box_x"] + 0.75 * side, abs=1.0)
    assert row["nose_y"] * 160 == pytest.approx(row["box_y"] + 0.5 * side, abs=1.0)
    assert row["nose_wx"] == pytest.approx(-0.3) and row["nose_wy"] == pytest.approx(0.0)


def test_adaptive_windows_ignore_long_gaps_and_recover_a_fragment():
    boxes = moving_boxes(lost=range(120, 200))
    boxes.loc[boxes.frame.between(48, 85), ["box_w", "box_h"]] = [15, 12]
    windows = crop_windows(boxes, 30, 1920, 1080, scale=1.25, adaptive=True)
    assert windows[20][2:] == windows[65][2:] == (125, 125)
    assert 150 not in windows


def test_tracked_crop_stays_square_even_if_larger_than_the_frame():
    boxes = moving_boxes()
    windows = crop_windows(boxes, 30, 1920, 1080, crop_size=(1200, 1200), adaptive=True)
    assert windows[1][2:] == (1080, 1080)
    with pytest.raises(ValueError, match="square"):
        crop_windows(boxes, 30, 1920, 1080, crop_size=(600, 400), adaptive=True)


def test_tracked_extract_decodes_the_landmark_model(tmp_path, moving_square_video, monkeypatch):
    import sys
    from zipfile import ZipFile

    from analysis.association import Keyframe
    from analysis.cache import read_json
    from analysis.cli import main
    from analysis.tracking import detect_boxes

    class Interpreter:
        def __init__(self, model_content, num_threads):
            assert model_content == b"landmark network"
            self.frame = 0

        def allocate_tensors(self):
            pass

        def get_input_details(self):
            return [dict(index=0, shape=(1, 256, 256, 3), dtype=np.float32)]

        def get_output_details(self):
            return [dict(index=i, shape=(1, n), dtype=np.float32)
                    for i, n in [(7, 117), (3, 1), (12, 195)]]

        def set_tensor(self, index, image):
            assert index == 0 and image.shape == (1, 256, 256, 3)
            assert image.dtype == np.float32 and 0 <= image.min() <= image.max() <= 1

        def invoke(self):
            self.frame += 1

        def get_tensor(self, index):
            if index == 3:
                return np.array([[0.1 if self.frame == 19 else 0.9]])
            if index == 7:
                return np.tile([0.2, 0.3, 0.4], (1, 39))
            assert index == 12
            return np.tile([128, 64, 32, np.log(3), 0], (1, 39))

    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", SimpleNamespace(Interpreter=Interpreter))
    model = tmp_path / "full.task"
    with ZipFile(model, "w") as bundle:
        bundle.writestr("pose_landmarks_detector.tflite", b"landmark network")
    boxes_csv = tmp_path / "boxes.csv"
    boxes = detect_boxes(moving_square_video, keyframes=[Keyframe(1, 52, 92)], progress=False)
    boxes.to_csv(boxes_csv, index=False)
    out = tmp_path / "poses.csv"
    args = ["extract", moving_square_video, str(out), "--no-normalize", "--model", str(model),
            "--pose-backend", "tracked", "--boxes", str(boxes_csv)]
    main(args)
    table = pd.read_csv(out).set_index("frame")
    assert list(table.index) == list(range(1, 41))
    assert pd.isna(table.at[19, "left_hip_x"]) and pd.isna(table.at[19, "nose_wx"])
    row = table.loc[20]
    assert row.box_w == row.box_h == round(1.25 * boxes.box_w.median())
    assert row.nose_x * 320 == pytest.approx(row.box_x + row.box_w * .75)
    assert row.nose_y * 160 == pytest.approx(row.box_y + row.box_h * .5)
    assert row.nose_z == pytest.approx(.125)
    assert row.nose_visibility == pytest.approx(.75)
    assert (row.nose_wx, row.nose_wy, row.nose_wz) == pytest.approx((-.3, .2, .4))
    assert read_json(out.with_suffix(".json"))["backend"] == "tracked"

    main(args + ["--no-world", "--rotate-crop", "cw"])
    row = pd.read_csv(out).iloc[19]
    assert "nose_wx" not in row and row.nose_x * 320 == pytest.approx(row.box_x + row.box_w * .25)
    saved = out.read_bytes()
    boxes.iloc[:-1].to_csv(boxes_csv, index=False)
    with pytest.raises(ValueError, match="Decoded 40 frames"):
        main(args)
    assert out.read_bytes() == saved
