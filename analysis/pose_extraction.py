"""video -> csv: run MediaPipe Pose Landmarker over a video and write
one row per frame to a CSV, using named columns (e.g. left_shoulder_x).

Every video frame gets a row -- even if no pose was detected in it,
in which case the x/y/z/visibility fields are left blank. This keeps
CSV row N aligned with video frame N, which annotate.py depends on.
"""

from __future__ import annotations

import csv
import os
import shutil
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from .landmarks import named_header, NUM_LANDMARKS, POSE_BACKENDS
from .normalize import normalize_video, read_clip_info
from .tracking import crop_to_frame_norm, fixed_box

TRACKED_CROP_SCALE = 1.25
DEFAULT_MIN_PRESENCE = 0.6


def build_row(
    frame_number: int,
    pose_landmarks,
    world_landmarks,
    box: Optional[Tuple[int, int, int, int]],
    frame_width: int,
    frame_height: int,
    include_world: bool,
) -> list:
    """
    Assemble one CSV row, converting crop-relative landmark coordinates
    back to full-frame normalized coordinates.

    Split out from the extraction loop purely so the coordinate handling is
    testable without running MediaPipe -- getting the resituation wrong would
    silently place every landmark in the wrong part of the frame, which is
    exactly the kind of bug that doesn't announce itself.
    """
    row: list = [frame_number]
    if box is not None:
        row += [box[0], box[1], box[2], box[3]]

    if not pose_landmarks:
        row += [""] * (NUM_LANDMARKS * 4)
        if include_world:
            row += [""] * (NUM_LANDMARKS * 3)
        return row

    for landmark in pose_landmarks:
        if box is None:
            x, y = landmark.x, landmark.y
        else:
            x, y = crop_to_frame_norm(landmark.x, landmark.y, box, frame_width, frame_height)
        row += [
            f"{x:.8f}",
            f"{y:.8f}",
            f"{landmark.z:.8f}",
            f"{landmark.visibility:.8f}",
        ]

    if include_world:
        if world_landmarks:
            for landmark in world_landmarks:
                row += [f"{landmark.x:.8f}", f"{landmark.y:.8f}", f"{landmark.z:.8f}"]
        else:
            row += [""] * (NUM_LANDMARKS * 3)
    return row


# ---------- where to crop, which way up, and which person ----------

def crop_windows(
    boxes: pd.DataFrame,
    fps: float,
    frame_width: int,
    frame_height: int,
    crop_size: Optional[Tuple[int, int]] = None,
    scale: float = 2.0,
    adaptive: bool = False,
    shift: float = 0.0,
    vertical_shift: float = 0.0,
) -> Dict[int, Tuple[int, int, int, int]]:
    """
    The crop (x, y, w, h) to run pose detection on, for every frame that has
    a position: tracked, or bridged by gap filling.

    Square and `scale` body lengths across by default (the upper quartile of
    the clean box widths, since a split body measures short): MediaPipe's
    person detector shrinks its whole input to 224 px, and a square crop
    spends those pixels on the swimmer rather than on a wide strip of pool.
    Centred on the smoothed path the follow camera uses, not each frame's raw
    centroid: in video mode MediaPipe looks for the person where they were in
    the previous frame, which a crop jumping with centroid jitter defeats.

    Direct landmark inference uses an adaptive square around the smoothed
    body dimensions. An explicit crop size overrides either sizing method.
    Shift is a fraction of crop width, positive in the direction of travel.
    Vertical shift is a fraction of height, positive down before rotation.
    """
    from .export import camera_track, swimmer_path, typical_width

    path = swimmer_path(boxes, fps)
    if not np.isfinite(shift) or abs(shift) >= 0.5:
        raise ValueError("Crop shift must be between -0.5 and 0.5, exclusive.")
    if not np.isfinite(vertical_shift) or abs(vertical_shift) >= 0.5:
        raise ValueError("Vertical crop shift must be between -0.5 and 0.5, exclusive.")
    direction = 0
    if shift:
        from .analysis import direction_of_travel
        direction = direction_of_travel(boxes["centroid_x"].to_numpy(float))
        if not direction:
            raise ValueError("Cannot shift a crop without a direction of travel.")
    if not np.isfinite(scale) or scale <= 0 or (crop_size and min(crop_size) <= 0):
        raise ValueError("Crop dimensions and scale must be positive.")
    if adaptive and crop_size is not None:
        if crop_size[0] != crop_size[1]:
            raise ValueError("Tracked pose requires a square --crop-size.")
        # Clipping each axis independently would stretch the swimmer on resize.
        side = min(crop_size[0], frame_width, frame_height)
        crop_size = (side, side)
    elif adaptive:
        body_width = typical_width(path)
    elif crop_size is None:
        clean = path["status"].isin(["detected", "keyframe"]).to_numpy()
        widths = boxes.loc[clean, "box_w"].dropna() if "box_w" in boxes else pd.Series(dtype=float)
        if widths.empty:
            raise RuntimeError("No tracked boxes to size the crop from; pass crop_size.")
        side = max(1, round(min(scale * float(widths.quantile(0.75)), frame_width, frame_height)))
        crop_size = (side, side)
    centre_x, centre_y = camera_track(path, fps)
    windows = {}
    for row, cx, cy in zip(path.itertuples(), centre_x, centre_y):
        if row.status == "lost":
            continue
        if crop_size is None:
            extent = max(row.w, row.h)
            # Near the surface motion may only outline a foot or hip. Reacquire
            # at body scale instead of passing a single limb to the network.
            if extent < body_width / 2:
                extent = body_width
            if not np.isfinite(extent) or extent <= 0:
                continue
            side = max(1, round(min(scale * extent, frame_width, frame_height)))
            size = (side, side)
        else:
            size = crop_size
        cx += direction * shift * size[0]
        cy += vertical_shift * size[1]
        windows[int(row.frame)] = fixed_box(float(cx), float(cy), *size, frame_width, frame_height)
    return windows


def choose_turn(boxes: pd.DataFrame) -> Optional[str]:
    """Which way to turn crops so the swimmer's head points up: a swimmer
    heading left has their head on the left, which a clockwise turn puts on top."""
    from .analysis import direction_of_travel

    direction = direction_of_travel(boxes["centroid_x"].to_numpy(dtype=float))
    return {-1: "cw", 1: "ccw"}.get(direction)


def turn_image(image: np.ndarray, turn: Optional[str]) -> np.ndarray:
    if turn == "cw":
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if turn == "ccw":
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def unturn_landmarks(landmarks, turn: Optional[str]):
    """Landmarks found on a turned crop, back in the unturned crop's normalized
    coordinates (z and visibility unchanged)."""
    if not turn or not landmarks:
        return landmarks
    back = []
    for lm in landmarks:
        if turn == "cw":       # turned (x', y') came from (y', 1 - x')
            x, y = lm.y, 1.0 - lm.x
        else:                  # ccw: turned (x', y') came from (1 - y', x')
            x, y = 1.0 - lm.y, lm.x
        back.append(SimpleNamespace(x=x, y=y, z=lm.z, visibility=getattr(lm, "visibility", 0.0)))
    return back


def unturn_world(landmarks, turn: Optional[str]):
    """World landmarks (metres, hip-centred, axes along the input image's) back
    in the unturned crop's axes: the same quarter turn, without the offset."""
    if not turn or not landmarks:
        return landmarks
    back = []
    for lm in landmarks:
        x, y = (lm.y, -lm.x) if turn == "cw" else (-lm.y, lm.x)
        back.append(SimpleNamespace(x=x, y=y, z=lm.z))
    return back


def pick_pose(poses: Sequence, target: Tuple[float, float], crop_size: Tuple[int, int],
              min_visibility: float = 0.5) -> Optional[int]:
    """
    Index of the pose nearest `target` (normalized crop coordinates of the
    tracked swimmer), by the centre of its visible landmarks. MediaPipe is asked
    for two people, so a second swimmer in the crop can't take the swimmer's
    place.
    """
    best, best_distance = None, np.inf
    width, height = crop_size
    for index, pose in enumerate(poses or []):
        points = [(lm.x, lm.y) for lm in pose if getattr(lm, "visibility", 1.0) >= min_visibility]
        if not points:
            points = [(lm.x, lm.y) for lm in pose]
        if not points:
            continue
        cx, cy = np.mean(points, axis=0)
        distance = np.hypot((cx - target[0]) * width, (cy - target[1]) * height)
        if distance < best_distance:
            best, best_distance = index, distance
    return best


def _target(boxes: pd.DataFrame, frame: int, box: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """The tracked swimmer's position on this frame in normalized crop
    coordinates; the crop's centre (the smoothed track) when the tracker
    didn't see them."""
    if frame in boxes.index and bool(boxes.loc[frame, "found"]):
        x, y = float(boxes.loc[frame, "centroid_x"]), float(boxes.loc[frame, "centroid_y"])
        if np.isfinite(x) and np.isfinite(y):
            return ((x - box[0]) / box[2], (y - box[1]) / box[3])
    return (0.5, 0.5)


@contextmanager
def _detector(backend, model_path, num_poses, min_detection, min_presence, min_tracking, use_cpu,
              include_world):
    if backend == "tracked":
        from .tracked_pose import TrackedPose

        network = TrackedPose(model_path, min_presence, include_world)
        yield lambda rgb, timestamp_ms: network.detect(rgb)
        return

    # Keep the native MediaPipe graph (including Metal initialization) out of
    # the tracked path. Some macOS builds abort even with the CPU delegate.
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    delegate = python.BaseOptions.Delegate.CPU if use_cpu else python.BaseOptions.Delegate.GPU
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path, delegate=delegate),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=min_detection,
        min_pose_presence_confidence=min_presence,
        min_tracking_confidence=min_tracking,
        output_segmentation_masks=False,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        def detect(rgb, timestamp_ms):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, timestamp_ms)
            return result.pose_landmarks or [], result.pose_world_landmarks or []

        yield detect


def extract(
    input_video: str,
    csv_path: str,
    model_path: str,
    num_poses: int = 1,
    min_pose_detection_confidence: float = 0.4,
    min_pose_presence_confidence: float = DEFAULT_MIN_PRESENCE,
    min_tracking_confidence: float = 0.6,
    normalize: bool = True,
    use_cpu: bool = True,
    boxes_csv: Optional[str] = None,
    crop_size: Optional[Tuple[int, int]] = None,
    include_world: bool = True,
    crop_scale: Optional[float] = None,
    turn: Optional[str] = None,
    backend: str = "mediapipe",
    crop_shift: float = 0.0,
) -> None:
    """
    Run pose detection on input_video and write results to csv_path.

    boxes_csv: output of `track`. When given, each frame is cropped to a
    window around the tracked centroid before detection, and the
    resulting landmarks are converted back to full-frame coordinates. This is
    what makes MediaPipe viable here at all: the swimmer is ~0.3% of the frame,
    and MediaPipe's person detector sees the whole frame downscaled to a few
    hundred pixels, so uncropped the subject is only a handful of pixels wide
    and detection never fires.

    crop_size: optional (width, height) to use for the whole clip. Otherwise
    use a square `crop_scale` body lengths across (see crop_windows).

    turn: "cw" or "ccw" turns each crop a quarter turn before detection, and
    "auto" picks the way that puts the swimmer's head up. MediaPipe's detector
    is trained mostly on upright people; whether turning helps a horizontal
    swimmer is worth testing both ways. Landmarks are turned back before saving.

    The default MediaPipe graph looks for up to two people with boxes_csv.
    The tracked backend runs the landmark network directly on a head-up crop
    sized to 1.25 times the swimmer's smoothed extent in each frame.
    """
    if backend not in POSE_BACKENDS:
        raise ValueError(f"Unknown pose backend: {backend}")
    tracked = backend == "tracked"
    if crop_shift and not tracked:
        raise ValueError("--crop-shift requires --pose-backend tracked.")
    if tracked and boxes_csv is None:
        raise ValueError("--pose-backend tracked requires --boxes from the matching video.")
    if crop_scale is None:
        crop_scale = TRACKED_CROP_SCALE if tracked else 2.0
    if turn is None and tracked:
        turn = "auto"
    if turn == "none":
        turn = None
    if turn == "auto" and boxes_csv is None:
        raise ValueError("--rotate-crop auto needs --boxes to determine swim direction.")
    tmp_dir = None
    vid_capture = None
    try:
        # A clip with a sidecar has already been through normalize-video.
        if normalize and read_clip_info(input_video) is None:
            tmp_dir = tempfile.mkdtemp(prefix="analysis_")
            video_path = os.path.join(tmp_dir, "normalized_input.mp4")
            normalize_video(input_video, video_path)
        else:
            video_path = input_video

        vid_capture = cv2.VideoCapture(video_path)
        if not vid_capture.isOpened():
            raise RuntimeError(f"Could not open {video_path} with OpenCV.")

        fps = vid_capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps <= 0:  # covers 0 and NaN
            print("Warning: FPS read as invalid, defaulting to 30.")
            fps = 30.0

        frame_width = int(vid_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(vid_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        boxes = None
        windows: Dict[int, Tuple[int, int, int, int]] = {}
        if boxes_csv is not None:
            table = pd.read_csv(boxes_csv)
            if tracked and not np.array_equal(table["frame"], np.arange(1, len(table) + 1)):
                raise ValueError("Tracking must contain one row per frame, in order starting at 1.")
            if not table["found"].any():
                raise RuntimeError(f"{boxes_csv} has no tracked frames to crop around.")
            windows = crop_windows(table, fps, frame_width, frame_height, crop_size, crop_scale,
                                   adaptive=tracked, shift=crop_shift)
            if not windows:
                raise ValueError("No usable tracked crop. Check the track or supply --crop-size.")
            boxes = table.set_index("frame")
            if turn == "auto":
                turn = choose_turn(table)
            width, height = next(iter(windows.values()))[2:]
            size = "adaptive squares" if tracked and crop_size is None else f"{width}x{height}"
            print(f"Cropping to {size} around the smoothed track"
                  + (f", turned {'clockwise' if turn == 'cw' else 'anticlockwise'}" if turn else "")
                  + f"; {len(windows)} of {len(table)} frames have a position to crop around.")

        with open(csv_path, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(named_header(world=include_world, box=boxes is not None))

            with _detector(backend, model_path, max(num_poses, 2) if boxes is not None else num_poses,
                           min_pose_detection_confidence, min_pose_presence_confidence,
                           min_tracking_confidence, use_cpu, include_world) as detect:
                frame_count = 0
                while True:
                    success, frame = vid_capture.read()
                    if not success:
                        break
                    frame_count += 1

                    box = None
                    if boxes is not None:
                        box = windows.get(frame_count)
                        if box is None:
                            writer.writerow(
                                build_row(frame_count, None, None, (0, 0, 0, 0),
                                          frame_width, frame_height, include_world)
                            )
                            continue
                        region = frame[box[1]:box[1] + box[3], box[0]:box[0] + box[2]]
                    else:
                        region = frame

                    rgb_frame = cv2.cvtColor(turn_image(region, turn), cv2.COLOR_BGR2RGB)
                    timestamp_ms = int((frame_count / fps) * 1000)
                    raw_poses, raw_worlds = detect(rgb_frame, timestamp_ms)
                    poses = [unturn_landmarks(pose, turn) for pose in raw_poses]
                    worlds = [unturn_world(pose, turn) for pose in raw_worlds]
                    chosen = 0 if poses else None
                    if box is not None and len(poses) > 1:
                        chosen = pick_pose(poses, _target(boxes, frame_count, box), box[2:])
                    landmarks = poses[chosen] if chosen is not None else None
                    world = (worlds[chosen] if include_world and chosen is not None
                             and chosen < len(worlds) else None)
                    writer.writerow(
                        build_row(frame_count, landmarks, world, box,
                                  frame_width, frame_height, include_world)
                    )

        if tracked and frame_count != len(boxes):
            raise ValueError(f"Decoded {frame_count} frames but tracking has {len(boxes)} rows.")
    finally:
        if vid_capture is not None:
            vid_capture.release()
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
