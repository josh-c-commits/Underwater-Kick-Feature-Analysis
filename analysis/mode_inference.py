"""Replay verified LiteRT crop inputs through independent MediaPipe Tasks graphs."""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from . import color_trials, frames, pose_extraction as pose
from .cache import Records, atomic_target, digest, fingerprint, read_json, write_json
from .landmarks import named_header
from .pose_cache import project, threshold
from .pose_experiment import BASE
from .validation import Evaluation

ARMS = {"image": ("IMAGE", 1), "video": ("VIDEO", 1),
        "image_2": ("IMAGE", 2), "video_2": ("VIDEO", 2)}
OPTIONS = dict(min_pose_detection_confidence=.4, min_pose_presence_confidence=BASE[0],
               min_tracking_confidence=.6, output_segmentation_masks=False)


def inputs(args, name):
    """Use only frozen, mild, forward-length controls. Keep the unlabeled clip pixel-only."""
    if args.preview and name == args.preview.stem:
        folder = args.preview / "auto-seeds"
        meta = read_json(folder / "preview.json")
        video = str(args.preview / (name + ".mp4"))
        track = folder / "boxes.csv"
        boxes = pd.read_csv(track, float_precision="round_trip")
        source = dict(video=fingerprint(video), track=fingerprint(track))
        if (source != meta["source"] or meta["trajectory_rts"] or meta["thresholds"] != list(BASE)
                or meta["clip"] != name):
            raise ValueError("Expected the same unsmoothed preview and track.")
        data = SimpleNamespace(name=name, video=video, boxes=boxes, source=source, cal=None,
                               rate=frames.fps(video), size=frames.frame_size(video), side=meta["side"],
                               eligible=np.ones(len(boxes), bool), labels=None)
        reference, path, expected = None, folder / "mild/raw.npz", meta["raw"]
    else:
        data = Evaluation(name, read_json(args.settings))
        reference = read_json(args.study / "rts-tests" / name / "recipe.json")
        if reference["source"] != data.source or reference["thresholds"]["mild"] != list(BASE):
            raise ValueError("The calibration, labels, tracking, interval or cutoffs changed.")
        info = reference["raw"]["mild"]
        path, expected = Path(info["path"]), info["sha256"]
    receipt = read_json(path.with_suffix(".json"))
    recipe = receipt["recipe"]
    if receipt["sha256"] != expected or fingerprint(path) != expected:
        raise ValueError("Stale LiteRT control")
    with np.load(path, allow_pickle=False) as archive:
        raw = dict(archive)
    _, correct, params = next(x for x in color_trials.variants() if x[0] == "mild")
    turn = pose.choose_turn(data.boxes)
    n = len(data.boxes)
    checks = dict(backend="tracked", model=fingerprint(args.model), video=data.source["video"],
                  track=data.source["track"], orientation=turn, litert=version("ai-edge-litert"),
                  opencv=cv2.__version__, geometry=digest(raw["crop"].tolist()),
                  times=digest(raw["time_s"].tolist()),
                  colour=dict(params, code=fingerprint(color_trials.__file__)),
                  implementation={k: fingerprint(Path(__file__).with_name(k+".py"))
                                  for k in ("tracked_pose", "pose_extraction")})
    if (not turn or any(recipe[k] != v for k, v in checks.items())
            or not np.array_equal(raw["frame"], np.arange(n)+1)
            or not np.array_equal(raw["frame"], data.boxes.frame)
            or len(raw["time_s"]) != n or raw["crop"].shape != (n, 4)):
        raise ValueError("Frozen crop, model, runtime or timestamps changed.")
    data.turn, data.control, data.reference = turn, expected, reference
    return data, raw, correct


def timestamps_ms(times):
    if not np.isfinite(times).all():
        raise ValueError("Invalid presentation timestamps")
    ms = np.rint(np.asarray(times) * 1000).astype(np.int64)
    if np.any(np.diff(ms) <= 0):
        raise ValueError("The Video API needs strictly increasing milliseconds")
    return ms


def _points(person):
    return [[p.x, p.y, p.z, p.visibility, p.presence] for p in person]


def _capture(data, raw, correct, model, pending):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    ms = timestamps_ms(raw["time_s"])
    jobs = {}
    with ExitStack() as stack:
        for arm in pending:
            mode, count = ARMS[arm]
            options = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model),
                                                delegate=python.BaseOptions.Delegate.CPU),
                running_mode=getattr(vision.RunningMode, mode), num_poses=count, **OPTIONS)
            graph = stack.enter_context(vision.PoseLandmarker.create_from_options(options))
            arrays = dict(frame=raw["frame"], time_s=raw["time_s"], crop=raw["crop"],
                          returned=np.zeros(len(ms), np.int32), time_ms=ms)
            for k in ("image", "world"):
                arrays[k] = np.full((len(ms), count, 33, 5), np.nan, np.float32)
            jobs[arm] = (graph, arrays)
        number = 0
        for number, frame in frames.iter_frames(data.video):
            i = number-1
            x, y, w, h = raw["crop"][i]
            if not w:
                continue
            if min(x, y) < 0 or w != h or x+w > frame.shape[1] or y+h > frame.shape[0]:
                raise ValueError(f"Invalid model crop on frame {number}")
            upright = pose.turn_image(correct(frame)[y:y+h, x:x+w], data.turn)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(upright, cv2.COLOR_BGR2RGB))
            for arm, (graph, arrays) in jobs.items():
                if ARMS[arm][0] == "IMAGE":
                    result = graph.detect(image)
                else:
                    result = graph.detect_for_video(image, int(ms[i]))
                arrays["returned"][i] = len(result.pose_landmarks)
                for key, people in (("image", result.pose_landmarks), ("world", result.pose_world_landmarks)):
                    for j, person in enumerate(people):
                        arrays[key][i, j] = _points(person)
            if number % 150 == 0:
                print(data.name, number, {k: int((a["returned"] > 0).sum()) for k, (_, a) in jobs.items()},
                      flush=True)
        if number != len(ms):
            raise ValueError("Video and pilot lengths differ")
    return {k: a for k, (_, a) in jobs.items()}


def project_tasks(arrays, data):
    """Keep every API output in the cache. Choose the person using the existing track rule."""
    boxes = data.boxes.set_index("frame")
    rows, choices = [], []
    for i, frame in enumerate(arrays["frame"]):
        box = tuple(map(int, arrays["crop"][i]))
        people = []
        for points in arrays["image"][i, :arrays["returned"][i]]:
            joints = [SimpleNamespace(x=float(x), y=float(y), z=float(z), visibility=float(v))
                      for x, y, z, v, _ in points]
            people.append(pose.unturn_landmarks(joints, data.turn))
        choice = 0 if people else None
        if len(people) > 1:
            choice = pose.pick_pose(people, pose._target(boxes, frame, box), box[2:])
        choices.append(-1 if choice is None else choice)
        chosen = people[choice] if choice is not None else None
        rows.append(pose.build_row(frame, chosen, None, box, *data.size, False))
    table = pd.DataFrame(rows, columns=named_header(box=True)).replace("", np.nan).astype(float)
    return table, choices


def predictions(args, data, raw, correct, *, cached_only=False):
    folder = args.out / data.name
    records = Records(folder / "inference.json")
    files, recipes, pending = {}, {}, []
    for arm, (mode, count) in ARMS.items():
        files[arm] = folder / arm / "raw.npz"
        recipes[arm] = dict(control=data.control, model=fingerprint(args.model), mode=mode,
                            num_poses=count, options=OPTIONS, delegate="CPU", mediapipe=version("mediapipe"),
                            opencv=cv2.__version__, implementation=fingerprint(__file__))
        if not records.current(arm, recipes[arm], [files[arm]]):
            pending.append(arm)
    if pending:
        if cached_only:
            raise ValueError(f"Missing or stale task outputs: {pending}")
        if sys.platform == "darwin" and version("mediapipe") == "1.0.1":
            raise RuntimeError("MediaPipe 1.0.1 aborted on this Mac. Use the isolated Tasks runtime in the study notes.")
        print(data.name, "inferring", pending, flush=True)
        captures = _capture(data, raw, correct, args.model, pending)
        for arm, arrays in captures.items():
            with atomic_target(files[arm]) as tmp:
                np.savez_compressed(tmp, **arrays)
            records.done(arm, recipes[arm], [files[arm]])
    tables = {"litert": threshold(project(raw, data.turn, data.size), raw["presence"], BASE[0])}
    for arm, path in files.items():
        with np.load(path, allow_pickle=False) as saved:
            arrays = dict(saved)
        if any(not np.array_equal(arrays[key], raw[key]) for key in ("frame", "time_s", "crop")):
            raise ValueError("Mismatched task frames")
        tables[arm], choices = project_tasks(arrays, data)
        recipes[arm].update(sha256=fingerprint(path), chosen=choices)
    for arm, table in tables.items():
        with atomic_target(folder / arm / "poses.csv") as tmp:
            table.to_csv(tmp, index=False)
    write_json(folder / "recipe.json", dict(source=data.source, control=data.control, turn=data.turn,
                                           side=data.side, thresholds=BASE, tasks=recipes))
    return tables


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("clips", nargs="+", help="Calibrated clip names and optionally a preview name")
    p.add_argument("--study", type=Path, required=True, help="Saved forward length and color study")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--preview", type=Path, help="Unlabeled clip folder with auto-seeds/")
    p.add_argument("--out", type=Path, default=Path("out/pose-experiments/mode-tests"))
    p.add_argument("--settings", type=Path, default=Path("workflow.json"))
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    for clip in args.clips:
        data, raw, correct = inputs(args, clip)
        predictions(args, data, raw, correct)
