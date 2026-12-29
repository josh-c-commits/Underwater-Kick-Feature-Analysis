"""Two-pass landmark extraction on a normalized swim and its saved swimmer track."""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from . import color_trials, frames, reach_filter, stable_crop
from .cache import atomic_target, digest, fingerprint, read_json, write_json
from .landmarks import NUM_LANDMARKS, named_header
from .pose_cache import timestamps
from .pose_extraction import (
    DEFAULT_MIN_PRESENCE, TRACKED_CROP_SCALE, build_row, choose_turn, crop_windows,
    turn_image, unturn_landmarks, unturn_world,
)
from .tracked_pose import TrackedPose


def options():
    """Record preprocessing and runtime alongside the workflow's model and input hashes."""
    try:
        runtime = version("ai-edge-litert")
    except PackageNotFoundError:
        raise SystemExit("Stable pose requires ai-edge-litert. Run uv sync with Python 3.11.") from None
    return dict(pilot_scale=TRACKED_CROP_SCALE, length="kalman", color="mild",
                orientation="auto", presence=DEFAULT_MIN_PRESENCE, world=True,
                litert=runtime, opencv=cv2.__version__)


def infer(data, model, pilot, turn, folder, plans, transforms, *, cached_only=False, redo=False):
    """One decode for all pending settings. Store the complete unfiltered tensors."""
    outputs, pending = {}, {}
    for name, windows in plans.items():
        path = folder / name / "raw.npz"
        meta = path.with_suffix(".json")
        method, params = transforms[name]
        recipe = dict(
            model=fingerprint(model), video=data.source["video"], track=data.source["track"],
            backend="tracked", litert=version("ai-edge-litert"), opencv=cv2.__version__,
            orientation=turn, geometry=digest(windows.tolist()), colour=params,
            times=digest(pilot["time_s"].tolist()), implementation={
                key: fingerprint(Path(__file__).with_name(key+".py"))
                for key in ("tracked_pose", "pose_extraction")
            })
        if not redo and path.is_file() and meta.is_file():
            try:
                record = read_json(meta)
            except ValueError:
                record = {}
            if record.get("sha256") == fingerprint(path) and digest(record.get("recipe")) == digest(recipe):
                with np.load(path, allow_pickle=False) as saved:
                    outputs[name] = dict(saved)
                continue
        if cached_only:
            raise ValueError(f"Missing or stale control at {path}. Replay the color study first.")
        raw = {k: np.full_like(pilot[k], np.nan)
               for k in ("presence", "image_tensor", "world_tensor")}
        raw.update(frame=pilot["frame"], time_s=pilot["time_s"], crop=windows)
        outputs[name] = raw
        pending[name] = (raw, method, path, recipe)
    if not pending:
        return outputs
    print(f"{data.name} inferring {list(pending)}", flush=True)
    network = TrackedPose(str(model), 0, True)
    n = 0
    for n, image in frames.iter_frames(data.video):
        if n > len(data.boxes):
            raise ValueError("Decoded video and track are misaligned.")
        i = n - 1
        for raw, method, _, _ in pending.values():
            x, y, w, h = raw["crop"][i]
            if not w:
                continue
            if min(x, y) < 0 or w != h or x + w > image.shape[1] or y + h > image.shape[0]:
                raise ValueError(f"Invalid bounds on frame {n}")
            source = method(image) if method is not None else image
            rgb = cv2.cvtColor(turn_image(source[y:y+h, x:x+w], turn), cv2.COLOR_BGR2RGB)
            raw["presence"][i], raw["image_tensor"][i], raw["world_tensor"][i] = network.infer_raw(rgb)
    if n != len(data.boxes):
        raise ValueError("Decoded video and track are misaligned.")
    for raw, _, path, recipe in pending.values():
        with atomic_target(path) as tmp:
            np.savez_compressed(tmp, **raw)
        write_json(path.with_suffix(".json"), dict(recipe=recipe, sha256=fingerprint(path)))
    return outputs


def predictions(data, model, folder, *, redo=False, times=None):
    """Plan stabilized windows from one pilot, then rerun on mildly warmed frames."""
    turn = choose_turn(data.boxes)
    if not turn:
        raise ValueError("No clear swim direction. Check the selected track.")
    n = len(data.boxes)
    if not np.array_equal(data.boxes.frame.to_numpy(), np.arange(n) + 1):
        raise ValueError("Expected one ordered track row per source frame.")
    base = crop_windows(data.boxes, data.rate, *data.size, scale=TRACKED_CROP_SCALE, adaptive=True)
    windows = np.array([base.get(i, (0, 0, 0, 0)) for i in range(1, n+1)], dtype=np.int32)
    if times is None:
        times = timestamps(data.video, n)
    if len(times) != n or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected one increasing timestamp per frame.")
    template = dict(frame=np.arange(n)+1, time_s=times, presence=np.empty(n),
                    image_tensor=np.empty((n, 39, 5), np.float32),
                    world_tensor=np.empty((n, 39, 3), np.float32))
    pilot = infer(data, model, template, turn, folder, {"pilot": windows},
                  {"pilot": (None, None)}, redo=redo)["pilot"]
    evidence = stable_crop.evidence(data.boxes, pilot, data.size, turn, data.rate)
    plans, details = next((plan, table) for name, plan, table in
                          reach_filter.variants(evidence, data.size, windows) if name == "kalman")
    with atomic_target(folder / "windows.csv") as tmp:
        details.to_csv(tmp, index=False)
    _, correct, params = next(item for item in color_trials.variants() if item[0] == "mild")
    transform = (correct, dict(params, code=fingerprint(color_trials.__file__)))
    raw = infer(data, model, pilot, turn, folder, {"mild": plans}, {"mild": transform}, redo=redo)["mild"]
    return raw, turn, correct


def write_poses(path, raw, turn, size):
    """Export observed poses only, preserving the single-pass CSV coordinate convention."""
    with atomic_target(path) as tmp, tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(named_header(box=True, world=True))
        for i, number in enumerate(raw["frame"]):
            box, score = raw["crop"][i], raw["presence"][i]
            points = world = None
            if box[2] and np.isfinite(score) and score >= DEFAULT_MIN_PRESENCE:
                points = unturn_landmarks(TrackedPose.landmarks(raw["image_tensor"][i]), turn)
                xyz = raw["world_tensor"][i, :NUM_LANDMARKS]
                world = unturn_world([SimpleNamespace(x=x, y=y, z=z) for x, y, z in xyz], turn)
            writer.writerow(build_row(number, points, world, box, *size, True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("boxes", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    data = SimpleNamespace(
        name=Path(args.video).stem, video=args.video,
        boxes=pd.read_csv(args.boxes, float_precision="round_trip"),
        size=frames.frame_size(args.video), rate=frames.fps(args.video),
        source=dict(video=fingerprint(args.video), track=fingerprint(args.boxes)),
    )
    raw, turn, _ = predictions(data, args.model, args.boxes.parent / "stable", redo=args.redo)
    write_poses(args.target, raw, turn, data.size)


if __name__ == "__main__":
    main()
