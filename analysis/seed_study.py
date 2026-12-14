"""Compare manual tracking with extra pose-verified seeds on the same motion candidates."""

from __future__ import annotations

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from . import frames, pose_extraction, tracking
from .association import keyframes_path, load_keyframes
from .auto_seeds import SeedPolicy, clean, refine
from .cache import Records, atomic_target, fingerprint, read_json, write_json
from .export import export_video
from .landmarks import named_header
from .tracked_pose import TrackedPose


def _timestamps(video):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(video)])
    times = np.array([float(f["best_effort_timestamp_time"]) for f in json.loads(raw)["frames"]])
    return times - times[0]


def _tracked(args, boxes, size, rate, folder, source):
    """Direct tracked control. Cache all unfiltered full-frame landmarks and presence."""
    path = folder / "raw-poses.csv"
    records = Records(folder / "inference.json")
    inputs = [source, cv2.__version__, version("ai-edge-litert"), fingerprint(__file__),
              {name: fingerprint(Path(__file__).with_name(name+".py")) for name in
               ("tracked_pose", "pose_extraction", "export", "tracking", "association", "analysis")}]
    if not records.current("predict", inputs, [path]):
        turn = pose_extraction.choose_turn(boxes)
        if not turn:
            raise ValueError("No clear swim direction for the pose crop.")
        windows = pose_extraction.crop_windows(boxes, rate, *size, scale=1.25, adaptive=True)
        network = TrackedPose(str(args.model), 0., True)
        rows = []
        for n, image in frames.iter_frames(str(args.video)):
            box = windows.get(n, (0, 0, 0, 0))
            x, y, w, h = box
            points, world, score = None, None, np.nan
            if w:
                crop = pose_extraction.turn_image(image[y:y+h, x:x+w], turn)
                poses, worlds = network.detect(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                score = network.interpreter.get_tensor(network.presence_index).item()
                if poses:
                    points = pose_extraction.unturn_landmarks(poses[0], turn)
                    world = pose_extraction.unturn_world(worlds[0], turn) if worlds else None
            rows.append(pose_extraction.build_row(n, points, world, box, *size, True) + [score])
        if len(rows) != len(boxes):
            raise ValueError("Decoded frames and motion candidates are misaligned.")
        table = pd.DataFrame(rows, columns=named_header(world=True, box=True) + ["presence"])
        with atomic_target(path) as tmp:
            table.to_csv(tmp, index=False)
        records.done("predict", inputs, [path])
    poses = pd.read_csv(path)
    scores = poses.pop("presence").to_numpy()
    return poses, scores


def _preview(args, source, size):
    """Import the existing warmed preview only when explicitly requested."""
    try:
        from . import pose_cache, pose_preview
    except ImportError as exc:
        raise ImportError("--preview requires the local pose_preview and pose_cache experiments.") from exc

    folder = args.preview
    path = folder / "mild/raw.npz"
    receipt = read_json(path.with_suffix(".json"))
    recipe = receipt["recipe"]
    meta = read_json(folder / "preview.json")
    if (any(recipe[k] != v for k, v in source.items()) or meta["raw"] != fingerprint(path)
            or meta["source"] != {"video": source["video"], "track": source["track"]}
            or meta["model"] != source["model"] or recipe["backend"] != "tracked"
            or receipt["sha256"] != meta["raw"] or recipe["orientation"] != meta["turn"]
            or meta["side"] != args.side or meta["thresholds"] != [.6, .5]
            or meta["trajectory_rts"]):
        raise ValueError("Need the matching unsmoothed pilot, side, recording, track and model.")
    with np.load(path, allow_pickle=False) as raw:
        pose = pose_cache.project(raw, meta["turn"], size)
        return pose, raw["presence"], raw["time_s"], pose_preview.run


def _pairs(poses, scores, boxes, side):
    valid = clean(boxes) & np.isfinite(scores) & (scores >= .60)
    for part in ("hip", "ankle"):
        name = f"{side}_{part}_"
        valid &= (poses[name+"visibility"].ge(.5) & poses[name+"x"].between(0, 1)
                  & poses[name+"y"].between(0, 1)).to_numpy()
    return int(valid.sum())


def run(args):
    video, path = str(args.video), args.boxes
    marks = args.keyframes or Path(keyframes_path(video))
    candidate_path = Path(tracking.candidates_path(str(path)))
    keys = load_keyframes(str(marks))
    if not keys or all(k.absent for k in keys):
        raise ValueError("Start with a saved manual seed for the selected swimmer.")
    if args.out.resolve() in {path.parent.resolve(), marks.parent.resolve()} or (
            args.preview and args.out.resolve() == args.preview.resolve()):
        raise ValueError("Use a separate study folder to preserve the original run.")
    marker = args.out / "study-inputs.json"
    if args.out.exists() and any(args.out.iterdir()) and not marker.is_file():
        raise ValueError("Choose an empty study folder to avoid overwriting another run.")
    source = dict(video=fingerprint(video), model=fingerprint(args.model), track=fingerprint(path))
    rate, size = frames.fps(video), frames.frame_size(video)
    boxes = pd.read_csv(path, float_precision="round_trip")
    candidates = pd.read_csv(candidate_path, float_precision="round_trip")
    camera = boxes[["cam_dx", "cam_dy"]].to_numpy(float)
    study = dict(source=source, keyframes=fingerprint(marks), candidates=fingerprint(candidate_path),
                 recipe="mild" if args.preview else "tracked", side=args.side)
    if args.preview:
        poses, scores, times, render = _preview(args, source, size)
    write_json(marker, study)
    if not args.preview:
        poses, scores = _tracked(args, boxes, size, rate, args.out / "pilot", source)
        times = _timestamps(video)
    result, report = refine(candidates, camera, rate, size, keys, poses, scores, times,
                            args.side, SeedPolicy(args.presence, args.visibility), baseline=boxes)
    revised = args.out / "boxes.csv"
    with atomic_target(revised) as tmp:
        result.to_csv(tmp, index=False)
    report.update(study, track=fingerprint(revised),
                  implementation=fingerprint(Path(__file__).with_name("auto_seeds.py")))
    if args.preview:
        render(SimpleNamespace(video=args.video, boxes=revised, model=args.model,
                               out=args.out, side=args.side, trajectory_rts=False))
        report["observed_pairs_before"] = read_json(args.preview / "preview.json")["observed_pairs"]
        report["observed_pairs_after"] = read_json(args.out / "preview.json")["observed_pairs"]
        report["pilot"] = fingerprint(args.preview / "mild/raw.npz")
    else:
        report["observed_pairs_before"] = _pairs(poses, scores, boxes, args.side)
        if report["automatic_frames"]:
            poses, scores = _tracked(args, result, size, rate, args.out / "final",
                                     dict(source, track=report["track"]))
        report["observed_pairs_after"] = _pairs(poses, scores, result, args.side)
        display = poses.copy()
        display.iloc[~(scores >= .6), 5:] = np.nan
        with atomic_target(args.out / "preview.mp4") as tmp:
            export_video(video, result, str(tmp), mode="follow", zoom=1.8, poses=display)
    write_json(args.out / "seeds.json", report)
    print(f"Additional seeds {report['automatic_frames']}. "
          f"Clean track {report['clean_before']} -> {report['clean_after']}. "
          f"Observed joint pairs {report['observed_pairs_before']} -> "
          f"{report['observed_pairs_after']} of {len(result)} frames.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Normalized clip")
    parser.add_argument("boxes", type=Path, help="Original track beside its cached candidates CSV")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--keyframes", type=Path, help="Original manual keyframes JSON")
    parser.add_argument("--out", type=Path, required=True, help="Separate experimental folder")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--preview", type=Path, help="Use an existing mild pose_preview as the control")
    parser.add_argument("--presence", type=float, default=SeedPolicy.presence)
    parser.add_argument("--visibility", type=float, default=SeedPolicy.visibility)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
