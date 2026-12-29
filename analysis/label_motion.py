"""Prepare review frames from a frozen pose pass. Only human clicks enter the label CSV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import groundtruth
from .analysis import camera_path
from .cache import atomic_target, fingerprint, read_json, write_json
from .kicks import auto_turns
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD
from .observations import filtered, joint, observations
from .pose_cache import project, threshold
from .pose_extraction import DEFAULT_MIN_PRESENCE, choose_turn
from .validation import Evaluation


def landmarks(side, foot):
    return ["nose", *[side + "_" + part for part in ("wrist", "shoulder", "hip", "knee", foot)]]


def review_frames(samples, rate, prominence, foot_relative=None):
    """Keep every eligible frame selectable, including losses and rejected poses."""
    eligible = samples.eligible.to_numpy(bool)
    ids = np.flatnonzero(eligible)
    if not len(ids):
        raise ValueError("Empty swim interval.")
    frame = samples.frame.to_numpy()
    table = pd.DataFrame({"frame": frame})
    table["ankle_relative"] = samples.automatic_turn.fillna("").to_numpy()
    signals = {"hip": samples.hip_depth_m.to_numpy(float)}
    if foot_relative is not None:
        signals["foot_relative"] = foot_relative
    for key, signal in signals.items():
        values = np.where(eligible, signal, np.nan)
        turns = auto_turns(filtered(values, rate), prominence)
        table[key] = [turns.get(i, "") for i in range(len(frame))]
    center = table.drop(columns="frame").ne("").any(axis=1).to_numpy() & eligible
    near = np.zeros(len(frame), bool)
    for i in np.flatnonzero(center):
        near[max(0, i-3):i+4] = True
    table["centers"] = center
    table["turns"] = near
    # Independent controls include gaps, glides and sweep midpoints the model missed.
    table["regular"] = (frame - frame[ids[0]]) % max(1, round(rate / 10)) == 0
    block = min(len(ids), max(1, round(rate)))
    start = (len(ids) - block) // 2
    table["dense"] = np.isin(frame, frame[ids[start:start+block]])
    table["all"] = table.turns | table.regular | table.dense
    table["full"] = eligible
    return table.loc[eligible].reset_index(drop=True)


def saved_poses(data, windows_root):
    if not windows_root:
        poses, receipt = data.read_poses()
        return poses, receipt["csv_sha256"]
    path = Path(windows_root) / data.name / "mild" / "raw.npz"
    meta = read_json(path.with_suffix(".json"))
    recipe = meta["recipe"]
    turn = choose_turn(data.boxes)
    if (meta["sha256"] != fingerprint(path) or not turn or recipe["orientation"] != turn
            or any(recipe[k] != data.source[k] for k in ("video", "track"))):
        raise ValueError("Saved windows do not match this video and track.")
    with np.load(path, allow_pickle=False) as raw:
        if not np.array_equal(raw["frame"], data.boxes.frame.to_numpy()):
            raise ValueError("Misaligned pose frames.")
        table = project(raw, turn, data.size)
        return threshold(table, raw["presence"], DEFAULT_MIN_PRESENCE), meta["sha256"]


def prepare(data, path, foot, windows_root):
    poses, pose_hash = saved_poses(data, windows_root)
    samples = data.measure(poses, data.boxes)[0]
    foot_relative = None
    if foot == "foot_index":
        name = data.side + "_foot_index"
        _, _, visible, clean = observations(poses, data.boxes, data.eligible,
                                             DEFAULT_VISIBILITY_THRESHOLD, data.side)
        x, y, _ = joint(poses, name)
        dx, dy = camera_path(data.boxes)
        depth = data.cal.depth(x * data.size[0] - dx, y * data.size[1] - dy)
        foot_relative = np.where(clean & visible[name], depth - samples.hip_depth_m, np.nan)
    queue = review_frames(samples, data.rate, data.options["prominence_m"], foot_relative)
    with atomic_target(path) as tmp:
        queue.to_csv(tmp, index=False)
    write_json(path.with_suffix(".json"), dict(source=data.source, poses=pose_hash, foot=foot,
                                               queue=fingerprint(path)))
    print(f"{path} • {queue.centers.sum()} candidate frames, {queue.turns.sum()} near turns, "
          f"{queue['all'].sum()} combined, {len(queue)} eligible")


def targets(data, path, foot, subset):
    record = read_json(path.with_suffix(".json"))
    if (record["source"] != data.source or record["foot"] != foot
            or record["queue"] != fingerprint(path)):
        raise ValueError("Motion queue or its inputs changed. Check the inputs and prepare again.")
    queue = pd.read_csv(path)
    if not np.array_equal(queue.frame, data.boxes.frame[data.eligible]):
        raise ValueError("Motion queue does not match the eligible frames.")
    return queue.loc[queue[subset], "frame"].tolist()


def run(args):
    from .cli import _label_frames

    if args.windows_root and not args.prepare:
        raise SystemExit("--windows-root is only used with --prepare.")
    if args.prepare and args.review_frame is not None:
        raise SystemExit("Use --review-frame after preparing the queue.")
    for index, clip in enumerate(args.clips):
        data = Evaluation(clip, read_json(args.settings))
        path = data.out / f"motion-{args.foot}.csv"
        if args.prepare:
            prepare(data, path, args.foot, args.windows_root)
            continue
        if not path.exists() or not path.with_suffix(".json").exists():
            raise SystemExit(f"Prepare a motion queue for {data.name} with --prepare first.")
        frames = targets(data, path, args.foot, args.subset)
        review = args.review_frame if index == 0 else None
        if review is not None and not (1 <= review <= len(data.eligible) and data.eligible[review-1]):
            raise SystemExit(f"Frame {review} falls outside the eligible swim for {data.name}.")
        names = landmarks(data.side, args.foot)
        baseline = groundtruth.read_labels(groundtruth.labels_path(data.video), *data.size)
        initial = {n: {k: v for k, v in points.items() if k in names}
                   for n, points in baseline.items()}
        out = Path("data/motion-labels") / args.foot / (data.name + ".csv")
        meta = out.with_suffix(".json")
        origin = dict(video=data.source["video"], original_labels=data.source["labels"],
                      side=data.side, landmarks=names)
        if out.exists() and (not meta.exists() or read_json(meta) != origin):
            raise SystemExit(f"Existing labels in {out} have a different source. Preserve them separately.")
        if args.pair_only:
            names = [data.side + "_hip", data.side + "_" + args.foot]
        if not frames:
            print(f"No frames in this subset for {data.name}. Try --subset regular.")
            continue
        if not out.exists():
            write_json(meta, origin)
        if args.fast or args.review_frame is not None:
            from .motion_picker import label
            complete = label(data.video, str(out), frames, names, initial, data.size, review)
        else:
            complete = _label_frames(data.video, str(out), frames, names, initial=initial)
        if not complete:
            break
