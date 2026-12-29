"""Label-free, pixel-only preview of the stabilized crop and the independent joint estimates."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from . import experiment_review, frames, joint_trajectories
from .annotate import ESTIMATE_COLOUR, draw_estimates
from .cache import Records, atomic_target, fingerprint, write_json
from .experiment_review import DARK, HEADER, HEIGHT, MUTED, WHITE, WIDTH, Review, text
from .export import VideoOut, camera_track, swimmer_path
from .pose_cache import project, threshold
from .pose_experiment import BASE, write_csv
from .stable_pose import predictions
from .tracking import fixed_box

CONTEXT = 1000


def context(frame, centre, window, prediction, size, number, rts, *, labeled=False):
    """Show the original color and the exact model window in a wider, steady view."""
    canvas = np.full((HEIGHT, CONTEXT, 3), DARK, np.uint8)
    left, top, w, h = fixed_box(*centre, *size, frame.shape[1], frame.shape[0])
    view = canvas[HEADER:HEADER+WIDTH]
    cv2.resize(frame[top:top+h, left:left+w], (CONTEXT, WIDTH), dst=view)
    x, y, width, height = window
    if width:
        def pixel(u, v):
            return round((u-left)*CONTEXT/w), round((v-top)*WIDTH/h)

        for c, thick in [(DARK, 4), ((229, 221, 69), 2)]:
            cv2.rectangle(view, pixel(x, y), pixel(x+width-1, y+height-1), c, thick, cv2.LINE_AA)
    draw_estimates(view, prediction, (left, top, w, h), include_observed=True)
    text(canvas, "ORIGINAL   /   WIDER VIEW", 18, 28, .64, WHITE, 2)
    text(canvas, "Blue outline = full model crop", 18, 56, .52, MUTED)
    text(canvas, f"Frame {number:04d}    {prediction.time_s:.3f} s", CONTEXT-258, 28, .63, WHITE, 2)
    text(canvas, "JOINT RTS   " + ("ON" if rts else "OFF"), CONTEXT-258, 56, .52, MUTED)
    for part, x0 in [("hip", 18), ("ankle", 360)]:
        source = prediction[part+"_source"]
        status = dict(observed="Detected", smoothed="RTS smoothed", linear="Linear estimate",
                      rts_gap="RTS estimate", unsupported="Unavailable")[source]
        if not prediction.track_usable:
            status = "Track excluded"
        colour = ESTIMATE_COLOUR if source in ("linear", "smoothed", "rts_gap") else WHITE
        text(canvas, part.upper() + "    " + status, x0, HEIGHT-39, .58, colour, 2)
    note = ("White rings in the crop mark hand labels. Estimates do not count as observations."
            if labeled else "Image coordinates only    /    No ground-truth labels or metric calibration")
    text(canvas, note, 18, HEIGHT-13, .51, MUTED)
    return canvas


def render(data, path, raw, turn, correct, table, rts):
    review = Review(data, raw, turn, BASE, "MODEL CROP   /   MILD", trajectory=table)
    centers = np.column_stack(camera_track(swimmer_path(data.boxes, data.rate), data.rate))
    aspect = CONTEXT / WIDTH
    # Include the full window even when center corrections move it away from the track.
    x, y, w, h = raw["crop"].T
    centers[:, 0] = np.where(w > 0, x+w/2, centers[:, 0])
    centers[:, 1] = np.where(h > 0, y+h/2, centers[:, 1])
    high = min(max(128, round(1.18*h.max())), data.size[1], int(data.size[0]/aspect))
    size = (round(high*aspect), high)
    with atomic_target(path) as tmp:
        writer = VideoOut(str(tmp), CONTEXT+WIDTH, HEIGHT, data.rate)
        try:
            count = 0
            for count, frame in frames.iter_frames(data.video):
                i = count - 1
                left = context(frame, centers[i], raw["crop"][i], table.iloc[i], size, count, rts,
                               labeled=getattr(data, "labels", None) is not None)
                right = review.draw(i, correct(frame))
                writer.write(np.hstack([left, right]))
            if count != len(table):
                raise ValueError("Video ended before all tracked frames were drawn.")
        finally:
            writer.close()


def run(args):
    folder = args.out
    boxes = pd.read_csv(args.boxes, float_precision="round_trip")
    data = SimpleNamespace(name=args.video.stem, video=str(args.video), boxes=boxes,
                           size=frames.frame_size(str(args.video)), rate=frames.fps(str(args.video)),
                           source=dict(video=fingerprint(args.video), track=fingerprint(args.boxes)),
                           eligible=np.ones(len(boxes), dtype=bool), labels=None)
    raw, turn, correct = predictions(data, args.model, folder)
    poses = threshold(project(raw, turn, data.size), raw["presence"], BASE[0])
    # Name these separately so preview outputs cannot replace a workflow's measured poses.
    write_csv(folder / "preview-poses.csv", poses)
    table = joint_trajectories.trajectories(poses, boxes, data.size, raw["time_s"],
                                           side=args.side, visibility=BASE[1], rts=args.trajectory_rts)
    data.side = table.side.iat[0]
    suffix = "-rts" if args.trajectory_rts else ""
    coords = folder / f"joint-trajectories{suffix}.csv"
    write_csv(coords, table)
    recipe = dict(clip=data.name, source=data.source, model=fingerprint(args.model), turn=turn,
                  side=data.side, thresholds=BASE, trajectory_rts=args.trajectory_rts,
                  frames=len(table), scope="whole video", units="pixels", gap_limit_s=joint_trajectories.LIMIT_S,
                  clean_track=int(table.track_usable.sum()),
                  observed_pairs=int((table.hip_observed & table.ankle_observed).sum()),
                  hip=table.hip_source.value_counts().to_dict(), ankle=table.ankle_source.value_counts().to_dict(),
                  raw=fingerprint(folder/"mild/raw.npz"), coordinates=fingerprint(coords))
    write_json(folder / f"preview{suffix}.json", recipe)
    print(f"{data.side} side, {len(table)} frames. Hip {recipe['hip']}. Ankle {recipe['ankle']}.", flush=True)
    path = folder / f"preview{suffix}.mp4"
    records = Records(folder / "preview-receipts.json")
    inputs = [recipe, fingerprint(__file__), fingerprint(experiment_review.__file__),
              fingerprint(Path(__file__).with_name("annotate.py"))]
    if not records.current(path.stem, inputs, [path]):
        render(data, path, raw, turn, correct, table, args.trajectory_rts)
        records.done(path.stem, inputs, [path])
    print(path, flush=True)
    if getattr(args, "render", None) == "comparison":
        from .comparison import render_comparison
        linear = table
        if args.trajectory_rts:
            linear = joint_trajectories.trajectories(
                poses, boxes, data.size, raw["time_s"], side=data.side, visibility=BASE[1])
        render_comparison(data.video, boxes, poses, linear, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Normalized video")
    parser.add_argument("boxes", type=Path, help="Matching track CSV")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side", choices=["left", "right"])
    parser.add_argument("--render", choices=["comparison"],
                        help="also write the six clean comparison videos under <out>/videos/")
    parser.add_argument("--trajectory-rts", action="store_true", help="Smooth joints for review (off by default)")
    run(parser.parse_args())
