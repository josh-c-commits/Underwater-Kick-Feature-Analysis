"""Controlled offline replays of tracking, uncertainty and reconstruction experiments."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import frames, mode_inference, tracking_trials
from .association import keyframes_path, load_keyframes
from .cache import fingerprint, read_json, write_json
from .pose_cache import ROOT, project
from .pose_experiment import BASE, write_csv
from .tracking import candidates_path


def inputs(args, clip):
    if args.preview and args.preview.name == clip:
        # Use the one-click track, before any of the recovery experiments.
        root = args.preview
        video = str(root / (clip+".mp4"))
        path = root / "boxes.csv"
        keys = root / "seed.json"
        source = dict(video=fingerprint(video), track=fingerprint(path))
        boxes = pd.read_csv(path, float_precision="round_trip")
        d = SimpleNamespace(name=clip, video=video, boxes=boxes, size=frames.frame_size(video),
                            rate=frames.fps(video), eligible=np.ones(len(boxes), bool),
                            side=read_json(root/"preview.json")["side"], source=source, cal=None, labels=None)
        d.turn = read_json(root/"preview.json")["turn"]
        raw_path = root / "mild/raw.npz"
        r = read_json(raw_path.with_suffix(".json"))
        if (r["sha256"] != fingerprint(raw_path) or r["recipe"]["model"] != fingerprint(args.model)
                or any(r["recipe"][k] != v for k, v in source.items())
                or r["recipe"]["orientation"] != d.turn):
            raise ValueError("Stale one-click prediction cache")
        with np.load(raw_path, allow_pickle=False) as f:
            raw = dict(f)
        d.control = r["sha256"]
    else:
        d, raw, _ = mode_inference.inputs(args, clip)
        keys = Path(keyframes_path(d.video))
        path = d.out / "boxes.csv"
    candidates = Path(candidates_path(str(path)))
    if not np.array_equal(d.boxes.frame.to_numpy(), raw["frame"]):
        raise ValueError("Pose frame numbers and track are misaligned.")
    d.marks = keys
    d.candidates = candidates
    return d, raw


def track(args, d, raw, out):
    blobs = pd.read_csv(d.candidates, float_precision="round_trip")
    tracks, evidence, details, rows = tracking_trials.compare_tracks(
        d, raw, project(raw, d.turn, d.size), blobs, load_keyframes(d.marks))
    for name, table in tracks.items():
        if name != "baseline":
            write_csv(out/name/"boxes.csv", table)
    write_csv(out/"association.csv", pd.DataFrame(rows))
    write_csv(out/"frames.csv", details)
    write_json(out/"proposals.json", evidence)
    write_json(out/"track-inputs.json", dict(source=d.source, pilot=d.control,
               candidates=fingerprint(d.candidates), keys=fingerprint(d.marks),
               code={k: fingerprint(Path(__file__).with_name(k+".py")) for k in
                     ("association", "tracking_trials", "auto_seeds", "tracking")}))
    print(d.name, len(evidence["trusted_frames"]), "straight references,", len(evidence["groups"]),
          "group proposals", flush=True)
    print(pd.DataFrame(rows).drop(columns=["clip", "eligible"]).to_string(index=False), flush=True)
    print({k: s["automatic_frames"] for k,s in evidence["seeds"].items()}, flush=True)


def main():
    parser = mode_inference.parser()
    parser.set_defaults(out=ROOT/"reliability")
    args = parser.parse_args()
    for name in args.clips:
        d, raw = inputs(args, name)
        track(args, d, raw, args.out/name)


if __name__ == "__main__":
    main()
