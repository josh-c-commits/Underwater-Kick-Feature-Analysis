"""Replay selected association trials through the unchanged two-pass pose model."""
from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import joint_trajectories, mode_inference, pose_preview
from .cache import Records, fingerprint, read_json, write_json
from .mode_study import matched, residuals
from .observations import observations
from .pose_cache import ROOT, project, threshold
from .pose_experiment import BASE, loss, write_csv
from .reconstruction import Trajectories
from .reliability_study import inputs
from .stable_pose import predictions


def summarize(d, raw, poses, name, folder):
    counts = observations(poses, d.boxes, d.eligible, BASE[1], d.side)[0]
    result = dict(clip=d.name, method=name, pairs=counts["hip_and_ankle_frames"],
                  eligible=counts["interval_frames"])
    if d.cal is not None:
        cfg = d.reference
        tr = Trajectories(d, raw["time_s"], methods=("direct",))
        stats, fits = tr.evaluate(poses, BASE[1], cfg["limit_s"], details=True)
        terms = loss(stats, "direct", cfg["scales"], cfg["lambda_gap"], cfg["tau"])
        write_json(folder/"loss.json", terms)
        for file, table in zip(("positions", "speeds"), fits["direct"]):
            write_csv(folder/(file+".csv"), table)
        result.update(loss=terms["loss"], error=terms["error"], gap=terms["gap_penalty"],
                      position_m=terms["position"]["supported_rmse"], speed_m_s=terms["speed"]["supported_rmse"],
                      positions=terms["position"]["observed"], speeds=terms["speed"]["observed"])
    return result


def run(args, name):
    data, pilot = inputs(args, name)
    root = args.out/name
    stamp = read_json(root/"track-inputs.json")
    if any(fingerprint(Path(__file__).with_name(k+".py")) != v for k, v in stamp["code"].items()):
        raise ValueError("Tracking implementation changed. Rebuild the tracking trials.")
    if (data.source != stamp["source"] or data.control != stamp["pilot"]
            or fingerprint(data.candidates) != stamp["candidates"] or fingerprint(data.marks) != stamp["keys"]):
        raise ValueError("Track trial inputs have changed.")
    base = threshold(project(pilot, data.turn, data.size), pilot["presence"], BASE[0])
    results = [summarize(data, pilot, base, "baseline", root/"baseline")]
    for method in args.methods:
        print(name, method, flush=True)
        folder = root/method
        path = folder/"boxes.csv"
        d = copy(data)
        d.boxes = pd.read_csv(path, float_precision="round_trip")
        d.source = dict(data.source, track=fingerprint(path))
        raw, turn, correct = predictions(d, args.model, folder, times=pilot["time_s"])
        if turn != data.turn or not np.array_equal(raw["frame"], pilot["frame"]):
            raise ValueError("Changed swim direction or frame sequence")
        poses = threshold(project(raw, turn, d.size), raw["presence"], BASE[0])
        write_csv(folder/"poses.csv", poses)
        result = summarize(d, raw, poses, method, folder)
        results.append(result)
        write_json(folder/"outcome.json", result)
        print(result, flush=True)
        records = Records(folder/"review.json")
        review = folder/"review.mp4"
        key = [d.source, d.side, BASE, fingerprint(folder/"mild/raw.npz"), fingerprint(__file__),
               fingerprint(pose_preview.__file__)]
        if not records.current("review", key, [review]):
            table = joint_trajectories.trajectories(poses, d.boxes, d.size, raw["time_s"], side=d.side,
                                                   eligible=d.eligible, visibility=BASE[1])
            pose_preview.render(d, review, raw, turn, correct, table, False)
            records.done("review", key, [review])
    write_csv(root/"replay.csv", pd.DataFrame(results))
    if data.cal is not None:
        methods = list(dict.fromkeys(["baseline", *args.methods]))
        errors = {k: residuals([pd.read_csv(root/k/(f+".csv")) for f in ("positions", "speeds")])
                  for k in methods}
        comparisons = [matched(errors, ["baseline", k]) for k in methods[1:]]
        if len(methods) > 2:
            comparisons.append(matched(errors, methods))
        write_csv(root/"matched.csv", pd.DataFrame([row for group in comparisons for row in group]))


if __name__ == "__main__":
    parser = mode_inference.parser()
    parser.set_defaults(out=ROOT/"reliability")
    parser.add_argument("--methods", nargs="+", choices=["fragments", "straight", "adaptive", "both",
                        "gap", "straight_gap", "sigma_02", "sigma_025", "sigma_03", "combined"],
                        default=["combined"])
    args = parser.parse_args()
    for clip in args.clips:
        run(args, clip)
