"""Replay the two warmed RTS study arms with linear X and spectral depth, offline only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import fingerprint, read_json, write_json
from .pose_cache import project, threshold
from .pose_experiment import loss, write_csv
from .reconstruction import Trajectories, compare
from .validation import Evaluation


def combine(linear, lomb):
    """Keep only complete coordinates supported by both existing gap rules."""
    xy = np.column_stack((linear[:, 0], lomb[:, 1]))
    xy[~np.isfinite(xy).all(axis=1)] = np.nan
    return xy


def evaluate(tr, poses, visibility, limit):
    stats, fits = tr.evaluate(poses, visibility, limit, details=True)
    paths = {}
    for method, (coords, _) in fits.items():
        paths[method] = {key: values[["x_m", "depth_m"]].to_numpy()
                         for key, values in coords.groupby("landmark", sort=False)}
    paths["hybrid"] = {k: combine(paths["linear"][k], paths["lomb"][k]) for k in tr.truth}
    stats["estimates"]["hybrid"], fits["hybrid"] = compare(
        tr.times, tr.truth, paths["direct"], paths["hybrid"], tr.hip, tr.direction, details=True)
    return stats, fits, paths


def mask_hips(tr, poses, visible, limit, reference, lengths=(1, 5, 11)):
    """Hide all joints for one block before re-estimating smoothing and frequency."""
    truth = tr.truth[tr.hip]
    labels = np.isfinite(truth).all(axis=1) & np.isfinite(reference).all(axis=1)
    columns = [c for c in poses if c.endswith(("_x", "_y")) and not c.startswith("box_")]
    records = []
    for length in lengths:
        for i in np.flatnonzero(labels):
            a = i - length // 2
            b = a + length
            if a < 0 or b > len(poses) or not tr.data.eligible[a:b].all():
                continue
            masked = poses.copy()
            masked.loc[masked.index[a:b], columns] = np.nan
            stats, _, paths = evaluate(tr, masked, visible, limit)
            for name in ("linear", "lomb", "hybrid"):
                xy = paths[name][tr.hip][i]
                records.append(dict(frame=i+1, frames=length, first=a+1, last=b,
                                    method=name, hz=stats["spectrum"]["hz"],
                                    supported=bool(np.isfinite(xy).all()),
                                    x_m=xy[0], depth_m=xy[1], truth_x_m=truth[i, 0],
                                    truth_depth_m=truth[i, 1], error_m=np.linalg.norm(xy-truth[i])))
    return pd.DataFrame(records)


def run(args):
    data = Evaluation(args.clip, read_json(args.settings))
    folder = args.study / "rts-tests" / data.name
    recipe = read_json(folder / "recipe.json")
    if recipe["source"] != data.source:
        raise ValueError("Changed inputs. Refresh the RTS experiment first.")
    rows, masks = [], []
    for arm in ("mild", "rts_mild"):
        info = recipe["raw"][arm]
        if fingerprint(info["path"]) != info["sha256"]:
            raise ValueError(f"Stale raw data for {arm}")
        with np.load(info["path"], allow_pickle=False) as f:
            raw = dict(f)
        p, v = recipe["thresholds"][arm]
        poses = threshold(project(raw, recipe["turn"], data.size), raw["presence"], p)
        tr = Trajectories(data, raw["time_s"])
        stats, fits, paths = evaluate(tr, poses, v, recipe["limit_s"])
        for method, (coords, speeds) in fits.items():
            score = loss(stats, method, recipe["scales"], recipe["lambda_gap"], recipe["tau"])
            rows.append(dict(clip=data.name, arm=arm, method=method, loss=score["loss"],
                             coverage=score["coverage"], G=score["G"],
                             position_rmse=score["position"]["rmse"], speed_rmse=score["speed"]["rmse"],
                             labels_filled=score["position"]["reconstructed"],
                             intervals_filled=score["speed"]["reconstructed"],
                             hip_frames_filled=int(np.isfinite(paths[method][tr.hip][:, 0]).sum()
                                                   - stats["counts"]["hip_frames"])))
            write_csv(folder / "reconstruction" / arm / method / "positions.csv", coords)
            write_csv(folder / "reconstruction" / arm / method / "speeds.csv", speeds)
        trials = mask_hips(tr, poses, v, recipe["limit_s"], paths["direct"][tr.hip])
        masks.append(trials.assign(clip=data.name, arm=arm))
    write_csv(folder / "reconstruction.csv", pd.DataFrame(rows))
    write_csv(folder / "hidden-hips.csv", pd.concat(masks, ignore_index=True))
    write_json(folder / "reconstruction/recipe.json", dict(
        source=fingerprint(folder / "recipe.json"), runner=fingerprint(__file__),
        estimators=fingerprint(Path(__file__).with_name("reconstruction.py")), hidden_frames=[1, 5, 11]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default="workflow.json")
    run(parser.parse_args())
