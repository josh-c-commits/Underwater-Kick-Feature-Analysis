"""Compare gap estimators on identical saved crops, and test the shape of the labeled hip path."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import digest, fingerprint, write_json
from .mode_inference import inputs
from .pose_cache import ROOT, project, threshold
from .pose_experiment import BASE, loss, write_csv
from .reconstruction import AXES, AXIS_METHODS, POLY_FLANK_S, Trajectories, masked_points

BLOCKS = (1, 5, 11)


def drift(times, hip):
    """Shape diagnostic only. Leave out each interior hand click before fitting both axes."""
    ids = np.flatnonzero(np.isfinite(hip).all(axis=1))
    rows = []
    if len(ids) < 6:
        raise ValueError("Need six or more placed hip labels to compare whole-swim curves.")
    t = times[ids]
    z = 2 * (t - t[0]) / np.ptp(t) - 1
    for degree, name in enumerate(("line", "quadratic", "cubic"), 1):
        design = np.polynomial.polynomial.polyvander(z, degree)
        for j in range(1, len(ids) - 1):
            keep = np.arange(len(ids)) != j
            coef, _, rank, _ = np.linalg.lstsq(design[keep], hip[ids[keep]], rcond=None)
            if rank != degree + 1:
                raise ValueError("Degenerate click times.")
            x, y = design[j] @ coef
            tx, ty = hip[ids[j]]
            rows.append(dict(method=name, frame=ids[j]+1, time_s=t[j], x_m=x, depth_m=y,
                             truth_x_m=tx, truth_depth_m=ty, error_x_m=x-tx, error_depth_m=y-ty))
    return pd.DataFrame(rows)


def rmse_cm(rows):
    return {k + "_cm": float(100 * np.sqrt(np.mean(rows["error_" + k + "_m"].to_numpy() ** 2)))
            if len(rows) else None for k in ("x", "depth")}


def matched_errors(masked, hip):
    """Exactly the same masked frames enter every error in a given group."""
    rows = []
    for length, subset in masked.groupby("block_frames"):
        for scope, group in (("hip", subset[subset.landmark == hip]), ("all", subset)):
            if group.empty:
                continue
            wide = group.pivot(index=["frame", "landmark"], columns="method", values="error_m")
            common = wide[list(AXIS_METHODS)].dropna().index
            for method, table in group.groupby("method", sort=False):
                if method == "direct":
                    continue  # removed at the center by construction
                paired = table.set_index(["frame", "landmark"]).loc[common]
                records = dict(block_frames=length, scope=scope, method=method, targets=len(table),
                               supported=int(table.error_m.notna().sum()), common=len(common))
                rows.append(dict(**records, **rmse_cm(paired)))
    return pd.DataFrame(rows)


def evaluate(data, raw, folder):
    cfg = data.reference
    poses = threshold(project(raw, data.turn, data.size), raw["presence"], BASE[0])
    tr = Trajectories(data, raw["time_s"], methods=AXES)
    stats, fits = tr.evaluate(poses, BASE[1], cfg["limit_s"], details=True)
    results = []
    for method, (coords, speeds) in fits.items():
        terms = loss(stats, method, cfg["scales"], cfg["lambda_gap"], cfg["tau"])
        x, y = AXES[method]
        results.append(dict(method=method, x_method=x, depth_method=y,
                            pairs=stats["counts"]["hip_and_ankle_frames"],
                            **{k: v for k, v in terms.items() if k not in ("position", "speed")},
                            **{k+"_"+field: v for k in ("position", "speed")
                               for field, v in terms[k].items()},
                            **{k+"_supported_rmse_m": stats["estimates"][method][k]["supported_rmse"]
                               for k in ("x", "depth")}))
        write_csv(folder / method / "positions.csv", coords)
        write_csv(folder / method / "speeds.csv", speeds)
    masked = masked_points(tr, poses, BASE[1], cfg["limit_s"], BLOCKS)
    paired = matched_errors(masked, tr.hip)
    trends = drift(tr.times, tr.truth[tr.hip])
    shape = pd.DataFrame([dict(method=m, targets=len(r), **rmse_cm(r))
                          for m, r in trends.groupby("method", sort=False)])
    for name, table in [("natural", pd.DataFrame(results)), ("masked", masked), ("matched", paired),
                        ("drift-targets", trends), ("drift", shape)]:
        write_csv(folder / (name+".csv"), table)
    write_json(folder / "spectrum.json", stats["spectrum"])
    return tr, fits, paired


def run(args):
    for name in args.clips:
        data, raw, correct = inputs(args, name)
        recipe = dict(source=data.source, raw=data.control, thresholds=BASE, blocks=BLOCKS,
                      axes=AXES, poly_flank_s=POLY_FLANK_S,
                      scoring={k: data.reference[k] for k in ("scales", "lambda_gap", "tau", "limit_s")},
                      code={k: fingerprint(Path(__file__).with_name(k+".py")) for k in
                            ("axis_study", "reconstruction", "pose_experiment", "observations",
                             "pose_cache", "calibration", "mode_inference")})
        folder = ROOT / "axis-tests" / name / digest(recipe)[:16]
        print(folder, flush=True)
        tr, fits, paired = evaluate(data, raw, folder)
        write_json(folder / "recipe.json", recipe)
        if not args.tables_only:
            from .axis_review import render
            render(data, raw, correct, tr, fits, paired, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="+")
    parser.add_argument("--study", type=Path, required=True, help="budget directory of a saved RTS study")
    parser.add_argument("--model", type=Path, required=True, help="Full model for verifying the cache only")
    parser.add_argument("--settings", default="workflow.json")
    parser.add_argument("--tables-only", action="store_true")
    parser.set_defaults(preview=None)
    run(parser.parse_args())
