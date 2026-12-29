"""Reconstruct the candidate ledger and threshold sensitivity from completed checkpoints only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .cache import digest, read_json
from .motion_audit import parameters
from .motion_scores import normalized
from .pose_experiment import write_csv


def ledger(root, *, partial=False):
    cfg = read_json(root/"calibration.json")
    iterations, cells = [], {}
    for arm in ("ei_mcmc", "maximin", "control"):
        filename = root/(arm+".json")
        if partial and not filename.exists():
            continue
        trials = read_json(filename)
        best = np.inf
        for step, r in enumerate(trials, 1):
            best = min(best, r["score"])
            record = dict(search=arm, step=step, best=best, score=r["score"], **parameters(r))
            key = digest(r["point"])[:20]
            record["key"] = key
            if arm == "control":
                for clip, components in r["original"].items():
                    record.update({clip+"_"+k: v for k, v in components.items()})
            else:
                for clip in cfg["training"]:
                    grid = pd.read_csv(root/"trials"/clip/(key+".csv"), float_precision="round_trip")
                    scores = normalized(grid, cfg["scales"])
                    k = scores.loc[(scores.x == r["x"]) & (scores.y == r["y"]) &
                                   scores.presence.eq(r["presence"]) & scores.visibility.eq(r["visibility"])]
                    if len(k) != 1:
                        raise ValueError("Missing trial selection")
                    for metric in ["coverage","position_supported_rmse","speed_supported_rmse",
                                   "position_unsupported","speed_unsupported","position_reconstructed",
                                   "speed_reconstructed","error","gap","loss"]:
                        record[clip+"_"+metric] = k[metric].iat[0]
                    if arm == "ei_mcmc":
                        cells.setdefault(clip, []).append(grid.assign(step=step))
                avg = np.mean([record[t+"_error"] for t in cfg["training"]])
                if not np.isclose(avg, r["score"]):
                    raise ValueError("Trial score mismatch")
            iterations.append(record)
    t = pd.DataFrame(iterations)
    before = t.groupby("search").best.shift(20)
    t["relative_gain_20"] = (before-t.best)/before
    write_csv(root/"ledger.csv", t)
    grids = [pd.concat(g, ignore_index=True) for g in cells.values()]
    return t, grids


def sensitivity(root, grids):
    """Re-rank the same EI history. These checks never launch a second search."""
    cfg = read_json(root/"calibration.json")
    axes = grids[0][["step", "presence", "visibility", "x", "y"]].copy()
    axes["min_coverage"] = np.min([g.coverage for g in grids], axis=0)
    axes["gate"] = np.all([g.two_thirds for g in grids], axis=0)
    axes["half_second"] = np.all([g.half_second for g in grids], axis=0)
    axes["gap"] = np.mean([g.mean_distance_s for g in grids], axis=0)
    base = []
    for clip in cfg["training"]:
        info = read_json(root/"training"/clip/"stable/metrics.json")
        base.append(info["score"])
    scenarios = []
    for multiplier in (1., 2., 3.):
        scales = {}
        for k in ("position", "speed"):
            missing = sum(b[k]["unsupported"] for b in base)
            total = sum(b[k]["total"] for b in base)
            sse = sum(b[k]["sse"] for b in base)
            cost = multiplier*np.sqrt(sse/(total-missing))
            scales[k] = dict(missing_cost=cost, baseline_rmse=np.sqrt((sse+missing*cost**2)/total))
        axes["error"] = np.mean([normalized(g, scales).error for g in grids], axis=0)
        for ratio in (0., 1., 2., 4.):
            axes["loss"] = axes.error + (axes.gap*ratio if ratio else 0)
            for gate in ("none", "gate", "gate_and_half_second"):
                keep = np.ones(len(axes), bool)
                if gate != "none":
                    keep &= axes.gate
                if gate == "gate_and_half_second":
                    keep &= axes.half_second
                valid = axes.loc[keep & axes.loss.notna()]
                values = valid.loc[valid.loss.idxmin()].to_dict() if len(valid) else {}
                scenarios.append(dict(multiple=multiplier, penalty_per_second=ratio, constraint=gate,
                                      admissible=len(valid), **values))
        if multiplier == 2:
            for key, cols in (("thresholds", ["presence", "visibility"]), ("axes", ["x", "y"])):
                winners = axes.loc[axes.groupby(cols).error.idxmin()].drop(columns="loss")
                write_csv(root/(key+".csv"), winners)
    table = pd.DataFrame(scenarios)
    write_csv(root/"sensitivity.csv", table)
    return table


def combine(root):
    folds = sorted(root.glob("train-*"))
    if not folds or len(folds) != len(read_json(root/"recipe.json")["sources"]):
        raise ValueError("Incomplete whole-swim folds")
    held = []
    for folder in [root/"pooled", *folds]:
        trials, grids = ledger(folder)
        selection = read_json(folder/"selection.json")
        if not (trials.groupby("search").size() == selection["budget"]).all():
            raise ValueError("Unequal search budgets")
        sensitivity(folder, grids)
        if folder.name != "pooled":
            scored = pd.read_csv(folder/"held/scores.csv")
            if set(scored["clip"]) & set(selection["training"]):
                raise ValueError("A swim appears in its own training data")
            held.append(scored.assign(fold=folder.name))
    table = pd.concat(held, ignore_index=True)
    write_csv(root/"held.csv", table)
    summary = table.groupby("arm")[["error", "coverage", "position_supported_rmse", "speed_supported_rmse",
                                    "regular_speed"]].mean()
    summary["swims"] = table.groupby("arm")["clip"].nunique()
    write_csv(root/"held-mean.csv", summary.reset_index())
    return summary


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    print(combine(p.parse_args().study))
