"""Score frozen multi-pose decisions on dense labels, including a separate excluded-track diagnostic."""
from __future__ import annotations

from copy import copy

import numpy as np
import pandas as pd

from . import mode_inference, mode_study, overlap_study
from .cache import digest, fingerprint, read_json, write_json
from .motion_inputs import WORK, snapshot
from .motion_scores import BASE, Grid
from .observations import clean_track, joint
from .pose_cache import ROOT, project, threshold
from .pose_experiment import reference, write_csv


def check(args):
    bank, baseline = {}, {}
    for name in args.clips:
        original, raw, _ = mode_inference.inputs(args, name)
        d = snapshot(original, "ankle", "ankle", WORK/"snapshots")
        task_root = ROOT/"mode-tests"/name
        info = read_json(task_root/"recipe.json")
        if info["source"] != original.source or info["control"] != d.control:
            raise ValueError("Changed multi-person inputs")
        baseline[name] = Grid(d, raw).evaluate(BASE, ("direct", "direct"))[0]
        bank[name] = d, raw, task_root, info
    scales = reference(baseline, 2.)
    for name, (d, raw, task_root, info) in bank.items():
        recipe = dict(source=d.source, pilot=d.control, tasks=fingerprint(task_root/"recipe.json"),
                      scores=scales, selector=fingerprint(overlap_study.__file__), code=fingerprint(__file__))
        root = WORK/"overlap"/name/digest(recipe)[:16]
        d.reference = dict(scales=scales, limit_s=.25, lambda_gap=1., tau=.5)
        pilot = threshold(project(raw, d.turn, d.size), raw["presence"], BASE[0])
        tables, summary = {"litert": pilot}, []
        for arm in ("image_2", "video_2"):
            values = overlap_study.analyze(d, raw, pilot, arm, task_root, info, root)
            tables[arm], tables[arm+"_nearest"], tables[arm+"_path"], totals = values
            summary.append(totals)
        scores, comparisons, _ = mode_study.evaluate(d, raw["time_s"], tables, root)
        for file, records in (("scores", scores), ("matched", comparisons), ("choices", summary)):
            write_csv(root/(file+".csv"), pd.DataFrame(records))
        # Excluded frames never earn coverage or enter optimization. Hip separation
        # in raw source pixels is descriptive and cannot establish true identity.
        decisions = pd.read_csv(root/"video_2/decisions.csv")
        mask = d.eligible & ~clean_track(d.boxes) & decisions.returned.eq(2).to_numpy()
        diag = decisions.loc[mask, ["frame", "changed", "comparable"]].copy()
        key = d.side+"_hip"
        xy = lambda table: np.column_stack(joint(table, key)[:2])*d.size
        truth = xy(d.labels)
        for label, poses in tables.items():
            delta = np.linalg.norm(xy(poses)-truth, axis=1)
            diag[label] = np.where(joint(poses, key)[2] >= BASE[1], delta, np.nan)[mask]
        write_csv(root/"excluded-hips-px.csv", diag)
        write_json(root/"recipe.json", recipe)
        print(root, flush=True)
        print(pd.DataFrame(summary).to_string(index=False))
        print(pd.DataFrame(scores)[["arm", "clean_pairs", "position_supported_rmse",
                                    "speed_supported_rmse"]].to_string(index=False))


if __name__ == "__main__":
    check(mode_inference.parser().parse_args())
