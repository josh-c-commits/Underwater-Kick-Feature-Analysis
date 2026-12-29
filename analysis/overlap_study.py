"""Offline two-candidate identity experiment on saved MediaPipe Tasks outputs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import mode_inference, mode_study
from .analysis import camera_path
from .cache import fingerprint, read_json, write_json
from .observations import clean_track, joint, runs
from .pose_cache import ROOT, project, threshold
from .pose_experiment import BASE, write_csv
from .reconstruction import bridge


def torsos(table, data, visibility):
    camera = np.column_stack(camera_path(data.boxes))
    centers = []
    for k in ("hip", "shoulder"):
        x, y, v = joint(table, data.side+"_"+k)
        pixel = np.column_stack((x, y))*data.size
        valid = (v >= visibility) & (pixel >= 0).all(axis=1) & (pixel < data.size).all(axis=1)
        centers.append(np.where(valid[:, None], pixel-camera, np.nan))
    return np.column_stack(centers)


def choose_path(guide, options, original, scale, continuity=2.):
    """Viterbi path through two unordered poses. Each step may swap candidate index."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Need a reliable track width")
    # Change in offset from the pilot penalizes jumps without penalizing normal travel.
    offsets = (options-guide[:, None, :])/scale
    valid = np.isfinite(offsets).all(axis=2)
    offset_cost = np.where(valid, (offsets**2).sum(axis=2), np.inf)
    result = original.copy()
    active = valid.any(axis=1) & (original >= 0)
    if continuity == 0:
        result[active] = offset_cost[active].argmin(axis=1)
        return result
    for a, b in runs(active):
        cost = offset_cost[a].copy()
        parent = np.zeros((b-a, 2), int)
        for i in range(a+1, b):
            jumps = offsets[i-1, :, None, :] - offsets[i, None, :, :]
            step = np.sum(jumps**2, axis=2)
            links = cost[:, None] + continuity*np.where(np.isfinite(step), step, np.inf)
            parent[i-a] = links.argmin(axis=0)
            cost = offset_cost[i] + links.min(axis=0)
        result[b-1] = cost.argmin()
        for i in range(b-1, a, -1):
            result[i-1] = parent[i-a, result[i]]
    return result


def candidates(arrays, data):
    tables = []
    for j in range(2):
        slot = dict(arrays, image=arrays["image"][:, j:j+1],
                    returned=(arrays["returned"] > j).astype(int))
        table, _ = mode_inference.project_tasks(slot, data)
        tables.append(table)
    return tables


def analyze(d, raw, pilot, arm, root, receipt, folder):
    path = root/arm/"raw.npz"
    info = receipt["tasks"][arm]
    if (info["sha256"] != fingerprint(path) or info["control"] != d.control
            or info["num_poses"] != 2 or info["mode"] != arm.split("_")[0].upper()):
        raise ValueError("Stale Tasks pose cache")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if any(not np.array_equal(arrays[k], raw[k]) for k in ("frame", "time_s", "crop")):
        raise ValueError("Two-pose arrays have different geometry or timestamps")
    default, ids = mode_inference.project_tasks(arrays, d)
    if ids != info["chosen"]:
        raise ValueError("Control selection changed")
    ids = np.array(ids)
    tables = candidates(arrays, d)
    clean = clean_track(d.boxes)
    scale = d.boxes.box_w[clean & d.eligible].median()
    guide = torsos(pilot, d, .75)
    guide[~clean | ~d.eligible | (raw["presence"] < .9)] = np.nan
    guide[~np.isfinite(guide).all(axis=1)] = np.nan
    # Short interpolation is a selection hint only. A failed track stays excluded.
    guide = bridge(raw["time_s"], guide, d.eligible, .75)
    options = np.stack([torsos(t, d, BASE[1]) for t in tables], axis=1)
    choice = choose_path(guide, options, ids, scale)
    changed = choice != ids
    nearest = choose_path(guide, options, ids, scale, continuity=0.)

    def select(indices):
        result = default.copy()
        for j, table in enumerate(tables):
            use = (indices != ids) & (indices == j)
            result.loc[use] = table.loc[use]
        return result

    both = (arrays["returned"] == 2) & d.eligible
    separation = np.linalg.norm(options[:, 0, :2]-options[:, 1, :2], axis=1)/scale
    evidence = np.isfinite(guide).all(axis=1) & np.isfinite(options).all(axis=(1, 2))
    labeled = np.zeros(len(ids), bool)
    if d.labels is not None:
        labeled = d.labels.filter(regex="_x$").notna().any(axis=1).to_numpy()
    summary = dict(arm=arm, two=int(both.sum()), bad_track=int((both & ~clean).sum()),
                   visible_hips=int((both & np.isfinite(separation)).sum()),
                   nearby_hips=int((both & (separation < .1)).sum()),
                   comparable=int((both & evidence).sum()),
                   comparable_bad_track=int((both & evidence & ~clean).sum()),
                   path_vs_nearest=int((choice != nearest).sum()),
                   changes=int(changed.sum()), changed_bad_track=int((changed & ~clean).sum()),
                   labeled_changes=int((changed & clean & labeled).sum()))
    write_csv(folder/arm/"decisions.csv", pd.DataFrame(dict(frame=raw["frame"], eligible=d.eligible,
              clean=clean, returned=arrays["returned"], control=ids, nearest=nearest, path=choice, changed=changed,
              comparable=evidence, separation=separation, labeled=labeled)))
    return default, select(nearest), select(choice), summary


def run(args, name):
    d, raw, _ = mode_inference.inputs(args, name)
    root = args.tasks/name
    recipe = read_json(root/"recipe.json")
    if (recipe["control"] != d.control or recipe["source"] != d.source or recipe["turn"] != d.turn
            or recipe["side"] != d.side or recipe["thresholds"] != list(BASE)):
        raise ValueError("Different pilot or thresholds")
    folder = args.out/name/"overlap"
    pilot = threshold(project(raw, d.turn, d.size), raw["presence"], BASE[0])
    tables, stats = {"litert": pilot}, []
    for arm in ("image_2", "video_2"):
        control, nearest, path, summary = analyze(d, raw, pilot, arm, root, recipe, folder)
        tables[arm], tables[arm+"_nearest"], tables[arm+"_path"] = control, nearest, path
        stats.append(summary)
    scores, comparisons, periods = mode_study.evaluate(d, raw["time_s"], tables, folder)
    for k, records in (("decisions", stats), ("metrics", scores), ("matched", comparisons),
                       ("dropouts", periods)):
        write_csv(folder/(k+".csv"), pd.DataFrame(records))
    write_json(folder/"inputs.json", dict(recipe=fingerprint(root/"recipe.json"),
                                         code=fingerprint(__file__), control=d.control))
    print(name, pd.DataFrame(stats).to_string(index=False), sep="\n", flush=True)
    print(pd.DataFrame(scores).filter(items=["arm", "clean_pairs", "position_supported_rmse",
                                              "speed_supported_rmse", "loss"]).to_string(index=False), flush=True)


if __name__ == "__main__":
    p = mode_inference.parser()
    p.add_argument("--tasks", type=Path, default=ROOT/"mode-tests")
    p.set_defaults(out=ROOT/"reliability")
    opts = p.parse_args()
    for name in opts.clips:
        run(opts, name)
