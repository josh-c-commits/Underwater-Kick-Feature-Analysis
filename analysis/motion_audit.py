"""Replay frozen decisions exactly, including estimates, observed support and paired controls."""
from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pandas as pd

from .cache import digest, read_json, write_json
from .mode_study import matched, residuals
from .motion_bank import TRACKS
from .motion_scores import Grid, subsets
from .motion_search import MODELS, Study, parser, weighted
from .observations import clean_track, observations
from .pose_cache import threshold
from .pose_experiment import loss, write_csv
from .reconstruction import continuous


def parameters(arm):
    p = arm["point"]
    vals = dict(scale=p[0], forward=p[1], down=0., track="tracked", warm=0., contrast=1.)
    if len(p) >= 6:
        vals.update(track=TRACKS[p[0]], scale=p[1], forward=p[2], down=p[3], warm=p[4], contrast=p[5])
    if len(p) == 8:
        vals.update(noise=MODELS[p[6]], anatomy=.8*p[7])
    return dict(**vals, **{k: arm[k] for k in ("presence", "visibility", "x", "y")})


def regular_velocity(tr, positions):
    """Diagnostic on the fixed regular schedule. Require all frames between endpoints."""
    p = positions.loc[positions.landmark == tr.hip]
    ids = np.flatnonzero(tr.data.samples.regular.eq(True).to_numpy() & p.truth_x_m.notna().to_numpy())
    dt = np.diff(tr.times[ids])
    pred = tr.direction*np.diff(p.x_m.to_numpy()[ids])/dt
    target = tr.direction*np.diff(p.truth_x_m.to_numpy()[ids])/dt
    supported = continuous(p.x_m.notna().to_numpy(), ids)
    pred[~supported] = np.nan
    return pd.DataFrame(dict(first=ids[:-1]+1, last=ids[1:]+1, truth=target, prediction=pred, error=pred-target))


def result(study, name, arm, root):
    data, raw = study.inputs(name, arm["point"])
    grid = Grid(data, raw)
    pair = arm["presence"], arm["visibility"]
    axes = arm["x"], arm["y"]
    if axes[0] == "weighted":
        stats, _ = grid.evaluate(pair, ("direct", "direct"))
        p = arm["point"]
        metrics, tables, _ = weighted(grid, raw, study.models[p[6]], p[7], [pair], details=True)
        stats["estimates"] = {"direct": metrics}
    else:
        stats, tables = grid.evaluate(pair, axes, details=True)
    metrics = stats["estimates"]["direct"]
    score = loss(stats, "direct", study.scales, 1., .5)
    poses = threshold(grid.poses, raw["presence"], pair[0])
    counts = observations(poses, data.boxes, data.eligible, pair[1], data.side)[0]
    position, speed = tables
    regular = regular_velocity(grid.tr, position)
    summary = dict(clip=name, **parameters(arm), error=score["error"], gap=score["gap_penalty"],
                   penalized=score["loss"], two_thirds=score["two_thirds"], half_second=score["half_second"],
                   coverage=score["coverage"], clean=int((data.eligible & clean_track(data.boxes)).sum()),
                   pairs=counts["hip_and_ankle_frames"], eligible=counts["interval_frames"],
                   pose=counts["pose_frames"], visible_pairs=counts["observed_pair_frames"],
                   regular_speed=np.sqrt((regular.error**2).mean()), regular_supported=regular.error.count())
    for field in ("position", "speed", "x", "depth"):
        summary.update({field+"_"+k: v for k, v in metrics[field].items() if k != "sse"})
    write_json(root/"metrics.json", dict(parameters=parameters(arm), score=score, metrics=metrics, counts=counts,
                                         frequency=stats["spectrum"], training=study.training))
    write_csv(root/"subsets.csv", subsets(data, tables))
    write_csv(root/"regular-speed.csv", regular)
    position["estimate"] = np.where(position.x_m.isna(), "unsupported",
        np.where(position.source == "reconstructed", "gap",
                 "smoothed" if axes[0] == "weighted" else
                 np.where(position.landmark == grid.tr.hip, "observed_filtered_x", "observed")))
    write_csv(root/"positions.csv", position.rename(columns={"source":"input_support"}))
    write_csv(root/"speeds.csv", speed.rename(columns={"source":"input_support"}))
    write_csv(root/"accepted.csv", poses)
    write_csv(root/"unfiltered.csv", grid.poses.copy().assign(presence=raw["presence"]))
    err = residuals(tables)
    err["regular_speed"] = regular.error.to_numpy()
    return summary, err, (data, raw, pair, position)


def replay(study, plan, names, *, videos=True):
    if plan["training"] != study.training or plan["scales"] != study.scales:
        raise ValueError("Wrong fold or normalization")
    train = set(names).issubset(study.training)
    if not train and set(names).intersection(study.training):
        raise ValueError("Separate training and test tables")
    tag = "training" if train else "held"
    root = study.root/tag
    records, comparisons = [], []
    for name in names:
        errors, reviews = {}, {}
        for label, arm in plan["arms"].items():
            folder = root/name/label
            row, errors[label], reviews[label] = result(study, name, arm, folder)
            records.append(dict(arm=label, **row))
            if label != "stable":
                comparisons.extend(dict(clip=name, **x) for x in matched(errors, ("stable", label)))
        if videos:
            from .motion_video import render
            render(study, name, root/name, plan["arms"], reviews)
    table = pd.DataFrame(records)
    if train:
        for label in ("joint", "maximin", "coverage"):
            if label not in plan["arms"]:
                continue
            column = "penalized" if label == "coverage" else "error"
            if not np.isclose(plan["arms"][label]["score"], table.loc[table.arm == label, column].mean()):
                raise ValueError("Direct replay and optimization disagree on "+label)
    write_csv(root/"scores.csv", table)
    write_csv(root/"matched.csv", pd.DataFrame(comparisons))
    write_json(root/"receipt.json", dict(selection=digest(plan), training=study.training, scored=names))
    return table


def audit(args):
    with ExitStack() as stack:
        study = Study(args, stack)
        plans = [(args.clips, args.clips)]
        if not args.pooled_only:
            plans.extend(([k for k in args.clips if k != held], [held]) for held in args.clips)
        for train, tested in plans:
            study.configure(train)
            plan = read_json(study.root/"selection.json")
            if train != tested:
                replay(study, plan, train, videos=False)
            scores = replay(study, plan, tested, videos=not args.tables_only)
            print(scores[["clip", "arm", "error", "coverage", "position_supported_rmse",
                          "speed_supported_rmse"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--tables-only", action="store_true")
    audit(p.parse_args())
