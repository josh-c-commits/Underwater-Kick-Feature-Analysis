"""Pre-search checks on the two development swims. Each diagnostic uses frozen pilot crops."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import confidence_fit, confidence_study, mode_inference, mode_study
from .cache import digest, fingerprint, write_json
from .motion_inputs import WORK, load_tracks, snapshot
from .motion_scores import BASE, Grid, masked, matched_masked, subsets
from .pose_cache import project
from .pose_experiment import loss, reference, write_csv


def check(args):
    bank, scores, evidence = {}, {}, {}
    for name in args.clips:
        tracks = load_tracks(args, name)
        base, pilot = tracks["baseline"]
        d = snapshot(base, "ankle", "ankle", WORK/"snapshots")
        scores[name] = Grid(d, pilot).evaluate(BASE, ("direct", "direct"))[0]
        bank[name] = d, tracks
        poses = project(pilot, d.turn, d.size)
        features = confidence_fit.features(d, pilot, poses, distal="ankle")
        evidence[name] = d, pilot, poses, features, confidence_fit.labeled_errors(d, features)
    scales = reference(scores, 2.)
    recipe = dict(sources=[d.source for d, _ in bank.values()], scales=scales,
                  code={k: fingerprint(__file__.replace("motion_checks.py", k+".py"))
                        for k in ("motion_checks", "motion_inputs", "motion_scores", "confidence_fit",
                                  "confidence_study", "reconstruction")})
    folder = WORK/"checks"/digest(recipe)[:16]
    write_json(folder/"recipe.json", recipe)
    print(folder, flush=True)
    for name, (data, plans) in bank.items():
        root = folder/name
        rows, errors, shared = [], {}, []
        for track in ("baseline", "adaptive", "combined"):
            prototype, raw = plans[track]
            d = snapshot(prototype, "ankle", "ankle", WORK/"snapshots") if track == "baseline" else None
            if d is None:
                from copy import copy
                d = copy(data)
                d.boxes = prototype.boxes
            grid = Grid(d, raw)
            stats, tables = grid.evaluate(BASE, ("direct", "direct"), True)
            score = loss(stats, "direct", scales, 1., .5)
            write_json(root/track/"loss.json", score)
            write_csv(root/track/"subsets.csv", subsets(d, tables))
            for table, key in zip(tables, ("positions", "speeds")):
                write_csv(root/track/(key+".csv"), table)
            errors[track] = mode_study.residuals(tables)
            shared.extend(mode_study.matched(errors, list(dict.fromkeys(["baseline", track]))))
            rows.append(dict(track=track, coverage=score["coverage"], loss=score["loss"], gap=score["gap_penalty"],
                             position=score["position"]["supported_rmse"], intervals=score["speed"]["observed"],
                             speed=score["speed"]["supported_rmse"], n=score["position"]["observed"]))
        print(name, pd.DataFrame(rows).round(5).to_string(index=False), sep="\n", flush=True)
        write_csv(root/"tracks.csv", pd.DataFrame(rows))
        write_csv(root/"shared.csv", pd.DataFrame(shared))
        data.reference = dict(scales=scales, limit_s=.25, lambda_gap=1., tau=.5)
        train = pd.concat([v[-1] for k, v in evidence.items() if k != name], ignore_index=True)
        confidence_study.evaluate(*evidence[name], train, root/"confidence")
        test = Grid(data, plans["baseline"][1])
        masks = masked(test)
        write_csv(root/"masked.csv", masks)
        write_csv(root/"matched.csv", matched_masked(masks))
        for section in ("regular", "turns", "all"):
            x = test.tr.truth[test.tr.hip][:, 0]
            ii = np.where(data.samples[section].eq(True).to_numpy() & np.isfinite(x))[0]
            velocity = test.tr.direction*np.diff(x[ii])/np.diff(test.tr.times[ii])
            print(name, section, "backward intervals", (velocity < 0).sum(), "/", len(velocity), flush=True)
    return folder


if __name__ == "__main__":
    check(mode_inference.parser().parse_args())
