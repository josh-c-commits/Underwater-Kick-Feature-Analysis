"""Offline matched test of a backward pass on projected swimmer length."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import color_trials, reach_filter, stable_crop, window_study
from .cache import digest, fingerprint, read_json, write_json
from .pose_cache import project, threshold
from .pose_experiment import BASE, write_csv
from .validation import Evaluation

COMPARISONS = (("kalman", "rts"), ("kalman_pad", "rts_pad"), ("mild", "rts_mild"))


def run(args):
    d = Evaluation(args.clip, read_json(args.settings))
    selection, original, sources = window_study.inputs(args.study, d, args.model)
    forward = args.study / "window-tests" / d.name
    out = args.study / "rts-tests" / d.name
    pilot = original["production"]
    turn = sources["production"]["turn"]
    settings = tuple(selection["selected"]["direct"]["thresholds"])
    pairs = {k: BASE if a == "mild" else settings for a, b in COMPARISONS for k in (a, b)}
    transforms = {k: (None, None) for k in pairs}
    for name, fn, params in color_trials.variants():
        if name == "mild":
            transforms["mild"] = transforms["rts_mild"] = (
                fn, dict(params, code=fingerprint(color_trials.__file__)))
    evidence = stable_crop.evidence(d.boxes, pilot, d.size, turn, d.rate)
    old, new = {}, {}
    for use_rts, plans in [(False, old), (True, new)]:
        for name, boxes, trace in reach_filter.variants(
                evidence, d.size, original["previous"]["crop"], rts=use_rts):
            plans[name] = boxes
            if use_rts:
                write_csv(out / name / "windows.csv", trace)
    old["mild"], new["rts_mild"] = old["kalman"], new["rts"]
    # Read the original controls only if forward geometry and inference inputs match.
    arrays = window_study.infer(d, args.model, pilot, turn, forward, old, transforms, cached_only=True)
    arrays.update(window_study.infer(d, args.model, pilot, turn, out, new, transforms))
    pilot_table = threshold(project(pilot, turn, d.size), pilot["presence"], .3)
    overview, matched, sensitivity, refs, raw = [], [], [], {}, {}
    for a, b in COMPARISONS:
        for name in (a, b):
            values = arrays[name]
            path = (forward if name == a else out) / name / "raw.npz"
            raw[name] = dict(path=str(path), sha256=fingerprint(path))
            if not (np.array_equal(values["time_s"], pilot["time_s"])
                    and np.array_equal(values["frame"], pilot["frame"])):
                raise ValueError("Raw control and candidate timestamps must match.")
            measures, refs[name] = window_study.score_set(
                d, values, turn, selection["scales"], pairs[name], out / name)
            geo = window_study.geometry(d, values, pilot_table)
            overview.append(dict(clip=d.name, method=name, **measures, **geo))
            print(name, measures["clean_pairs"], measures["loss"], flush=True)
            for cut in sorted({settings, BASE, (.1, .5), (.3, .7)}):
                alt = measures if cut == pairs[name] else window_study.score_set(
                    d, values, turn, selection["scales"], cut)[0]
                sensitivity.append(dict(clip=d.name, method=name, **alt))
        delta = np.any(arrays[a]["crop"] != arrays[b]["crop"], axis=1)
        matched.append(dict(clip=d.name, baseline=a, candidate=b,
                            changed_crops=int((d.eligible & delta).sum()),
                            **window_study.common(refs[a], refs[b])))
    write_csv(out / "overview.csv", pd.DataFrame(overview))
    write_csv(out / "matched.csv", pd.DataFrame(matched))
    write_csv(out / "thresholds.csv", pd.DataFrame(sensitivity))
    write_csv(out / "length-mask.csv", reach_filter.masking_check(evidence, d.eligible, rts=True))
    write_json(out / "recipe.json", dict(
        source=d.source, turn=turn, study=digest(selection), inputs=sources, raw=raw,
        thresholds=pairs, scales=selection["scales"], lambda_gap=1., tau=.5, limit_s=.25,
        estimator="direct", implementation={Path(m.__file__).stem: fingerprint(m.__file__)
        for m in (stable_crop, reach_filter, color_trials, window_study)} | {"runner": fingerprint(__file__)}))
    window_study.review(d, out, turn, arrays, transforms, pairs, COMPARISONS)
    print("Completed", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default="workflow.json")
    parser.add_argument("--model", type=Path, required=True)
    run(parser.parse_args())
