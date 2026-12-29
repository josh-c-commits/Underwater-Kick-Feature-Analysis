"""Whole-swim, resumable optimization for the dense six-landmark experiment."""
from __future__ import annotations

from contextlib import ExitStack
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import confidence_fit as cf, confidence_study, mode_inference, motion_bank, search
from .cache import atomic_target, digest, fingerprint, read_json, write_json
from .motion_inputs import WORK, snapshot
from .motion_scores import AXES, BASE, LIMIT, PAIRS, Grid, select
from .pose_cache import project, threshold
from .pose_experiment import reference, write_csv
from .pose_tuning import WEIGHTS, objective
from .reconstruction import compare

MODELS = tuple(confidence_study.MODELS)
WINDOW = 20
TOLERANCE = .01


def candidates(seed):
    # A balanced distribution of model choices, kept fixed across every arm and fold.
    rng = np.random.default_rng(seed)
    space = motion_bank.space(seed)
    settings = [(i, link) for i in range(len(MODELS)) for link in (0, 1)]
    extras = [settings[i] for _ in range(len(space)//len(settings)+1)
              for i in rng.permutation(len(settings))]
    return [(*pt, *s) for pt, s in zip(space, extras)]


def plateau(values, dimensions, window=WINDOW, minimum=TOLERANCE):
    """Two disjoint windows. Values are trial scores, never surrogate predictions."""
    if len(values) < max(3*window, 5*dimensions) or len(values) % window:
        return False
    best = np.minimum.accumulate([np.inf if v is None else v for v in values])
    a, b, c = best[-2*window-1], best[-window-1], best[-1]
    return bool(np.isfinite(a) and (a-b) < minimum*max(a, 1e-12) and (b-c) < minimum*max(b, 1e-12))


def fit_models(training):
    samples = []
    for data, pilot in training:
        table = cf.features(data, pilot, project(pilot, data.turn, data.size), distal="ankle")
        samples.append(cf.labeled_errors(data, table))
    train = pd.concat(samples, ignore_index=True)
    return [cf.Calibration.fit(train, mode, power) for mode, power in confidence_study.MODELS.values()]


def weighted(grid, raw, model, link, pairs, *, details=False):
    """A fitted alternative alongside the crossed gap methods. Never earns observed coverage."""
    tr = grid.tr
    table = cf.features(tr.data, raw, grid.poses, distal="ankle")
    variance = model.predict(table)
    rows, memo = [], {}
    for pair in pairs:
        observed, support = grid.observed(pair)
        table["trusted"] = table.valid & (table.presence >= pair[0]) & (table.visibility >= pair[1])
        key = table.trusted.to_numpy().tobytes()
        if key not in memo:
            xy = cf.smooth(table, tr.times, grid.clean, variance, soft=True,
                           anatomy=cf.ANATOMY if link else 0., limit=LIMIT)*table.scale.iat[0]
            estimates = confidence_study.metric_paths(tr, observed, xy, fill=True, distal="ankle")
            metrics, tables = compare(tr.times, tr.truth, observed, estimates, tr.hip, tr.direction, details)
            memo[key] = metrics, tables, xy
        metrics, tables, xy = memo[key]
        if details:
            return metrics, tables, xy
        from .reconstruction import gaps
        mask = tr.data.eligible
        gap = gaps(tr.times[mask], support[mask])
        fields = {key+"_"+f: stats[f] for key, stats in metrics.items() if key != "joints"
                  for f in ("sse", "total", "unsupported", "reconstructed")}
        rows.append(dict(presence=pair[0], visibility=pair[1], x="weighted", y="weighted",
                         hz=np.nan, **gap, **fields))
    return pd.DataFrame(rows)


def source_code():
    return {k: fingerprint(Path(__file__).with_name(k+".py")) for k in
            ("motion_bank", "motion_inputs", "motion_scores", "motion_search", "pose_cache",
             "pose_experiment", "pose_tuning", "confidence_fit", "confidence_study", "observations",
             "reconstruction", "validation", "calibration", "kicks", "search", "color_trials")}


class Study:
    def __init__(self, args, stack):
        self.args = args
        self.banks = {}
        self.data = {}
        for name in args.clips:
            bank = motion_bank.Bank(args, name, stack)
            self.banks[name] = bank
            self.data[name] = snapshot(bank.data, "ankle", "ankle", WORK/"snapshots")
        if len({d.source["video"] for d in self.data.values()}) != len(args.clips) or len(args.clips) < 2:
            raise ValueError("Need distinct labeled swims")
        self.seed = args.seed
        self.grid = candidates(args.seed)
        self.code = source_code()
        self.recipe = dict(seed=args.seed, code=self.code, grid=digest(self.grid), cutoffs=PAIRS, axes=AXES,
                           start=len(motion_bank.START), window=WINDOW, min_gain=TOLERANCE, models=MODELS,
                           objective="equal normalized RMSE, missing cost 2, no coverage term",
                           sources={k: v.source for k, v in self.data.items()})
        self.folder = WORK/"studies"/digest(self.recipe)[:16]
        write_json(self.folder/"recipe.json", self.recipe)
        print(self.folder, flush=True)

    def inputs(self, name, point):
        d, raw = self.banks[name].get(point[:6])
        data = copy(self.data[name])
        data.boxes = d.boxes
        return data, raw

    def configure(self, training, scales=None):
        self.training = list(training)
        self.root = self.folder/("pooled" if len(training) == len(self.data) else
                                 "train-"+"-".join(training))
        inputs = [(self.data[k], self.banks[k].pilot) for k in training]
        self.models = fit_models(inputs)
        if scales is None:
            baseline = {d.name: Grid(d, pilot).evaluate(BASE, ("direct", "direct"))[0] for d, pilot in inputs}
            scales = reference(baseline, 2.)
        self.scales = scales
        write_json(self.root/"calibration.json", dict(training=self.training, scales=self.scales,
                   models={k: {p: q.tolist() for p, q in m.models.items()} for k, m in zip(MODELS, self.models)}))

    def scan(self, name, point):
        data, raw = self.inputs(name, point)
        # No label-derived weights in the shared, unweighted part of this cache.
        key = digest([self.code, data.source, point[:6], self.banks[name].engine,
                      digest(raw["crop"].tolist()), PAIRS, AXES])
        path = WORK/"grids"/name/(key+".csv")
        grid = Grid(data, raw)
        if path.is_file():
            simple = pd.read_csv(path, float_precision="round_trip")
        else:
            simple = grid.scan()
            write_csv(path, simple)
        fit = weighted(grid, raw, self.models[point[6]], point[7], PAIRS)
        return pd.concat([simple, fit], ignore_index=True)

    def evaluate(self, point):
        path = self.root/"trials"/(digest(point)[:20]+".json")
        if path.is_file():
            return read_json(path)
        if len(point) == 2:
            components = {}
            for name in self.training:
                d, raw = self.inputs(name, point)
                poses = threshold(project(raw, d.turn, d.size), raw["presence"], BASE[0])
                components[name] = objective(d.assess(poses), WEIGHTS)
            result = dict(point=point, original=components, score=float(np.mean(
                [x["loss"] for x in components.values()])), presence=BASE[0], visibility=BASE[1],
                x="direct", y="direct")
        else:
            tables = [self.scan(k, point) for k in self.training]
            primary = select(tables, self.scales, constrained=False)
            result = dict(point=point, **primary, constrained=select(tables, self.scales, constrained=True))
            for clip, table in zip(self.training, tables):
                write_csv(path.parent/clip/path.with_suffix(".csv").name, table)
        write_json(path, result)
        return result

    def optimize(self, arm, budget=None):
        legacy = arm == "control"
        grid = search.GRID if legacy else self.grid
        initial = search.INITIAL if legacy else grid[:len(motion_bank.START)]
        history = self.root/(arm+".json")
        trials = read_json(history) if history.is_file() else []
        seen = [tuple(row["point"]) for row in trials]
        scores = [row["score"] for row in trials]
        if len(seen) != len(set(seen)) or not set(seen).issubset(grid):
            raise ValueError("Invalid search checkpoint")
        while len(seen) < (budget or len(grid)):
            if budget is None and plateau(scores, len(grid[0])):
                break
            point = (initial[len(seen)] if len(seen) < len(initial) else
                     search.propose_point(seen, scores, grid, "ei_mcmc" if legacy else arm, self.seed))
            trial = self.evaluate(point)
            scores.append(trial["score"])
            seen.append(point)
            trials.append(trial)
            write_json(history, trials)
            print(self.root.name, arm, len(seen), "best", round(min(scores), 6), flush=True)
        return trials

    def train(self, names):
        self.configure(names)
        selection = self.root/"selection.json"
        if selection.exists():
            return read_json(selection)
        joint = self.optimize("ei_mcmc")
        budget = len(joint)
        control = self.optimize("control", budget)
        maximin = self.optimize("maximin", budget)
        def winner(rows):
            return min(rows, key=lambda r: r["score"])
        feasible = [dict(point=r["point"], **r["constrained"]) for r in joint if r["constrained"]]
        arms = dict(stable=dict(point=motion_bank.START[0], x="direct", y="direct",
                                presence=BASE[0], visibility=BASE[1]),
                    tracked=dict(point=search.INITIAL[0], x="direct", y="direct",
                                 presence=BASE[0], visibility=BASE[1]),
                    control=winner(control), joint=winner(joint), maximin=winner(maximin))
        if feasible:
            arms["coverage"] = winner(feasible)
        result = dict(training=self.training, scales=self.scales, budget=budget, arms=arms,
                      stop="exhausted" if budget == len(self.grid) else "plateau")
        write_json(selection, result)
        return result


def run(args):
    with ExitStack() as stack:
        study = Study(args, stack)
        study.train(args.clips)
        if args.pooled_only:
            return
        for held in args.clips:
            study.train([k for k in args.clips if k != held])


def parser():
    p = mode_inference.parser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pooled-only", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
