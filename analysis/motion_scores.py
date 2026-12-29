"""Dense swim search scores. Keep the experimental selection separate from measurements."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .observations import clean_track, filtered, joint
from .pose_cache import project
from .pose_experiment import BASE, loss
from .reconstruction import (AXIS_METHODS, Trajectories, bridge, combine, compare,
                             frequency, gaps)

LIMIT = .25
PERIODS = (.5, 1., 2.)
PAIRS = tuple(product((.30, .45, .60, .75, .90), (.30, .50, .70, .90)))


def alternatives(tr, observed, clean, hz):
    """Cross X and depth. When both axes use a sinusoid they share a flank size."""
    methods = ["direct", *AXIS_METHODS]
    base = {"direct": observed}
    for key in methods[1:]:
        degree = {"quadratic": 2, "cubic": 3}.get(key)
        windows = PERIODS if key == "lomb" else (1.,)
        for span in windows:
            tag = key if span == 1 else f"lomb{span:g}"
            if key == "lomb" and hz is None:
                base[tag] = observed
                continue
            base[tag] = {k: bridge(tr.times, v, clean, LIMIT, hz if key == "lomb" else None,
                                   degree=degree, flank_periods=span) for k, v in observed.items()}
    return base


def combinations():
    yield "direct", "direct"
    for x, y in product(AXIS_METHODS, repeat=2):
        for span in PERIODS if "lomb" in (x, y) else (1.,):
            tag = "lomb" if span == 1. else f"lomb{span:g}"
            yield tag if x == "lomb" else x, tag if y == "lomb" else y


AXES = tuple(combinations())


def mixed(base, axes):
    x, y = axes
    if x == y:
        return base[x]
    return {k: combine(p, base[y][k]) for k, p in base[x].items()}


class Grid:
    """One projection, one calibration per joint and identical masks to Trajectories."""
    def __init__(self, data, raw):
        self.tr = tr = Trajectories(data, raw["time_s"], methods=("direct",))
        self.clean = data.eligible & clean_track(data.boxes)
        self.poses = project(raw, data.turn, data.size)
        self.presence = raw["presence"]
        self.xy, self.visibility = {}, {}
        for name in tr.truth:
            x, y, v = joint(self.poses, name)
            good = (self.clean & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
                    & np.isfinite(v) & np.isfinite(self.presence))
            self.visibility[name] = np.where(good, v, -np.inf)
            self.xy[name] = tr.metric(self.poses, name)

    def observed(self, pair, block=None):
        p, v = pair
        tr = self.tr
        accepted = (self.presence >= p)
        if block is not None:
            accepted[block] = False
        ok = {k: accepted & (values >= v) for k, values in self.visibility.items()}
        support = ok[tr.hip] & ok[tr.ankle]
        observed = {k: np.where(ok[k][:, None], xy, np.nan) for k, xy in self.xy.items()}
        observed[tr.hip][:, 0] = filtered(observed[tr.hip][:, 0], tr.data.rate)
        return observed, support

    def paths(self, pair, block=None):
        tr = self.tr
        observed, support = self.observed(pair, block)
        peak = frequency(tr.times, observed[tr.ankle][:, 1]-observed[tr.hip][:, 1])
        eligible = tr.data.eligible
        return (alternatives(tr, observed, self.clean, peak["hz"]),
                gaps(tr.times[eligible], support[eligible]), peak)

    def evaluate(self, pair, axes, details=False):
        paths, gap, peak = self.paths(pair)
        tr = self.tr
        metrics, tables = compare(tr.times, tr.truth, paths["direct"], mixed(paths, axes),
                                  tr.hip, tr.direction, details)
        return dict(gaps=gap, estimates={"direct": metrics}, spectrum=peak), tables

    def scan(self, pairs=PAIRS):
        rows = []
        tr = self.tr
        for pair in pairs:
            paths, gap, peak = self.paths(pair)
            for axes in AXES:
                metrics, _ = compare(tr.times, tr.truth, paths["direct"], mixed(paths, axes),
                                     tr.hip, tr.direction)
                fields = {key+"_"+f: stats[f] for key, stats in metrics.items() if key != "joints"
                          for f in ("sse", "total", "unsupported", "reconstructed")}
                rows.append(dict(presence=pair[0], visibility=pair[1], x=axes[0], y=axes[1],
                                 hz=peak["hz"], **gap, **fields))
        return pd.DataFrame(rows)


def normalized(table, scales, gap_weight=1., tau=.5):
    """Vectorized equivalent of pose_experiment.loss. Frozen missing costs apply to both arms."""
    result = table.copy()
    terms = []
    for k in ("position", "speed"):
        n = table[k+"_total"]
        missing = table[k+"_unsupported"]
        sse = table[k+"_sse"]
        value = (sse+missing*scales[k]["missing_cost"]**2)/n
        terms.append(value/scales[k]["baseline_rmse"]**2)
        result[k+"_rmse"] = np.sqrt(value)
        result[k+"_supported_rmse"] = np.sqrt(sse/(n-missing).replace(0, np.nan))
    result["error"] = np.sqrt((terms[0]+terms[1])*.5)
    result["gap"] = gap_weight*pd.to_numeric(table.mean_distance_s)/tau
    result["loss"] = result.error + result.gap
    return result


def select(tables, scales, *, constrained):
    """Minimize one common cutoff pair and axis pair across all training swims."""
    terms = [normalized(t, scales) for t in tables]
    keys = ["presence", "visibility", "x", "y"]
    if any(not t[keys].equals(terms[0][keys]) for t in terms[1:]):
        raise ValueError("Mismatched inner grids")
    scores = np.mean([t.loss if constrained else t.error for t in terms], axis=0)
    if constrained:
        scores[~np.all([t.two_thirds for t in terms], axis=0)] = np.inf
    if not np.isfinite(scores).any():
        return None
    j = int(np.argmin(np.where(np.isfinite(scores), scores, np.inf)))
    return dict(score=float(scores[j]), **terms[0].iloc[j][keys].to_dict())


def subsets(data, tables):
    """Uniform samples, the dense second and candidate turns overlap. They are not independent."""
    positions, speeds = tables
    rows = []
    for subset in ("all", "regular", "dense", "centers", "turns"):
        frames = data.samples.index[data.samples[subset].eq(True)]
        p = positions[positions.frame.isin(frames) & positions.truth_x_m.notna()]
        for part, f in [("all", p), *p.groupby("landmark")]:
            dx = f.x_m-f.truth_x_m
            dy = f.depth_m-f.truth_depth_m
            rows.append(dict(subset=subset, part=part, n=len(f), supported=int(dx.notna().sum()),
                             recovered=int(f.source.eq("reconstructed").sum()),
                             x_rmse=np.sqrt((dx**2).mean()), y_rmse=np.sqrt((dy**2).mean()),
                             rmse=np.sqrt((dx**2+dy**2).mean())))
    for key, rows_v in speeds.groupby(speeds.end_frame-speeds.start_frame):
        err = rows_v.mean_m_s-rows_v.truth_mean_m_s
        rows.append(dict(subset=f"interval_{key}", part="hip_speed", n=len(rows_v),
                         supported=int(err.notna().sum()), recovered=int(rows_v.source.eq("reconstructed").sum()),
                         rmse=np.sqrt((err**2).mean())))
    return pd.DataFrame(rows)


def masked(grid, lengths=(1, 5, 11), landmarks=None):
    """Remove whole blocks before filtering and frequency estimation. No simulated click targets."""
    tr = grid.tr
    direct, _ = grid.observed(BASE)
    names = list(tr.truth) if landmarks is None else landmarks
    known = {k: np.isfinite(tr.truth[k]).all(axis=1) & np.isfinite(direct[k]).all(axis=1) for k in names}
    rows = []
    for length in lengths:
        for i in np.flatnonzero(np.logical_or.reduce(list(known.values()))):
            a = i-length//2
            if a < 0 or a+length > len(tr.times):
                continue
            base, _, _ = grid.paths(BASE, slice(a, a+length))
            for k in names:
                if not known[k][i]:
                    continue
                for method, coords in base.items():
                    if method == "direct":
                        continue
                    x, y = coords[k][i]-tr.truth[k][i]
                    rows.append(dict(frame=i+1, part=k, block=length, method=method,
                                     turn=bool(tr.data.samples.at[i+1, "turns"]), dx=x, dy=y))
    return pd.DataFrame(rows)


def matched_masked(rows):
    result = []
    for length, subset in rows.groupby("block"):
        valid = subset.dx.notna() & subset.dy.notna()
        common = valid.groupby([subset.frame, subset.part]).transform("all")
        for (key, turn, method), group in subset.groupby(["part", "turn", "method"]):
            fit = group.loc[common.loc[group.index]]
            result.append(dict(block=length, part=key, turn=turn, method=method, targets=len(group),
                               supported=int(group.dx.notna().sum()), common=len(fit),
                               x_cm=100*np.sqrt((fit.dx**2).mean()), y_cm=100*np.sqrt((fit.dy**2).mean())))
    return pd.DataFrame(result)
