"""Offline, timestamped trajectory experiments. No output here is a measured event."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lombscargle

from .analysis import camera_path, direction_of_travel
from .calibration import series_world_x
from .landmarks import LANDMARK_NAMES
from .observations import filtered, joint, observations, runs

ESTIMATORS = ("direct", "linear", "lomb")
AXIS_METHODS = ("linear", "lomb", "quadratic", "cubic")
AXES = {"direct": ("direct", "direct")}
AXES.update({(x if x == y else f"{x}_{y}"): (x, y) for x in AXIS_METHODS for y in AXIS_METHODS})
POLY_FLANK_S = 0.20


def combine(x_path, depth_path):
    """A mixed position needs simultaneous support for both coordinates."""
    xy = np.column_stack((x_path[:, 0], depth_path[:, 1]))
    xy[~np.isfinite(xy).all(axis=1)] = np.nan
    return xy


def gaps(times, accepted):
    """Nearest observed timestamp distance for every eligible frame, including both tails."""
    times, accepted = np.asarray(times, float), np.asarray(accepted, bool)
    if (
        not times.size
        or times.ndim != 1
        or times.shape != accepted.shape
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Need one ordered, finite timestamp per eligible frame.")
    available = times[accepted]
    result = dict(
        coverage=float(accepted.mean()),
        two_thirds=3 * len(available) >= 2 * len(times),
        half_second=False,
        mean_distance_s=None,
        max_spacing_s=None,
    )
    if available.size:
        i = np.searchsorted(available, times)
        distance = np.minimum(
            abs(times - available[np.maximum(i - 1, 0)]),
            abs(times - available[np.minimum(i, len(available) - 1)]),
        )
        spacing = float(np.diff(np.r_[times[0], available, times[-1]]).max())
        result.update(
            mean_distance_s=float(distance.mean()),
            max_spacing_s=spacing,
            half_second=spacing <= 0.5 + 1e-12,
        )
    return result


def frequency(times, relative):
    """Provisional evidence checks for reconstruction only, independent of cadence reporting."""
    ok = np.isfinite(relative)
    t, y = times[ok], relative[ok]
    evidence = dict(hz=None, n=len(t), power=None, rival_ratio=None)
    if len(t) < 8:
        return evidence
    residual = y - np.polyval(np.polyfit(t, y, 1), t)
    upper = min(8.0, 0.5 / np.median(np.diff(times)))
    if upper <= 0.5 or np.linalg.norm(residual) < 1e-10:
        return evidence
    grid = np.linspace(0.5, upper, max(100, int(10 * np.ptp(t) * (upper - 0.5))))
    power = lombscargle(t, residual, 2 * np.pi * grid, normalize=True)
    peak = int(np.argmax(power))
    if not np.isfinite(power[peak]) or power[peak] <= 0:
        return evidence
    hz = float(grid[peak])
    rivals = power[abs(grid - hz) >= 1 / np.ptp(t)]
    rival = float(rivals.max() / power[peak]) if rivals.size else 1.0
    evidence.update(candidate_hz=hz, power=float(power[peak]), rival_ratio=rival)
    if 0 < peak < len(grid) - 1 and hz * np.ptp(t) >= 2 and power[peak] >= 0.2 and rival <= 0.8:
        evidence["hz"] = hz
    return evidence


def bridge(times, xy, clean, limit, hz=None, *, degree=None, flank_periods=1.):
    """Fill bounded holes from original flanks only. Never cross a bad track or extrapolate."""
    if degree is not None and (degree not in (2, 3) or hz is not None):
        raise ValueError("Choose a harmonic or a degree 2 or 3 polynomial.")
    if not np.isfinite(flank_periods) or flank_periods <= 0:
        raise ValueError("A spectral flank must cover a positive number of periods.")
    out = xy.copy()
    observed = np.isfinite(xy).all(axis=1)
    for start, stop in runs(clean):
        for i, j in runs(~observed[start:stop]):
            a, b = start + i - 1, start + j
            if a < start or b >= stop or times[b] - times[a] > limit:
                continue
            u = (times[a : b + 1] - times[a])[:, None] / (times[b] - times[a])
            trend = xy[a] * (1 - u) + xy[b] * u
            if hz is not None or degree is not None:
                # Original points only. Anchor the fitted curvature to the two
                # observed endpoints, just as for the existing harmonic bridge.
                flank = POLY_FLANK_S if degree is not None else flank_periods / hz
                lo = max(start, np.searchsorted(times, times[a] - flank))
                hi = min(stop, np.searchsorted(times, times[b] + flank, side="right"))
                support = observed[lo:hi]
                if support.sum() < 8 or support[: a - lo + 1].sum() < 2 or support[b - lo :].sum() < 2:
                    continue
                t = times[lo:hi] - times[a]
                if degree is None:
                    phase = 2 * np.pi * hz * t
                    design = np.column_stack((np.ones_like(t), t, np.sin(phase), np.cos(phase)))
                else:
                    # Center and rescale actual timestamps for numerical stability.
                    z = (t - (t[0] + t[-1]) / 2) / (np.ptp(t) / 2)
                    design = np.polynomial.polynomial.polyvander(z, degree)
                coeff, _, rank, singular = np.linalg.lstsq(design[support], xy[lo:hi][support], rcond=None)
                if rank < design.shape[1] or singular[-1] < 1e-5 * singular[0]:
                    continue
                curve = design[a - lo : b - lo + 1] @ coeff
                trend += curve - curve[0] * (1 - u) - curve[-1] * u
            out[a + 1 : b] = trend[1:-1]
    return out


def residuals(error, inferred):
    supported = np.isfinite(error)
    valid = error[supported]
    return dict(
        total=len(error),
        observed=int((supported & ~inferred).sum()),
        reconstructed=int((supported & inferred).sum()),
        unsupported=int((~supported).sum()),
        sse=float(valid @ valid),
        supported_rmse=float(np.sqrt(np.mean(valid**2))) if valid.size else None,
    )


def continuous(mask, indices):
    """Include every frame between each pair of labelled endpoints."""
    bad = np.r_[0, np.cumsum(~mask)]
    return bad[indices[1:] + 1] == bad[indices[:-1]]


def compare(times, truth, observed, predicted, hip, direction, details=False):
    """Fixed label denominators. Require continuous support for each hip speed interval."""
    errors, fills, rows, joints = [], [], [], {}
    for name, target in truth.items():
        i = np.flatnonzero(np.isfinite(target).all(axis=1))
        estimate = predicted[name]
        original = np.isfinite(observed[name]).all(axis=1)
        supported = np.isfinite(estimate).all(axis=1)
        delta = estimate[i] - target[i]
        diff = np.linalg.norm(delta, axis=1)
        errors.append(delta)
        fills.append(~original[i])
        joints[name] = residuals(diff, ~original[i])
        if details:
            rows.append(
                pd.DataFrame(
                    dict(
                        frame=np.arange(1, len(times) + 1),
                        time_s=times,
                        landmark=name,
                        source=np.where(
                            original, "observed", np.where(supported, "reconstructed", "unsupported")
                        ),
                        x_m=estimate[:, 0],
                        depth_m=estimate[:, 1],
                        truth_x_m=target[:, 0],
                        truth_depth_m=target[:, 1],
                    )
                )
            )
        if name != hip:
            continue
        dt = np.diff(times[i])
        actual = direction * np.diff(target[i, 0]) / dt
        speed = direction * np.diff(estimate[i, 0]) / dt

        speed[~continuous(supported, i)] = np.nan
        inferred = ~continuous(original, i)
        velocity = residuals(speed - actual, inferred)
        if details:
            intervals = pd.DataFrame(
                dict(
                    start_frame=i[:-1] + 1,
                    end_frame=i[1:] + 1,
                    dt_s=dt,
                    truth_mean_m_s=actual,
                    mean_m_s=speed,
                    source=np.where(
                        ~np.isfinite(speed), "unsupported", np.where(inferred, "reconstructed", "observed")
                    ),
                )
            )
    delta, reconstructed = np.concatenate(errors), np.concatenate(fills)
    return (
        dict(
            position=residuals(np.linalg.norm(delta, axis=1), reconstructed),
            x=residuals(delta[:, 0], reconstructed),
            depth=residuals(delta[:, 1], reconstructed),
            speed=velocity, joints=joints,
        ),
        (pd.concat(rows), intervals) if details else None,
    )


class Trajectories:
    """Freeze targets and calibration before inspecting any prediction."""

    def __init__(self, data, times, *, methods=ESTIMATORS):
        self.data, self.times = data, times
        self.methods = tuple(methods)
        self.hip, self.ankle = (data.side + "_" + part for part in ("hip", "ankle"))
        self.dx, self.dy = camera_path(data.boxes)
        self.truth = {}
        for name in LANDMARK_NAMES:
            x, y, _ = joint(data.labels, name)
            known = data.eligible & np.isfinite(x) & np.isfinite(y)
            if not known.any():
                continue
            target = self.metric(data.labels, name)
            if not np.isfinite(target[known]).all():
                raise ValueError(f"Cannot calibrate all {name} labels on {data.name}.")
            target[~known] = np.nan
            self.truth[name] = target
        if self.hip not in self.truth:
            raise ValueError("Need placed hip labels in the eligible interval.")
        self.direction = direction_of_travel(self.truth[self.hip][:, 0])
        if not self.direction:
            raise ValueError("Need at least two labelled hips with a direction of travel.")
        # Keep the ankle in trajectory exports even on clips with only toe labels.
        self.truth.setdefault(self.ankle, np.full_like(self.truth[self.hip], np.nan))

    def metric(self, poses, name):
        x, y, _ = joint(poses, name)
        x, y = x * self.data.size[0] - self.dx, y * self.data.size[1] - self.dy
        cal = self.data.cal
        return np.column_stack((series_world_x(cal, x, y), cal.depth(x, y)))

    def paths(self, poses, visibility, limit):
        """Share the four underlying fits across all ordered X/depth pairs."""
        d = self.data
        report, _, visible, clean = observations(poses, d.boxes, d.eligible, visibility, d.side)
        accepted = clean & visible[self.hip] & visible[self.ankle]
        gap = gaps(self.times[d.eligible], accepted[d.eligible])
        observed = {}
        for name in self.truth:
            points = self.metric(poses, name)
            points[~(clean & visible[name])] = np.nan
            observed[name] = points
        observed[self.hip][:, 0] = filtered(observed[self.hip][:, 0], d.rate)
        peak = frequency(self.times, observed[self.ankle][:, 1] - observed[self.hip][:, 1])
        needed = {axis for method in self.methods for axis in AXES[method]}
        base = {"direct": observed}
        for method in AXIS_METHODS:
            if method not in needed:
                continue
            if method == "lomb" and peak["hz"] is None:
                base[method] = observed  # no spectral evidence, leave all holes unsupported
                continue
            hz = peak["hz"] if method == "lomb" else None
            degree = {"quadratic": 2, "cubic": 3}.get(method)
            base[method] = {k: bridge(self.times, v, clean, limit, hz, degree=degree)
                            for k, v in observed.items()}
        paths = {"direct": observed}
        for method in self.methods:
            x, y = AXES[method]
            paths[method] = (base[x] if x == y else
                             {k: combine(base[x][k], base[y][k]) for k in observed})
        return dict(counts=report, gaps=gap, spectrum=peak), paths

    def evaluate(self, poses, visibility, limit, details=False):
        stats, paths = self.paths(poses, visibility, limit)
        result, tables = {}, {}
        for method, fit in paths.items():
            result[method], tables[method] = compare(
                self.times, self.truth, paths["direct"], fit, self.hip, self.direction, details
            )
        return dict(**stats, estimates=result), tables


def masked_points(trajectories, poses, visibility, limit, lengths):
    """Hide one block at a time before smoothing and spectral fitting. Diagnostic only."""
    _, ref = trajectories.paths(poses, visibility, limit)
    direct = ref["direct"]
    known = {k: np.isfinite(truth).all(axis=1) & np.isfinite(direct[k]).all(axis=1)
             for k, truth in trajectories.truth.items()}
    columns = [k for k in poses if k.endswith(("_x", "_y")) and not k.startswith("box_")]
    rows = []
    for length in lengths:
        for i in np.flatnonzero(np.logical_or.reduce(list(known.values()))):
            start = i - length // 2
            end = start + length
            if start < 0 or end > len(poses) or not trajectories.data.eligible[start:end].all():
                continue
            masked = poses.copy()
            masked.loc[masked.index[start:end], columns] = np.nan
            _, fits = trajectories.paths(masked, visibility, limit)
            for method, path in [("unmasked", direct), *fits.items()]:
                for name, present in known.items():
                    if not present[i]:
                        continue
                    x, y = path[name][i]
                    tx, ty = trajectories.truth[name][i]
                    supported = np.isfinite([x, y]).all()
                    source = ("observed" if method == "unmasked" else
                              "reconstructed" if supported else "unsupported")
                    rows.append((i + 1, name, method, length, start + 1, end, source,
                                 np.hypot(x - tx, y - ty), x, y, tx, ty, x - tx, y - ty))
    return pd.DataFrame(rows, columns=[
        "frame", "landmark", "method", "block_frames", "first_frame", "last_frame", "source",
        "error_m", "x_m", "depth_m", "truth_x_m", "truth_depth_m", "error_x_m", "error_depth_m",
    ])
