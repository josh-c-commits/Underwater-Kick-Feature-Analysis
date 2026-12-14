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


def bridge(times, xy, clean, limit, hz=None):
    """Fill bounded holes from original flanks only. Never cross a bad track or extrapolate."""
    out = xy.copy()
    observed = np.isfinite(xy).all(axis=1)
    for start, stop in runs(clean):
        for i, j in runs(~observed[start:stop]):
            a, b = start + i - 1, start + j
            if a < start or b >= stop or times[b] - times[a] > limit:
                continue
            u = (times[a : b + 1] - times[a])[:, None] / (times[b] - times[a])
            trend = xy[a] * (1 - u) + xy[b] * u
            if hz is not None:
                # Fit a local trend and one harmonic. Interpolate the endpoint
                # residuals so the curve meets both measured flanks exactly.
                lo = max(start, np.searchsorted(times, times[a] - 1 / hz))
                hi = min(stop, np.searchsorted(times, times[b] + 1 / hz, side="right"))
                support = observed[lo:hi]
                if support.sum() < 8 or support[: a - lo + 1].sum() < 2 or support[b - lo :].sum() < 2:
                    continue
                t = times[lo:hi] - times[a]
                phase = 2 * np.pi * hz * t
                design = np.column_stack((np.ones_like(t), t, np.sin(phase), np.cos(phase)))
                coeff, _, rank, singular = np.linalg.lstsq(design[support], xy[lo:hi][support], rcond=None)
                if rank < 4 or singular[-1] < 1e-5 * singular[0]:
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
        diff = np.linalg.norm(estimate[i] - target[i], axis=1)
        errors.append(diff)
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
    return (
        dict(
            position=residuals(np.concatenate(errors), np.concatenate(fills)), speed=velocity, joints=joints
        ),
        (pd.concat(rows), intervals) if details else None,
    )


class Trajectories:
    """Freeze targets and calibration before inspecting any prediction."""

    def __init__(self, data, times):
        self.data, self.times = data, times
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

    def evaluate(self, poses, visibility, limit, details=False):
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
        result, tables = {}, {}
        for method in ESTIMATORS:
            fit = observed
            if method == "linear" or (method == "lomb" and peak["hz"] is not None):
                hz = peak["hz"] if method == "lomb" else None
                fit = {k: bridge(self.times, v, clean, limit, hz) for k, v in observed.items()}
            result[method], tables[method] = compare(
                self.times, self.truth, observed, fit, self.hip, self.direction, details
            )
        return dict(counts=report, gaps=gap, spectrum=peak, estimates=result), tables


def masked_points(trajectories, poses, visibility, limit, lengths):
    """Hide one block at a time before smoothing and spectral fitting. Diagnostic only."""
    _, ref = trajectories.evaluate(poses, visibility, limit, details=True)
    direct = ref["direct"][0]
    known = direct[(direct.source == "observed") & direct.truth_x_m.notna()]
    rows = []
    for length in lengths:
        for frame, points in known.groupby("frame"):
            start = frame - 1 - length // 2
            end = start + length
            if start < 0 or end > len(poses) or not trajectories.data.eligible[start:end].all():
                continue
            masked = poses.copy()
            columns = [key for key in poses if key.endswith(("_x", "_y")) and not key.startswith("box_")]
            masked.loc[masked.index[start:end], columns] = np.nan
            _, fits = trajectories.evaluate(masked, visibility, limit, details=True)
            for name, tables in [("unmasked", ref["direct"]), *fits.items()]:
                path = tables[0]
                for row in path[(path.frame == frame) & path.landmark.isin(points.landmark)].itertuples():
                    rows.append(
                        dict(
                            frame=frame,
                            landmark=row.landmark,
                            method=name,
                            block_frames=length,
                            first_frame=start + 1,
                            last_frame=end,
                            source=row.source,
                            error_m=np.hypot(row.x_m - row.truth_x_m, row.depth_m - row.truth_depth_m),
                        )
                    )
    return pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "method",
            "block_frames",
            "first_frame",
            "last_frame",
            "source",
            "error_m",
        ],
    )
