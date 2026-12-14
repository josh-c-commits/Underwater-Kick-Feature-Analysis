"""Offline review coordinates for the hip and ankle. Never inputs to kick or speed scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import camera_path
from .calibration import series_world_x
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD
from .observations import joint, observations, runs
from .reconstruction import bridge
from .rts import backward

# Experimental pixel-domain review settings. The ankle needs more freedom during a kick.
# (measurement SD in body lengths, horizontal and vertical acceleration noise intensities)
NOISE = {"hip": (.010, 1.4, 2.2), "ankle": (.015, 4., 9.)}
LIMIT_S = .25


def _axis(t, z, sigma, acceleration, initial_speed):
    """Constant-velocity model with integrated white acceleration and irregular times."""
    state = np.array([z[0], 0.])
    cov = np.diag([sigma**2, initial_speed**2])
    filtered, predicted = [(state, cov)], []
    for dt, value in zip(np.diff(t), z[1:]):
        f = np.array([[1., dt], [0., 1.]])
        q = acceleration**2 * np.array([[dt**3/3., dt**2/2.], [dt**2/2., dt]])
        state = f @ state
        cov = f @ cov @ f.T + q
        predicted.append((f, state, cov))
        if np.isfinite(value):
            gain = cov[:, 0] / (cov[0, 0] + sigma**2)
            state = state + gain * (value - state[0])
            a = np.eye(2) - np.outer(gain, [1., 0.])
            cov = a @ cov @ a.T + sigma**2 * np.outer(gain, gain)
        filtered.append((state, cov))
    means, _ = backward(filtered, predicted)
    return means[:, 0]


def estimate(times, xy, clean, part, *, rts=False, scale=None, limit=LIMIT_S):
    """Keep direct observations by default. Only estimate bounded, clean, short gaps."""
    times = np.asarray(times, float)
    xy = np.asarray(xy, float)
    clean = np.asarray(clean, bool)
    if (times.ndim != 1 or xy.shape != (len(times), 2) or clean.shape != times.shape
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not 0 < limit < np.inf):
        raise ValueError("Expected aligned joint coordinates and strictly increasing timestamps.")
    seen = clean & np.isfinite(xy).all(axis=1)
    measured = np.where(seen[:, None], xy, np.nan)
    # The same support rule applies in both modes. The RTS pass sees only original data.
    result = bridge(times, measured, clean, limit)
    supported = np.isfinite(result).all(axis=1)
    source = np.where(seen, "observed", np.where(supported, "linear", "unsupported"))
    if rts:
        if scale is None or not 0 < scale < np.inf:
            raise ValueError("Joint smoothing needs a finite positive reference scale.")
        noise, *accel = NOISE[part]
        for start, stop in runs(supported):
            # A discontinuity in presentation time also ends a smoothing run.
            cuts = np.flatnonzero(np.diff(times[start:stop]) > limit) + start + 1
            edges = [start, *cuts, stop]
            for a, b in zip(edges, edges[1:]):
                if b-a < 2:
                    continue
                for j, q in enumerate(accel):
                    result[a:b, j] = _axis(times[a:b], measured[a:b, j], scale*noise, scale*q, 2*scale)
                source[a:b] = np.where(seen[a:b], "smoothed", "rts_gap")
    return result, source


def trajectories(poses, boxes, size, times, *, side=None, eligible=None, calibration=None,
                 visibility=DEFAULT_VISIBILITY_THRESHOLD, rts=False):
    """One row per frame. Estimate in stabilized pixels, then restore camera motion for display."""
    if eligible is None:
        eligible = np.ones(len(boxes), bool)
    counts, _, visible, clean = observations(poses, boxes, eligible, visibility, side)
    side = counts["side"]
    camera = np.column_stack(camera_path(boxes))
    scale = None
    if rts:
        widths = boxes.box_w.to_numpy(float) if "box_w" in boxes else np.full(len(boxes), np.nan)
        widths = widths[clean & np.isfinite(widths) & (widths > 0)]
        scale = float(np.median(widths)) if widths.size else .1 * size[0]
    table = pd.DataFrame(dict(frame=boxes.frame.to_numpy(), time_s=times, side=side,
                              eligible=eligible, track_usable=clean, rts=rts))
    for part in ("hip", "ankle"):
        key = side + "_" + part
        px = np.column_stack(joint(poses, key)[:2]) * size
        observed = visible[key] & clean
        samples = np.where(observed[:, None], px - camera, np.nan)
        corrected, source = estimate(times, samples, clean, part, rts=rts, scale=scale)
        display = corrected + camera
        outside = ((display < 0) | (display >= size)).any(axis=1)
        display[outside] = corrected[outside] = np.nan
        source[outside] = "unsupported"
        table[part+"_observed"] = observed
        table[part+"_source"] = source
        table[part+"_x_px"], table[part+"_y_px"] = display.T
        if calibration is not None:
            table[part+"_x_m"] = series_world_x(calibration, *corrected.T)
            table[part+"_depth_m"] = calibration.depth(*corrected.T)
    return table
