"""Measure observed ankle turns and hip travel in the calibrated pool frame."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

from .analysis import camera_path, direction_of_travel
from .calibration import series_world_x
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD


SPAN = ["start_frame", "end_frame", "start_s", "end_s", "duration_s",
        "hip_start_m", "hip_end_m", "hip_forward_m", "mean_hip_speed_m_s",
        "mean_hip_depth_m"]
CHANGES = ["delta_hip_forward_m", "delta_mean_hip_speed_m_s"]
PHASE_COLUMNS = ["phase_id", "cycle_id", "side", "phase", *SPAN,
                 "ankle_excursion_m", "mean_vertical_ankle_speed_m_s",
                 "previous_same_phase_id", *CHANGES]
CYCLE_COLUMNS = ["cycle_id", "side", "downkick_id", "upkick_id", *SPAN, "frequency_hz",
                 "previous_cycle_id", *CHANGES]


def runs(mask):
    """Half-open ranges of uninterrupted observations."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return zip(edges[::2], edges[1::2])


def filtered(values, fps):
    # A short (~80 ms) symmetric local fit. Never smooth across missing observations.
    out = np.full(len(values), np.nan)
    for a, b in runs(np.isfinite(values)):
        window = min(max(3, round(0.08 * fps) | 1), b - a)
        window -= 1 - window % 2
        out[a:b] = savgol_filter(values[a:b], window, 2) if window >= 5 else values[a:b]
    return out


def validate_pose_frames(poses, boxes):
    frames = boxes["frame"].to_numpy()
    if not np.array_equal(frames, np.arange(1, len(frames) + 1)):
        raise ValueError("Tracking must contain frames 1 through the end of the video in order.")
    if not np.array_equal(poses["frame"].to_numpy(), frames):
        raise ValueError("Pose CSV must match the normalized video, with one row per frame, "
                         "including frames with no detections.")
    required = {f"{side}_{joint}_{axis}" for side in ("left", "right")
                for joint in ("hip", "ankle") for axis in ("x", "y", "visibility")}
    if not required.issubset(poses.columns):
        raise ValueError("Pose CSV needs named, full-frame x, y and visibility for hips and ankles.")


def measure_kicks(poses, boxes, calibration, fps, departure, *, guard_s=0.15,
                  prominence_m=0.04, visibility=DEFAULT_VISIBILITY_THRESHOLD,
                  start_frame=1, end_frame=None):
    """Complete phases between two observed turns; no box rhythm or inferred boundaries.

    Up/down means movement towards/away from the surface relative to the same
    hip, regardless of whether the swimmer is on their front or back. A cycle
    is a downkick and the immediately following upkick sharing an actual turn.
    """
    validate_pose_frames(poses, boxes)
    if not calibration.lens or len(calibration.surface) < 2 or not calibration.lines:
        raise ValueError("Phase measurements require a metric ruler, lens and surface rope.")
    if not (np.isfinite(fps) and fps > 0 and np.isfinite(guard_s) and guard_s >= 0
            and np.isfinite(prominence_m) and prominence_m > 0 and 0 <= visibility <= 1):
        raise ValueError("Invalid frame rate, push-off guard, visibility or excursion threshold.")
    frames = boxes.frame.to_numpy()
    end_frame = len(frames) if end_frame is None else end_frame
    if not 1 <= start_frame <= end_frame <= len(frames):
        raise ValueError("The analysis interval must lie inside the video.")
    if departure and "push_off_frame" in departure:
        wall = departure["push_off_frame"]
        if not isinstance(wall, int) or not 1 <= wall <= len(frames):
            raise ValueError("Push-off frame must be a 1-based frame inside the video.")
        start_frame = max(start_frame, wall + max(1, math.ceil(guard_s * fps)))
    elif departure != {"already_swimming": True}:
        raise ValueError("Mark feet leaving the wall, or confirm the clip starts clear of push-off.")
    in_window = (frames >= start_frame) & (frames <= end_frame)
    clean = boxes["found"].fillna(False).to_numpy(bool) & in_window
    for flag in ("merged", "conflict"):
        if flag in boxes:
            clean &= ~boxes[flag].fillna(False).to_numpy(bool)
    width, height = calibration.frame_size
    dx, dy = camera_path(boxes)

    def point(side, joint):
        prefix = f"{side}_{joint}_"
        x, y, vis = (poses[prefix + c].to_numpy(float) for c in ("x", "y", "visibility"))
        ok = clean & (vis >= visibility) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        return np.where(ok, width*x - dx, np.nan), np.where(ok, height*y - dy, np.nan), ok

    points = {s: (point(s, "hip"), point(s, "ankle")) for s in ("left", "right")}
    # A single side for the swim: switching feet mid-phase can invent a reversal.
    def coverage(s):
        hip, ankle = points[s]
        return int((hip[2] & ankle[2]).sum()), int(hip[2].sum())
    side = max(points, key=coverage)
    (hx, hy, hip_ok), (ax, ay, ankle_ok) = points[side]
    hip_x = filtered(series_world_x(calibration, hx, hy), fps)
    hip_depth = calibration.depth(hx, hy)
    ankle_rel = filtered(calibration.depth(ax, ay) - hip_depth, fps)
    direction = direction_of_travel(hip_x)
    hip_speed = np.full(len(frames), np.nan)
    for a, b in runs(np.isfinite(hip_x)):
        if b - a >= 2 and direction:
            hip_speed[a:b] = np.gradient(hip_x[a:b]) * fps * direction
    samples = pd.DataFrame({"frame": frames, "hip_x_m": hip_x, "hip_depth_m": hip_depth,
                            "hip_speed_m_s": hip_speed, "ankle_relative_depth_m": ankle_rel})
    phases, cycles = [], []

    def span(a, b):
        seconds = (b - a) / fps
        travel = float((hip_x[b] - hip_x[a]) * direction) if direction else float("nan")
        return dict(start_frame=int(frames[a]), end_frame=int(frames[b]),
                    start_s=a/fps, end_s=b/fps, duration_s=seconds, hip_start_m=hip_x[a],
                    hip_end_m=hip_x[b], hip_forward_m=travel, mean_hip_speed_m_s=travel/seconds,
                    mean_hip_depth_m=float(np.mean(hip_depth[a:b+1])))

    for lo, hi in runs(np.isfinite(ankle_rel) & np.isfinite(hip_x)):
        signal = ankle_rel[lo:hi]
        deep = find_peaks(signal, prominence=prominence_m)[0]
        shallow = find_peaks(-signal, prominence=prominence_m)[0]
        turns = sorted([(lo+i, "deep") for i in deep] + [(lo+i, "shallow") for i in shallow])
        preceding_down = None
        for (a, first), (b, last) in zip(turns, turns[1:]):
            seconds = (b-a) / fps
            excursion = float(abs(ankle_rel[b] - ankle_rel[a]))
            # Adjacent extrema only. A jitter spike or a long glide is not a phase.
            if first == last or not 0.06 <= seconds <= 1.0 or excursion < prominence_m:
                preceding_down = None
                continue
            name = "down" if last == "deep" else "up"
            row = dict(phase_id=len(phases)+1, cycle_id=None, side=side, phase=name, **span(a, b),
                       ankle_excursion_m=excursion, mean_vertical_ankle_speed_m_s=excursion/seconds)
            phases.append(row)
            if name == "up" and preceding_down is not None:
                previous, start = preceding_down
                cycle_id = len(cycles)+1
                previous["cycle_id"] = row["cycle_id"] = cycle_id
                cycles.append(dict(cycle_id=cycle_id, side=side, downkick_id=previous["phase_id"],
                                   upkick_id=row["phase_id"], **span(start, b), frequency_hz=fps/(b-start)))
            preceding_down = (row, a) if name == "down" else None

    # Compare like with like, only across continuous, accepted observations.
    def changes(current, previous):
        for field in ("hip_forward_m", "mean_hip_speed_m_s"):
            current["delta_" + field] = current[field] - previous[field]

    for previous, middle, current in zip(phases, phases[1:], phases[2:]):
        if (current["phase"] == previous["phase"] and previous["end_frame"] == middle["start_frame"]
                and middle["end_frame"] == current["start_frame"]):
            current["previous_same_phase_id"] = previous["phase_id"]
            changes(current, previous)
    for previous, current in zip(cycles, cycles[1:]):
        if previous["end_frame"] == current["start_frame"]:
            current["previous_cycle_id"] = previous["cycle_id"]
            changes(current, previous)
    phase_table = pd.DataFrame(phases, columns=PHASE_COLUMNS).astype(
        {"cycle_id": "Int64", "previous_same_phase_id": "Int64"})
    cycle_table = pd.DataFrame(cycles, columns=CYCLE_COLUMNS).astype({"previous_cycle_id": "Int64"})
    # Weight by observed time; do not draw a straight line across a pose outage.
    covered = np.isfinite(hip_x[1:]) & np.isfinite(hip_x[:-1])
    mean = np.diff(hip_x)[covered].mean()*fps*direction if covered.any() and direction else None
    summary = dict(side=side, measurement_start_frame=int(start_frame), end_frame=int(end_frame),
                   push_off_guard_s=guard_s, min_excursion_m=prominence_m, visibility=visibility,
                   interval_frames=int(in_window.sum()), hip_frames=int(hip_ok.sum()),
                   hip_and_ankle_frames=int((hip_ok & ankle_ok).sum()),
                   observed_hip_time_s=float(covered.sum()/fps), mean_hip_speed_m_s=mean,
                   mean_hip_depth_m=float(np.nanmean(hip_depth)) if hip_ok.any() else None,
                   observed_cycle_rate_hz=(len(cycles) / cycle_table.duration_s.sum() if cycles else None),
                   upkicks=sum(p["phase"] == "up" for p in phases),
                   downkicks=sum(p["phase"] == "down" for p in phases), complete_cycles=len(cycles))
    return samples, phase_table, cycle_table, summary
