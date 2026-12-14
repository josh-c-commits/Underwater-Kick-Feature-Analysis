"""Retrospective hip speed and ankle turns in the calibrated pool frame."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .analysis import camera_path, direction_of_travel
from .calibration import series_world_x
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD
from .observations import (
    filtered,
    interval,
    joint,
    observations,
    possible_swaps,
    runs,
    speed_trace,
)
from .observations import validate_pose_frames as validate_pose_frames

SPAN = [
    "start_frame",
    "end_frame",
    "start_s",
    "end_s",
    "duration_s",
    "hip_start_m",
    "hip_end_m",
    "hip_forward_m",
    "mean_hip_speed_m_s",
    "mean_hip_depth_m",
    "entry_hip_depth_m",
    "exit_hip_depth_m",
    "entry_hip_speed_m_s",
    "exit_hip_speed_m_s",
    "delta_v_m_s",
    "entry_speed_quality",
    "exit_speed_quality",
    "entry_window_start_frame",
    "entry_window_end_frame",
    "exit_window_start_frame",
    "exit_window_end_frame",
    "start_source",
    "end_source",
    "phase_definition",
    "bridged_frames",
]
CHANGES = ["delta_hip_forward_m", "delta_mean_hip_speed_m_s"]
PHASE_COLUMNS = [
    "phase_id",
    "cycle_id",
    "side",
    "phase",
    *SPAN,
    "ankle_excursion_m",
    "mean_vertical_ankle_speed_m_s",
    "previous_same_phase_id",
    *CHANGES,
]
LAG_COLUMNS = [
    "lag_status",
    "lag_reversal",
    "hip_turn_frame",
    "ankle_turn_frame",
    "hip_turn_s",
    "ankle_turn_s",
    "hip_ankle_lag_s",
    "hip_ankle_lag_fraction",
]
CYCLE_COLUMNS = [
    "cycle_id",
    "side",
    "downkick_id",
    "upkick_id",
    *SPAN,
    "frequency_hz",
    "deep_frame",
    "deep_s",
    "deep_source",
    "kick_size_m",
    "height_m",
    "kick_size_height_ratio",
    *LAG_COLUMNS,
    "previous_cycle_id",
    *CHANGES,
]
DEFINITION = "ankle_depth_minus_hip_depth (down increases away from surface)"


def wave_lag(hip, ankle, a, b, fps, prominence):
    """Match the deep turn in absolute depths, independently of relative turns.

    Remove the secant from each signal over the same full cycle. A trough at
    the cycle seam is hard to assign uniquely, so use interior maxima only.
    """
    turns = []
    for depth in (hip, ankle):
        y = depth[a : b + 1]
        if not np.isfinite(y).all():
            return dict(lag_status="missing_depth")
        y = y - np.linspace(y[0], y[-1], len(y))
        peaks, props = find_peaks(y, prominence=prominence, plateau_size=True)
        if len(peaks) != 1 or props["plateau_sizes"][0] != 1:
            return dict(lag_status="ambiguous" if len(peaks) else "no_supported_turn")
        turns.append(int(a + peaks[0]))
    h, k = turns
    if 2 * abs(k - h) >= b - a:
        return dict(lag_status="ambiguous")
    return dict(
        lag_status="matched",
        lag_reversal="deep",
        hip_turn_frame=h + 1,
        ankle_turn_frame=k + 1,
        hip_turn_s=h / fps,
        ankle_turn_s=k / fps,
        hip_ankle_lag_s=(k - h) / fps,
        hip_ankle_lag_fraction=(k - h) / (b - a),
    )


def auto_turns(relative, prominence):
    turns = {}
    for lo, hi in runs(np.isfinite(relative)):
        for kind, sign in (("deep", 1), ("shallow", -1)):
            peaks = find_peaks(sign * relative[lo:hi], prominence=prominence)[0]
            turns.update({int(lo + i): kind for i in peaks})
    return turns


def resolve_turns(automatic, marks, side, eligible, relative):
    """An edit explicitly names the original. Keep the automatic evidence intact."""
    turns = {i: (kind, "observed") for i, kind in automatic.items()}
    used, replaced = set(), set()
    for mark in marks:
        frame = mark["frame"]
        original = mark.get("replaces_frame", frame)
        if (
            mark.get("side") != side
            or mark["kind"] not in ("deep", "shallow")
            or any(type(f) is not int or not 1 <= f <= len(eligible) for f in (frame, original))
            or frame in used
            or original in replaced
        ):
            raise ValueError("Check duplicate, invalid or wrong-side manual turns.")
        used.add(frame)
        replaced.add(original)
        if eligible[frame - 1]:
            turns.pop(original - 1, None)
    for mark in marks:
        i = mark["frame"] - 1
        if eligible[i]:
            turns[i] = (mark["kind"], "manual")
    # A manually placed turn and a same-kind extremum on the same sweep
    # are one event. No arbitrary "within N frames" timing tolerance.
    ordered = sorted(turns)
    for a, b in zip(ordered, ordered[1:]):
        if a not in turns or b not in turns or turns[a][0] != turns[b][0]:
            continue
        if np.isfinite(relative[a + 1 : b]).all() and turns[a][1] != turns[b][1]:
            turns.pop(a if turns[a][1] == "observed" else b)
    return turns


def measure_kicks(
    poses,
    boxes,
    calibration,
    fps,
    departure,
    *,
    guard_s=0.15,
    prominence_m=0.04,
    visibility=DEFAULT_VISIBILITY_THRESHOLD,
    start_frame=1,
    end_frame=None,
    height_m=None,
    side=None,
    smoothing_s=0.08,
    marks=(),
    bridge=None,
):
    """A manual time can bound a sweep. It never creates a coordinate or speed."""
    if not calibration.lens or len(calibration.surface) < 2 or not calibration.lines:
        raise ValueError("Phase measurements require a metric ruler, lens and surface rope.")
    if not (
        np.isfinite(fps)
        and fps > 0
        and np.isfinite(guard_s)
        and guard_s >= 0
        and np.isfinite(prominence_m)
        and prominence_m > 0
        and 0 <= visibility <= 1
        and np.isfinite(smoothing_s)
        and smoothing_s >= 0
    ):
        raise ValueError("Invalid frame rate, push-off guard, visibility, filter or excursion threshold.")
    if height_m is not None and not (np.isfinite(height_m) and height_m > 0):
        raise ValueError("Standing height must be positive and in metres.")
    frames = boxes.frame.to_numpy()
    eligible, start_frame, end_frame = interval(len(frames), fps, departure, guard_s, start_frame, end_frame)
    report, detected, visible, clean = observations(poses, boxes, eligible, visibility, side)
    side = report["side"]
    width, height = calibration.frame_size
    dx, dy = camera_path(boxes)

    def point(name):
        name = side + "_" + name
        x, y, v = joint(poses, name)
        ok = clean & visible[name]
        return np.where(ok, width * x - dx, np.nan), np.where(ok, height * y - dy, np.nan), v

    hx, hy, hv = point("hip")
    ax, ay, av = point("ankle")
    raw_x = series_world_x(calibration, hx, hy)
    hip_x = filtered(raw_x, fps, smoothing_s)
    hip_depth = calibration.depth(hx, hy)
    ankle_depth = calibration.depth(ax, ay)
    raw_rel = ankle_depth - hip_depth
    observed = np.isfinite(raw_rel)
    # Bridges are evaluation-only. No interpolated hip speed, endpoint or lag.
    signal = raw_rel.copy()
    if bridge:
        signal = bridge(signal, clean, np.minimum(hv, av), fps)
    bridged = np.isfinite(signal) & ~observed
    relative = filtered(signal, fps, smoothing_s)
    direction = direction_of_travel(hip_x)
    speed, quality, first, last = speed_trace(hip_x, fps, direction, smoothing_s)
    automatic = auto_turns(relative, prominence_m)
    turns = resolve_turns(automatic, marks, side, clean, relative)
    # Missing interior frames break a phase. A marked endpoint inside a
    # dropout is timing evidence only, never a license to span an outage.
    turns = {i: t for i, t in turns.items() if clean[i] and not bridged[i]}
    swaps, comparable = possible_swaps(poses, visible, clean, calibration.frame_size)
    lower, upper = calibration.world_range()
    uncertain_camera = np.zeros(len(frames), bool)
    if {"cam_dx", "cam_dy"} <= set(boxes):
        uncertain_camera = ~np.isfinite(boxes[["cam_dx", "cam_dy"]].to_numpy(float)).all(axis=1)
    samples = pd.DataFrame(
        dict(
            frame=frames,
            elapsed_s=(frames - 1) / fps,
            side=side,
            eligible=eligible,
            track_usable=clean,
            pose_detected=detected,
            hip_visible=visible[side + "_hip"],
            ankle_visible=visible[side + "_ankle"],
            hip_observed=np.isfinite(raw_x),
            pair_observed=observed,
            ankle_relative_bridged=bridged,
            possible_side_swap=swaps,
            camera_offset_filled=uncertain_camera,
            hip_outside_ruler=(raw_x < lower) | (raw_x > upper),
            at_or_above_surface=(hip_depth <= 0) | (ankle_depth <= 0),
            hip_x_raw_m=raw_x,
            hip_x_m=hip_x,
            hip_depth_m=hip_depth,
            hip_speed_m_s=speed,
            speed_quality=quality,
            speed_window_start_frame=first,
            speed_window_end_frame=last,
            ankle_depth_m=ankle_depth,
            ankle_relative_raw_m=raw_rel,
            ankle_relative_depth_m=relative,
            automatic_turn=[automatic.get(i) for i in range(len(frames))],
            turn=[turns[i][0] if i in turns else None for i in range(len(frames))],
            turn_source=[turns[i][1] if i in turns else None for i in range(len(frames))],
        )
    )
    phases, cycles = [], []

    def span(a, b):
        seconds = (b - a) / fps
        travel = (hip_x[b] - hip_x[a]) * direction if direction else np.nan
        return dict(
            start_frame=a + 1,
            end_frame=b + 1,
            start_s=a / fps,
            end_s=b / fps,
            duration_s=seconds,
            hip_start_m=hip_x[a],
            hip_end_m=hip_x[b],
            hip_forward_m=travel,
            mean_hip_speed_m_s=travel / seconds,
            mean_hip_depth_m=np.mean(hip_depth[a : b + 1]),
            entry_hip_depth_m=hip_depth[a],
            exit_hip_depth_m=hip_depth[b],
            entry_hip_speed_m_s=speed[a],
            exit_hip_speed_m_s=speed[b],
            delta_v_m_s=speed[b] - speed[a],
            entry_speed_quality=quality[a],
            exit_speed_quality=quality[b],
            entry_window_start_frame=first[a],
            entry_window_end_frame=last[a],
            exit_window_start_frame=first[b],
            exit_window_end_frame=last[b],
            start_source=turns[a][1],
            end_source=turns[b][1],
            phase_definition=DEFINITION,
            bridged_frames=int(bridged[a : b + 1].sum()),
        )

    ordered = sorted(turns)
    for a, b in zip(ordered, ordered[1:]):
        seconds = (b - a) / fps
        if (
            turns[a][0] == turns[b][0]
            or not 0.06 <= seconds <= 1.0
            or not np.isfinite(relative[a + 1 : b]).all()
        ):
            continue
        name = "down" if turns[b][0] == "deep" else "up"
        excursion = (relative[b] - relative[a]) * (1 if name == "down" else -1)
        # A missing coordinate at a reviewed time supports duration only.
        if np.isfinite(excursion) and excursion < prominence_m:
            continue
        row = dict(
            phase_id=len(phases) + 1,
            cycle_id=None,
            side=side,
            phase=name,
            **span(a, b),
            ankle_excursion_m=excursion,
            mean_vertical_ankle_speed_m_s=excursion / seconds,
        )
        phases.append(row)
        if name != "up" or len(phases) < 2:
            continue
        previous = phases[-2]
        if previous["phase"] != "down" or previous["end_frame"] != a + 1:
            continue
        start = previous["start_frame"] - 1
        cycle_id = len(cycles) + 1
        previous["cycle_id"] = row["cycle_id"] = cycle_id
        size = np.ptp(relative[start : b + 1]) if observed[start : b + 1].all() else np.nan
        lag = wave_lag(hip_depth, ankle_depth, start, b, fps, prominence_m)
        cycles.append(
            dict(
                cycle_id=cycle_id,
                side=side,
                downkick_id=previous["phase_id"],
                upkick_id=row["phase_id"],
                **span(start, b),
                frequency_hz=fps / (b - start),
                deep_frame=a + 1,
                deep_s=a / fps,
                deep_source=turns[a][1],
                kick_size_m=size,
                height_m=height_m,
                kick_size_height_ratio=size / height_m if height_m else None,
                **lag,
            )
        )

    # Delta between events retains its original meaning and requires continuity.
    def changes(current, previous):
        for field in ("hip_forward_m", "mean_hip_speed_m_s"):
            current["delta_" + field] = current[field] - previous[field]

    for previous, middle, current in zip(phases, phases[1:], phases[2:]):
        if (
            current["phase"] == previous["phase"]
            and previous["end_frame"] == middle["start_frame"]
            and middle["end_frame"] == current["start_frame"]
            and observed[previous["start_frame"] - 1 : current["end_frame"]].all()
        ):
            current["previous_same_phase_id"] = previous["phase_id"]
            changes(current, previous)
    for previous, current in zip(cycles, cycles[1:]):
        if (
            previous["end_frame"] == current["start_frame"]
            and observed[previous["start_frame"] - 1 : current["end_frame"]].all()
        ):
            current["previous_cycle_id"] = previous["cycle_id"]
            changes(current, previous)
    phase_table = pd.DataFrame(phases, columns=PHASE_COLUMNS).astype(
        {"cycle_id": "Int64", "previous_same_phase_id": "Int64"}
    )
    cycle_table = pd.DataFrame(cycles, columns=CYCLE_COLUMNS).astype({"previous_cycle_id": "Int64"})
    # A shared reversal starts the next interval. Export the terminal boundary
    # separately in the event table rather than double-counting a sample.
    for table, key in ((phases, "phase_id"), (cycles, "cycle_id")):
        ids = np.full(len(frames), np.nan)
        for event in table:
            ids[event["start_frame"] - 1 : event["end_frame"] - 1] = event[key]
        samples[key] = pd.array(ids, dtype="Int64")
    covered = np.isfinite(hip_x[1:]) & np.isfinite(hip_x[:-1])
    mean = np.diff(hip_x)[covered].mean() * fps * direction if covered.any() and direction else None
    report.update(
        measurement_start_frame=int(start_frame),
        end_frame=int(end_frame),
        push_off_guard_s=guard_s,
        min_excursion_m=prominence_m,
        height_m=height_m,
        possible_side_swap_steps=int(swaps.sum()),
        comparable_side_steps=comparable,
        smoothing_s=smoothing_s,
        direction=direction,
        phase_definition=DEFINITION,
        speed_method="retrospective quadratic smoothing then local finite differences",
        speed_frames=int(np.isfinite(speed).sum()),
        centered_speed_frames=int((quality == "centered").sum()),
        observed_hip_time_s=float(covered.sum() / fps),
        mean_hip_speed_m_s=mean,
        mean_hip_depth_m=float(np.nanmean(hip_depth)) if np.isfinite(hip_depth).any() else None,
        observed_cycle_rate_hz=(len(cycles) / cycle_table.duration_s.sum() if cycles else None),
        upkicks=sum(p["phase"] == "up" for p in phases),
        downkicks=sum(p["phase"] == "down" for p in phases),
        complete_cycles=len(cycles),
        manual_turns=list(marks),
        bridged_frames=int(bridged.sum()),
        lag_method="experimental deep maxima of cycle-secant detrended absolute hip and ankle depths",
        matched_lags=int(cycle_table.hip_ankle_lag_s.count()),
        review_gaps=[
            dict(
                first_frame=int(a + 1),
                last_frame=int(b),
                track_clean=bool(clean[a:b].all()),
                marked=any(i in turns for i in range(a, b)),
            )
            for a, b in runs(eligible & ~observed)
            if a and b < len(frames) and observed[a - 1] and observed[b]
        ],
    )
    return samples, phase_table, cycle_table, report
