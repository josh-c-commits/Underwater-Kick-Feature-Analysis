"""Observation masks shared by measurement, masking experiments and crop search."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import savgol_filter

from .landmarks import LANDMARK_NAMES


def runs(mask):
    """Half-open ranges of uninterrupted observations."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return zip(edges[::2], edges[1::2])


def validate_pose_frames(poses, boxes):
    frames = boxes["frame"].to_numpy()
    if not np.array_equal(frames, np.arange(1, len(frames) + 1)):
        raise ValueError("Tracking must contain frames 1 through the end of the video in order.")
    if not np.array_equal(poses["frame"].to_numpy(), frames):
        raise ValueError(
            "Pose CSV must match the normalized video, with one row per frame, "
            "including frames with no detections."
        )
    if not any(
        all(f"{side}_hip_{axis}" in poses for axis in ("x", "y", "visibility")) for side in ("left", "right")
    ):
        raise ValueError("Pose CSV needs named, full-frame x, y and visibility for at least one hip.")


def interval(count, fps, departure, guard_s, start_frame=1, end_frame=None):
    end_frame = count if end_frame is None else end_frame
    if not 1 <= start_frame <= end_frame <= count:
        raise ValueError("The analysis interval must lie inside the video.")
    if departure and "push_off_frame" in departure:
        wall = departure["push_off_frame"]
        if type(wall) is not int or not 1 <= wall <= count:
            raise ValueError("Push-off frame must be a 1-based frame inside the video.")
        start_frame = max(start_frame, wall + max(1, math.ceil(guard_s * fps)))
    elif departure != {"already_swimming": True}:
        raise ValueError("Mark feet leaving the wall, or confirm the clip starts clear of push-off.")
    frames = np.arange(1, count + 1)
    return (frames >= start_frame) & (frames <= end_frame), start_frame, end_frame


def clean_track(boxes):
    clean = boxes.found.fillna(False).to_numpy(bool, copy=True)
    for flag in ("merged", "conflict"):
        if flag in boxes:
            clean &= ~boxes[flag].fillna(False).to_numpy(bool)
    return clean


def joint(poses, name):
    return tuple(
        poses[key].to_numpy(float) if key in poses else np.full(len(poses), np.nan)
        for key in (name + "_x", name + "_y", name + "_visibility")
    )


def observations(poses, boxes, eligible, visibility, side=None):
    """Count accepted poses before visibility, pairs before AND after track checks."""
    validate_pose_frames(poses, boxes)
    clean = clean_track(boxes) & eligible
    detected = np.zeros(len(poses), bool)
    visible = {}
    for name in LANDMARK_NAMES:
        x, y, v = joint(poses, name)
        detected |= np.isfinite(x) & np.isfinite(y)
        visible[name] = (
            eligible & (v >= visibility) & np.isfinite(v) & (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
        )

    def rank(s):
        hip = visible[s + "_hip"] & clean
        return (hip & visible[s + "_ankle"]).sum(), hip.sum()

    if side is None:
        side = max(("left", "right"), key=rank)
    if side not in ("left", "right"):
        raise ValueError("Side must be left or right.")
    pair = visible[side + "_hip"] & visible[side + "_ankle"]
    report = dict(
        side=side,
        interval_frames=int(eligible.sum()),
        visibility=visibility,
        pose_frames=int((eligible & detected).sum()),
        joint_frames={k: int(v.sum()) for k, v in visible.items()},
        observed_pair_frames=int(pair.sum()),
        hip_frames=int((clean & visible[side + "_hip"]).sum()),
        hip_and_ankle_frames=int((clean & pair).sum()),
    )
    return report, detected, visible, clean


def possible_swaps(poses, visible, clean, size):
    """Flag when exchanging left and right would reduce squared step length.

    This is a diagnostic, since real feet can cross. It never relabels joints.
    """
    differences = []
    ok = clean.copy()
    for part in ("hip", "ankle"):
        left, right = "left_" + part, "right_" + part
        ok &= visible[left] & visible[right]
        difference = np.column_stack(joint(poses, left)[:2]) - np.column_stack(joint(poses, right)[:2])
        differences.append(difference * size)
    d = np.column_stack(differences)
    comparable = ok[:-1] & ok[1:]
    # Swap cost minus direct cost = 2 * dot(previous separation, current separation).
    return np.r_[False, comparable & (np.sum(d[:-1] * d[1:], axis=1) < 0)], int(comparable.sum())


def window_size(n, fps, seconds):
    width = min(max(3, round(seconds * fps) | 1), n)
    width -= 1 - width % 2
    return width if width >= 5 else 1


def filtered(values, fps, seconds=0.08):
    """Existing symmetric quadratic fit, independently within each observed run."""
    out = np.full(len(values), np.nan)
    for a, b in runs(np.isfinite(values)):
        w = window_size(b - a, fps, seconds)
        out[a:b] = savgol_filter(values[a:b], w, 2) if w > 1 else values[a:b]
    return out


def speed_trace(x, fps, direction, seconds):
    """Union of the raw position windows used on either side of each difference."""
    speed = np.full(len(x), np.nan)
    quality = np.full(len(x), "unavailable", dtype=object)
    first, last = speed.copy(), speed.copy()
    for a, b in runs(np.isfinite(x)):
        if b - a < 2 or not direction:
            continue
        speed[a:b] = np.gradient(x[a:b]) * fps * direction
        w = window_size(b - a, fps, seconds)
        i = np.arange(a, b)
        first[a:b] = np.clip(i - 1 - w // 2, a, b - w) + 1
        last[a:b] = np.clip(i + 1 - w // 2, a, b - w) + w
        quality[a:b] = np.where((i - a > w // 2) & (b - 1 - i > w // 2), "centered", "edge")
        if w < window_size(len(x), fps, seconds):
            quality[a:b] = "short_run"
    return speed, quality, first, last
