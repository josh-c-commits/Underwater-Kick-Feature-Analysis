"""Retrospective crop experiment. No labels, calibration or measured samples enter the guide."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .export import camera_track, swimmer_path
from .observations import clean_track, joint
from .pose_tuning import Clip
from .tracking import fixed_box

# Provisional relative speeds in local reach lengths per second (horizontal, vertical).
# The reference is the shoulder/hip midpoint. Both torso ends must agree.
PARTS = ("shoulder", "hip", "wrist", "knee", "ankle", "foot_index")
RATES = np.array([(0.8, 1.2), (0.8, 1.2), (1.8, 2.5), (1.4, 2.8), (2.0, 4.5), (2.3, 5.0)])
SEGMENTS = ((0, 1), (0, 2), (1, 3), (3, 4), (4, 5))
CHECKS = ("reach", "motion", "anatomy", "all")


def motion_ok(points, visible, times, reach):
    """Compare each joint with its last plausible torso-relative position, without probation."""
    relative = points - points[:, :2].mean(axis=1, keepdims=True)
    ok = visible.copy()
    last = np.full(len(PARTS), -1)
    for i, t in enumerate(times):
        if not visible[i, :2].all():
            ok[i] = False
            continue
        dt = t - times[last]
        recent = (last >= 0) & (dt <= 0.15)
        distance = abs(relative[i] - relative[last, np.arange(len(PARTS))])
        limit = reach[i] * (0.01 + dt[:, None] * RATES)
        ok[i] &= ~recent | (distance <= limit).all(axis=1)
        if not ok[i, :2].all():
            ok[i] = False
        last[ok[i]] = i
    return ok


def local_span(boxes, clean, times, width):
    """Upper-quartile silhouette span in a centred 1.2 s window, excluding clipped tracks."""
    span = (boxes.edge_right - boxes.edge_left).to_numpy(float)
    good = clean & (boxes.box_x > 0) & (boxes.box_x + boxes.box_w < width) & (span > 0)
    s = pd.Series(np.where(good, span, np.nan), index=pd.to_timedelta(times, unit="s"))
    return s.rolling("1200ms", center=True, min_periods=5).quantile(0.75).to_numpy()


def guide(boxes, poses, raw, size, turn, checks="all"):
    """Bound the next search using an immutable baseline pass. Learn scale within each video."""
    if checks not in CHECKS:
        raise ValueError(f"Unknown crop checks: {checks}")
    n = len(boxes)
    times, crops = raw["time_s"], raw["crop"]
    clean = clean_track(boxes)
    span = local_span(boxes, clean, times, size[0])
    ready = clean & np.isfinite(span) & (raw["presence"] >= 0.3)
    direction = 1 if turn == "cw" else -1  # increasing from hands toward feet

    def pilot(side):
        xyz = np.stack([np.column_stack(joint(poses, side + "_" + p)) for p in PARTS], axis=1)
        points = xyz[:, :, :2] * size
        offset = points - crops[:, None, :2]
        inside = ((offset >= 0) & (offset < crops[:, None, 2:])).all(axis=2)
        visible = inside & (xyz[:, :, 2] >= 0.5) & ready[:, None]
        return points, visible

    # Pick an anchor side from the network alone. The fixed measurement side is independent.
    sides = {side: pilot(side) for side in ("left", "right")}
    side = max(sides, key=lambda s: int(sides[s][1].all(axis=1).sum()))
    xy, visible = sides[side]
    u = direction * xy[:, :, 0]
    shoulder, hip, wrist, knee, ankle, toe = u.T
    length = toe - wrist
    complete = (
        visible.all(axis=1) & (raw["presence"] >= 0.6)
        & (wrist < shoulder) & (shoulder < hip) & (hip < knee) & (knee < ankle)
        & (length > 0.65 * span) & (length < 1.35 * span)
        & (xy[:, :, 0].min(axis=1) > crops[:, 0] + 0.02 * span)
        & (xy[:, :, 0].max(axis=1) < crops[:, 0] + crops[:, 2] - 0.02 * span)
    )
    result = pd.DataFrame(dict(frame=np.arange(1, n + 1), side=side, reference=complete,
                               span_px=span, anchor="track", left=np.nan, right=np.nan,
                               top=np.nan, bottom=np.nan, video_edge=False))
    if complete.sum() < 8:
        return result

    # A high, robust reach estimate allows for flexion and narrow silhouettes at the feet.
    reach = span * np.quantile(length[complete] / span[complete], 0.85)
    result["reach_px"] = reach
    motion = motion_ok(xy, visible, times, reach)
    anatomy = visible.copy()
    for a, b in SEGMENTS:
        segment = np.linalg.norm(xy[:, a] - xy[:, b], axis=1) / reach
        typical = np.median(segment[complete])
        anatomy[:, b] &= (segment >= typical * 0.55) & (segment <= typical * 1.55)
    anatomy[:, 1] &= hip > shoulder
    anatomy[:, 2] &= wrist < shoulder
    anatomy[:, 3] &= knee > hip
    anatomy[:, 4] &= ankle > hip
    # Reject a suspicious increase or collapse even if the segment errors were individually small.
    inconsistent = visible[:, 2] & visible[:, 5] & ((length < 0.6 * reach) | (length > 1.3 * reach))
    anatomy[inconsistent, 2] = anatomy[inconsistent, 5] = False
    valid = visible.copy()
    if checks in ("motion", "all"):
        valid &= motion
    if checks in ("anatomy", "all"):
        valid &= anatomy
    valid[:, 4] &= valid[:, 3]
    valid[:, 5] &= valid[:, 4]
    valid &= valid[:, :2].all(axis=1)[:, None]
    for j, name in enumerate(PARTS):
        result[name + "_motion_flag"] = visible[:, j] & ~motion[:, j]
        result[name + "_anatomy_flag"] = visible[:, j] & ~anatomy[:, j]
        result[name + "_used"] = valid[:, j]

    # Restrict horizontal placement first. Fill the missing end from reach only for cropping.
    torso = (shoulder + hip) / 2
    fraction = np.median((torso - wrist)[complete] / length[complete])
    hand, foot = valid[:, 2], valid[:, 5]
    low = np.where(hand, wrist, np.where(foot, toe - reach, torso - fraction * reach))
    high = np.where(foot, toe, low + reach)
    margin = 0.05 * reach
    left, right = (low, high) if direction > 0 else (-high, -low)
    active = valid[:, 0] & (high > low)
    result["anchor"] = np.select(
        [hand & foot, hand, foot, active], ["both", "wrist", "toe", "torso"], default="track"
    )
    result["video_edge"] = active & ((left < 0) | (right >= size[0]))
    result["left"] = np.where(active, left - margin, np.nan)
    result["right"] = np.where(active, right + margin, np.nan)
    result["top"] = np.where(active, np.where(valid, xy[:, :, 1], np.inf).min(axis=1) - margin, np.nan)
    result["bottom"] = np.where(active, np.where(valid, xy[:, :, 1], -np.inf).max(axis=1) + margin, np.nan)
    # A brief weak pilot should not snap the window back onto a partial silhouette.
    # Carry only the search bounds, following the existing track, never a joint.
    if len(times) > 1:
        fps = 1 / np.median(np.diff(times))
        cx, cy = camera_track(swimmer_path(boxes, fps), fps)
        last = None
        for i in range(n):
            if not clean[i]:
                last = None
            elif active[i]:
                last = i
            elif last is not None and times[i] - times[last] <= 0.15:
                for key, centre in (("left", cx), ("right", cx), ("top", cy), ("bottom", cy)):
                    result.at[i, key] = result.at[last, key] + centre[i] - centre[last]
                result.at[i, "anchor"] = "carried"
                result.at[i, "video_edge"] = (
                    result.at[i, "left"] + margin[last] < 0
                    or result.at[i, "right"] - margin[last] >= size[0]
                )
    return result


def contain(box, limits, size):
    """Shift first, growing a square only by the unavoidable amount. Keep off-video intent."""
    x, y, w, h = box
    left, right, top, bottom = limits
    if not np.isfinite(limits).all():
        return box
    side = min(*size, max(w, h, int(np.ceil(right) - np.floor(left)), int(np.ceil(bottom) - np.floor(top))))

    def centre(current, lo, hi):
        if hi - lo > side:
            return (lo + hi) / 2
        return min(max(current, np.ceil(hi) - side / 2), np.floor(lo) + side / 2)

    return fixed_box(centre(x + w / 2, left, right), centre(y + h / 2, top, bottom),
                     side, side, *size)


class GuidedClip(Clip):
    """Apply the same bounds to the disk cache envelope and each requested crop."""

    def __init__(self, data, stack, guide, vertical_limit):
        self.limits = guide[["left", "right", "top", "bottom"]].to_numpy()
        super().__init__(data, stack, vertical_limit)

    def windows(self, scale, shift, vertical=0.0):
        windows = super().windows(scale, shift, vertical)
        return {f: contain(box, self.limits[f - 1], self.data.size) for f, box in windows.items()}
