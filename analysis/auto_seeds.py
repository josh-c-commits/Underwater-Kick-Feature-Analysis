"""Experimental, pose-verified extra tracking seeds. All proposals use the frozen first pass."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .analysis import camera_path
from .association import Keyframe
from .pose_extraction import choose_turn
from .tracking import boxes_from_candidates


@dataclass(frozen=True)
class SeedPolicy:
    """Provisional study settings. Distances relative to one local body length."""
    presence: float = .90
    visibility: float = .75
    history_s: float = .35
    search_s: float = .55
    separation_s: float = .50
    max_error: float = .15


PARTS = ("wrist", "shoulder", "hip", "knee", "ankle", "foot_index")


def clean(boxes):
    return (boxes.found & ~boxes.merged & ~boxes.conflict).to_numpy(bool)


def _body(row, side, size, direction, policy):
    """A complete single-side chain in the actual source and model crop."""
    joints = np.array([[row[f"{side}_{part}_{k}"] for k in ("x", "y", "visibility")]
                       for part in PARTS], float)
    xy = joints[:, :2] * size
    x, y, w, h = row[["box_x", "box_y", "box_w", "box_h"]]
    if not (np.isfinite(joints).all() and joints[:, 2].min() >= policy.visibility
            and (xy >= 0).all() and (xy < size).all()
            and (xy >= [x, y]).all() and (xy < [x+w, y+h]).all()):
        return None
    # Hands lead, even on a back swim. Exclude foreshortened or folded chains.
    steps = -direction * np.diff(xy[:, 0])
    span = steps.sum()
    if (steps <= 0).any() or (steps[:4] < .08 * span).any() or steps.max() > .45 * span:
        return None
    return xy, float(joints[:, 2].min())


def _matches(blob, xy, length, size):
    """Check the actual foreground component that would initialize the Kalman pass."""
    x, y, w, h = blob.box_x, blob.box_y, blob.box_w, blob.box_h
    span = abs(xy[0, 0] - xy[-1, 0])
    if not (0 < x and x+w < size[0] and 0 < y and y+h < size[1]
            and .65 * length <= w <= 1.35 * length and 0 < h < .55 * length
            and .7 * w <= span <= 1.3 * w):
        return False
    slack = .10 * length
    return ((xy >= [x-slack, y-slack]).all() and (xy <= [x+w+slack, y+h+slack]).all()
            and np.linalg.norm(xy[2] - [blob.centroid_x, blob.centroid_y]) <= .18 * length)


def _history(i, origin, good, times, policy):
    """Previous clean detections in the direction of this pass, up to the human seed."""
    toward = 1 if origin > i else -1
    history = []
    for j in range(i+toward, origin+toward, toward):
        if not good[j] or abs(times[j]-times[i]) > policy.history_s:
            break
        history.append(j)
    if len(history) < 5 or abs(times[history[-1]]-times[i]) < .10:
        return []
    return history


def _gap_edges(good, keys):
    """Cut at manual absences. Skip stretches without a human identity anchor."""
    absent = [k.frame-1 for k in keys if k.absent]
    manual = np.array([k.frame-1 for k in keys if not k.absent])
    for start, end in zip([0] + [i+1 for i in absent], absent + [len(good)]):
        anchors = manual[(manual >= start) & (manual < end)]
        if not len(anchors):
            continue
        bounds = np.flatnonzero(np.diff(np.r_[False, ~good[start:end], False].astype(int))) + start
        for a, b in bounds.reshape(-1, 2):
            if b-a >= 2:
                yield a, b, anchors, a, range(a-1, start-1, -1)
                yield a, b, anchors, b-1, range(b, end)


def _proposals(boxes, blobs, keys, poses, presence, times, size, side, policy, counts,
               trigger=None, seed_ok=None):
    """Try one verified detection on each side of a gap. Never promote a filled position."""
    good = clean(boxes)
    camera = np.column_stack(camera_path(boxes))
    centers = boxes[["centroid_x", "centroid_y"]].to_numpy(float) - camera
    widths = boxes.box_w.to_numpy(float)
    by_frame = {int(n): list(group.itertuples()) for n, group in blobs.groupby("frame")}
    manual = np.array([k.frame-1 for k in keys])
    direction = {"cw": -1, "ccw": 1}.get(choose_turn(boxes))
    if not direction:
        return

    regions = good if trigger is None else ~trigger
    for a, b, anchors, edge, frames in _gap_edges(regions, keys):
        best = None
        for i in frames:
            if abs(times[i]-times[edge]) > policy.search_s:
                break
            if not good[i]:
                if trigger is None:
                    break
                continue
            if seed_ok is not None and not seed_ok[i]:
                continue
            if np.min(abs(times[manual]-times[i])) < policy.separation_s:
                continue
            counts["screened"] += 1
            if not policy.presence <= presence[i] <= 1:
                continue
            body = _body(poses.iloc[i], side, size, direction, policy)
            if body is None:
                continue
            counts["full_pose"] += 1
            xy, visibility = body
            origin = anchors[np.argmin(abs(times[anchors]-times[i]))]
            history = _history(i, origin, good, times, policy)
            if not history:
                continue
            length = np.median(widths[history])
            if not np.isfinite(length) or length <= 0:
                continue
            # Exclude the frame under test when predicting in stationary pool coordinates.
            dt = times[history] - times[i]
            velocity, expected = np.polyfit(dt, centers[history], 1)
            if not (np.isfinite(expected).all() and direction * velocity[0] > 0):
                continue
            candidates = []
            for c in by_frame.get(i+1, []):
                point = np.array([c.centroid_x, c.centroid_y])
                error = np.linalg.norm(point - camera[i] - expected) / length
                if error <= policy.max_error and _matches(c, xy, length, size):
                    candidates.append((point, error))
            if len(candidates) != 1:
                counts["ambiguous" if candidates else "no_match"] += 1
                continue
            point, error = candidates[0]
            if np.linalg.norm(point-camera[i]-centers[i]) > .10 * length:
                continue
            counts["matched"] += 1
            # Prefer the smallest motion residual, break ties by proximity to the gap.
            if best is None or error < best["error_lengths"] - 1e-8:
                best = dict(frame=i+1, x=float(point[0]), y=float(point[1]),
                            presence=float(presence[i]), min_visibility=visibility,
                            error_lengths=float(error), gap_start=int(a+1), gap_end=int(b))
        if best is not None:
            yield best


def _validate_trial(old, new, a, b):
    before, after = clean(old), clean(new)
    if after[a:b].sum() <= before[a:b].sum() or after.sum() <= before.sum():
        return "no_gain"
    if (new.conflict & ~old.conflict).any() or (old.found & ~new.found).any():
        return "new_conflict_or_loss"
    dx, dy = new.centroid_x-old.centroid_x, new.centroid_y-old.centroid_y
    if (before & (np.hypot(dx, dy) > .20 * old.box_w)).any():
        return "track_jump"
    # Reject an approaching look-alike in a previously unobserved stretch. The
    # tracker can otherwise accept a nearby swimmer heading the opposite way.
    xy = new[["centroid_x", "centroid_y"]].to_numpy() - np.column_stack(camera_path(new))
    direction = {"cw": -1, "ccw": 1}[choose_turn(old)]
    recovered = after & ~before
    edges = np.flatnonzero(np.diff(np.r_[False, recovered, False].astype(int)))
    for start, stop in edges.reshape(-1, 2):
        left, right = max(0, start-1), min(len(xy), stop+1)
        points = xy[left:right][after[left:right]]
        width = new.box_w.iloc[start:stop].median()
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if (steps > .30 * width).any() or direction*(points[-1, 0]-points[0, 0]) < -.20 * width:
            return "recovery_jump"
    return "accepted"


def refine(blobs, camera, fps, size, keyframes, poses, presence, times, side,
           policy=SeedPolicy(), *, baseline=None, trigger=None, seed_ok=None):
    """Replay the human track, then try sparse automatic seeds without modifying any inputs."""
    n = len(camera)
    for mask in (trigger, seed_ok):
        if mask is not None and (mask.shape != (n,) or mask.dtype != bool):
            raise ValueError("Expected one boolean flag per tracked frame.")
    keys = sorted(keyframes, key=lambda k: k.frame)
    if not any(not k.absent for k in keys):
        raise ValueError("Automatic seeds require a manual swimmer selection.")
    if (len({k.frame for k in keys}) != len(keys)
            or any(not 1 <= k.frame <= n or (not k.absent and not
                   (0 <= k.x < size[0] and 0 <= k.y < size[1])) for k in keys)):
        raise ValueError("Verify manual marks against this recording.")
    times, presence = np.asarray(times, float), np.asarray(presence, float)
    if (not np.array_equal(poses.frame, np.arange(n)+1) or times.shape != (n,)
            or presence.shape != (n,) or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any() or side not in ("left", "right")):
        raise ValueError("Need ordered, aligned poses, scores, timestamps and one fixed side.")
    distances = [policy.history_s, policy.search_s, policy.separation_s, policy.max_error]
    if not (0 <= policy.presence <= 1 and 0 <= policy.visibility <= 1
            and np.isfinite(distances).all() and min(distances) > 0):
        raise ValueError("Invalid seed thresholds.")

    def replay(extra):
        return boxes_from_candidates(blobs, camera, fps, size[0], keys + extra)

    original = replay([])
    if baseline is not None:
        try:
            pd.testing.assert_frame_equal(baseline[original.columns], original,
                                          check_dtype=False, check_exact=False, rtol=1e-8, atol=1e-7)
        except AssertionError as err:
            raise ValueError("Candidates and manual marks do not reproduce the pilot track.") from err
    counts = Counter()
    options = list(_proposals(original, blobs, keys, poses, presence, times, size, side, policy, counts,
                              trigger, seed_ok))
    options.sort(key=lambda x: (x["gap_start"]-x["gap_end"], x["error_lengths"]))
    accepted = []
    result = original.copy()
    for seed in options:
        k = Keyframe(seed["frame"], seed["x"], seed["y"])
        if any(abs(times[k.frame-1]-times[p.frame-1]) < policy.separation_s for p in accepted):
            seed["decision"] = "nearby_seed"
            continue
        trial = replay(accepted + [k])
        # A seed is a machine detection throughout scoring and export. Only user clicks
        # are labelled keyframe (and therefore excluded from ground truth evaluation).
        trial.loc[trial.frame.isin([p.frame for p in accepted + [k]]), "source"] = "detected"
        decision = _validate_trial(result, trial, seed["gap_start"]-1, seed["gap_end"])
        if not clean(trial)[[p.frame-1 for p in accepted + [k]]].all():
            decision = "unreliable_seed"
        seed["decision"] = decision
        if decision == "accepted":
            accepted.append(k)
            result = trial
    result["automatic_seed"] = result.frame.isin([k.frame for k in accepted])
    return result, dict(settings=asdict(policy), side=side, proposals=options, checks=dict(counts),
                        manual_frames=[k.frame for k in keys if not k.absent],
                        absent_frames=[k.frame for k in keys if k.absent],
                        automatic_frames=sorted(k.frame for k in accepted), frames=n,
                        clean_before=int(clean(original).sum()), clean_after=int(clean(result).sum()),
                        gained=int((~clean(original) & clean(result)).sum()),
                        lost=int((clean(original) & ~clean(result)).sum()))
