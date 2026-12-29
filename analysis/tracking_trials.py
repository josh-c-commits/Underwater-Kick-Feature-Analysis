"""Offline silhouette association experiments. Keep manual identity clicks fixed."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import association, auto_seeds
from .analysis import camera_path
from .observations import clean_track
from .pose_extraction import choose_turn
from .tracking import boxes_from_candidates


@dataclass
class AreaPrior:
    """Use a straight, in-frame pilot as the size reference for each independent pass."""
    areas: dict
    beta: float = .20

    def __call__(self, frames):
        # Only the pilot is consulted, never the output of a trial. Never cross a seed.
        if not 0 <= self.beta <= 1:
            raise ValueError("Area update rate must be between zero and one.")
        trusted = [self.areas[f] for f in frames if f in self.areas]
        if not trusted:
            return {}
        estimate = float(np.median(trusted[:5]))
        result = {}
        for f in frames:
            result[f] = estimate
            if f in self.areas and .5 <= self.areas[f] / estimate <= 2:
                estimate += self.beta * (self.areas[f] - estimate)
        return result


def straight_frames(boxes, poses, presence, size, side, policy=auto_seeds.SeedPolicy()):
    """High-confidence near-side chain plus head and finger, clear of both image edges."""
    direction = {"cw": -1, "ccw": 1}.get(choose_turn(boxes))
    ok = np.zeros(len(boxes), bool)
    alignment = np.full(len(boxes), np.nan)
    if direction is None:
        return ok, alignment
    for i in np.flatnonzero(clean_track(boxes) & (presence >= policy.presence)):
        row, blob = poses.iloc[i], boxes.iloc[i]
        body = auto_seeds._body(row, side, size, direction, policy)
        if body is None:
            continue
        xy, _ = body
        extra = np.array([[row[k+"_x"]*size[0], row[k+"_y"]*size[1], row[k+"_visibility"]]
                          for k in (side+"_index", "nose")])
        if not np.isfinite(extra).all() or extra[:, 2].min() < policy.visibility:
            continue
        joints = np.vstack((xy, extra[:, :2]))
        span = np.linalg.norm(xy[-1]-xy[0])
        alignment[i] = span / np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
        margin = .02 * span
        lower = np.maximum([row.box_x, row.box_y], [0, 0])
        upper = np.minimum([row.box_x+row.box_w, row.box_y+row.box_h], size)
        ok[i] = (alignment[i] >= .96 and (joints >= lower+margin).all()
                 and (joints <= upper-margin).all()
                 and auto_seeds._matches(blob, xy, span, size))
    return ok, alignment


def uncertainty(boxes, fps, keys):
    """Model-based position SD in body lengths. Keep absence barriers and unsupported ends."""
    good = clean_track(boxes)
    xy = boxes[["centroid_x", "centroid_y"]].to_numpy() - np.column_stack(camera_path(boxes))
    values = np.full(len(good), np.nan)
    absent = sorted(k.frame-1 for k in keys if k.absent)
    for start, end in zip([0]+[a+1 for a in absent], absent+[len(good)]):
        section = slice(start, end)
        ok = good[section]
        if ok.sum() < 2:
            continue
        length = boxes.box_w.iloc[section][ok].median()
        if not np.isfinite(length) or length <= 0:
            continue
        _, _, sx, sy = association.smooth_track(*xy[section].T, ok, fps, length)
        values[section] = np.hypot(sx, sy)/length
    return values


def regroup(blobs, boxes, trusted, times, keys):
    """Pool nearby small fragments before swimmer-size rejection, only on untracked frames."""
    good = clean_track(boxes)
    shifts = np.column_stack(camera_path(boxes))
    centers = boxes[["centroid_x", "centroid_y"]].to_numpy() - shifts
    refs = np.flatnonzero(trusted)
    barriers = np.array([k.frame-1 for k in keys if k.absent], int)
    section = np.searchsorted(barriers, np.arange(len(boxes)))
    valid = np.flatnonzero(good & np.isfinite(centers).all(axis=1))
    remove, additions, log = [], [], []
    for frame, sub in blobs.groupby("frame"):
        i = int(frame)-1
        if boxes.found.iat[i] or i in barriers:
            continue
        near = valid[(section[valid] == section[i]) & (np.abs(times[valid]-times[i]) <= .60)]
        ref = refs[section[refs] == section[i]]
        if len(near) < 3 or not len(ref):
            continue
        ref = ref[np.argsort(abs(times[ref]-times[i]))[:5]]
        length, area = boxes.iloc[ref][["box_w", "area"]].median()
        dt = times[near] - times[i]
        predicted = np.polyfit(dt, centers[near], 1)[1] + shifts[i]
        sub = sub.loc[(sub.area < .5*area) & (abs(sub.centroid_x-predicted[0]) < .65*length)
                      & (abs(sub.centroid_y-predicted[1]) < .25*length)]
        pieces = sub.to_dict("records")
        if len(pieces) < 2:
            continue
        options = []
        for j in range(len(pieces)):
            group = association._with_fragments(pieces, j, length)
            if len(group) < 2:
                continue
            union = association._combined(pieces, group)
            error = np.linalg.norm([union["centroid_x"], union["centroid_y"]]-predicted)/length
            if (error <= .25 and .4*length <= union["box_w"] <= 1.15*length
                    and area/3 <= union["area"] <= 1.5*area):
                options.append((error, group, union))
        if options:
            error, group, union = min(options, key=lambda t: t[0])
            remove.extend(sub.index[group])
            additions.append(dict(frame=frame, **union))
            log.append(dict(frame=int(frame), parts=len(group), total_area=union["area"],
                            max_single=max(pieces[j]["area"] for j in group),
                            reference_area=float(area), error_lengths=float(error)))
    # Replace constituents so a second join can never count the same pixels twice.
    if additions:
        blobs = pd.concat([blobs.drop(index=remove), pd.DataFrame(additions)], ignore_index=True)
    return blobs, log


def compare_tracks(data, raw, poses, blobs, keys):
    """Run independent controls and the combination without rewriting any clip inputs."""
    boxes = data.boxes
    camera = boxes[["cam_dx", "cam_dy"]].to_numpy(float)
    times = raw["time_s"]
    trusted, alignment = straight_frames(boxes, poses, raw["presence"], data.size, data.side)
    trusted &= data.eligible
    areas = {int(i+1): float(boxes.area.iat[i]) for i in np.flatnonzero(trusted)}
    sigma = uncertainty(boxes, data.rate, keys)
    joined, joins = regroup(blobs, boxes, trusted, times, keys)
    log = dict(groups=joins, trusted_frames=sorted(areas), seeds={})

    def replay(candidates, prior=None, extra=()):
        result = boxes_from_candidates(candidates, camera, data.rate, data.size[0], keys+list(extra),
                                       area_prior=prior)
        result.loc[result.frame.isin([k.frame for k in extra]), "source"] = "detected"
        return result

    tracks = {"baseline": boxes, "fragments": replay(joined),
              "straight": replay(blobs, AreaPrior(areas, 0)),
              "adaptive": replay(blobs, AreaPrior(areas)),
              "both": replay(joined, AreaPrior(areas))}
    for label, cutoff in [("gap", None), ("straight_gap", None), ("sigma_02", .02),
                          ("sigma_025", .025), ("sigma_03", .03)]:
        trigger = None if cutoff is None else (sigma >= cutoff) & data.eligible
        track, report = auto_seeds.refine(blobs, camera, data.rate, data.size, keys, poses,
                                          raw["presence"], times, data.side, baseline=boxes,
                                          trigger=trigger, seed_ok=None if label == "gap" else trusted)
        tracks[label] = track
        log["seeds"][label] = report
    # Pre-specified middle threshold. Revalidate recovery under changed association rules.
    extra = []
    current = tracks["both"]
    for p in log["seeds"]["sigma_025"]["proposals"]:
        if p["decision"] != "accepted":
            continue
        k = association.Keyframe(p["frame"], p["x"], p["y"])
        trial = replay(joined, AreaPrior(areas), extra+[k])
        decision = auto_seeds._validate_trial(current, trial, p["gap_start"]-1, p["gap_end"])
        if not clean_track(trial)[[a.frame-1 for a in extra+[k]]].all():
            decision = "unreliable_seed"
        p["combined"] = decision
        if decision == "accepted":
            extra.append(k)
            current = trial
    tracks["combined"] = current
    log["combined_seeds"] = [k.frame for k in extra]
    details = pd.DataFrame(dict(frame=boxes.frame, time_s=times, eligible=data.eligible,
                                reference=trusted, straightness=alignment, sigma_lengths=sigma))
    stats = []
    for label, track in tracks.items():
        mask = data.eligible
        before = clean_track(boxes) & mask
        good = clean_track(track) & mask
        details[label] = good
        stats.append(dict(clip=data.name, method=label, eligible=int(mask.sum()), clean=int(good.sum()),
                          gained=int((good & ~before).sum()), lost=int((before & ~good).sum()),
                          missing=int((~track.found & mask).sum()), merged=int((track.merged & mask).sum()),
                          conflict=int((track.conflict & mask).sum())))
    return tracks, log, details, stats
