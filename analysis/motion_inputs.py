"""Verified dense annotation snapshots and label-independent frozen pilot replays."""
from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import label_motion, mode_inference
from .cache import digest, fingerprint, read_json, write_json
from .pose_cache import ROOT
from .pose_experiment import write_csv
from .validation import load_labels

WORK = ROOT/"dense"
TRACKS = ("baseline", "adaptive", "grouped")


def snapshot(d, stored, clicked, folder, *, exceptions=None):
    """Only score the actual queue. Never reinterpret inherited foot tips as ankles."""
    if stored not in ("foot_index", "ankle") or clicked not in ("foot_index", "ankle"):
        raise ValueError("Specify both the saved field and the physical landmark")
    path = Path("data/motion-labels")/stored/(d.name+".csv")
    queue_field = stored
    provenance = path.with_suffix(".provenance.json")
    if provenance.exists():
        info = read_json(provenance)
        if (info["clicked"] != clicked or info["video"] != d.source["video"]
                or info["labels"] != fingerprint(info["source"])):
            raise ValueError("Motion label provenance changed")
        queue_field = info["stored"]
    queue = d.out/("motion-"+queue_field+".csv")
    names = label_motion.landmarks(d.side, stored)
    if read_json(path.with_suffix(".json")) != dict(video=d.source["video"], original_labels=d.source["labels"],
                                                   side=d.side, landmarks=names):
        raise ValueError("Motion labels do not belong to this recording, side and original label set")
    selected = label_motion.targets(d, queue, queue_field, "all")
    labels = load_labels(path, len(d.boxes))
    active = labels.frame.isin(selected)
    target = labels[["frame"]].copy()
    report = []
    for name in names:
        key = d.side+"_"+clicked if name == d.side+"_"+stored else name
        x, y, z, vis = cols = [name+"_"+k for k in "x y z visibility".split()]
        valid = labels[x].between(0, 1) & labels[y].between(0, 1)
        hidden = labels[vis].eq(0)
        missing = labels[cols].isna().all(axis=1)
        if (active & ~(missing | (hidden & labels[[x, y]].isna().all(axis=1))
                       | (valid & labels[vis].eq(1)))).any():
            raise ValueError("Malformed hand labels for "+name)
        inherited = valid & (labels[x] == d.labels[x]) & (labels[y] == d.labels[y])
        omit = (inherited if key != name else pd.Series(False, index=labels.index))
        omit |= labels.frame.isin((exceptions or {}).get(name, []))
        mask = active & ~omit
        for c in cols:
            target[c.replace(name, key)] = labels[c].where(mask)
        report.append(dict(landmark=key, placed=int((mask & valid).sum()), hidden=int((mask & hidden).sum()),
                           unanswered=labels.frame[active & missing].tolist(),
                           omitted=labels.frame[active & omit].tolist()))
    if not active.any() or not target[d.side+"_hip_x"].notna().any():
        raise ValueError("No hip positions in the selected queue")
    source = dict(video=d.source["video"], labels=fingerprint(path), queue=fingerprint(queue),
                  clicked=clicked, stored=stored, exceptions=exceptions, points=report, frames=int(active.sum()))
    dest = folder/d.name/digest(source)[:16]
    write_csv(dest/"labels.csv", target)
    write_json(dest/"snapshot.json", source)
    result = copy(d)
    result.source = dict(d.source, motion=source)
    result.labels = target
    result.samples = pd.read_csv(queue).set_index("frame").reindex(labels.frame)
    result.reference = result.measure(target, d.boxes)
    return result


def load_raw(path, pilot, d, expected=None):
    header = read_json(path.with_suffix(".json"))
    recipe = header["recipe"]
    if (header["sha256"] != fingerprint(path) or (expected and header["sha256"] != expected)
            or recipe["video"] != d.source["video"] or recipe["track"] != d.source["track"]
            or recipe.get("turn", recipe.get("orientation")) != d.turn):
        raise ValueError("Mismatched raw prediction receipt for "+str(path))
    with np.load(path, allow_pickle=False) as f:
        raw = dict(f)
    if not all(np.array_equal(raw[k], pilot[k]) for k in ("frame", "time_s")):
        raise ValueError("Mismatched frames or presentation times")
    return raw


def load_tracks(args, name):
    d, pilot, _ = mode_inference.inputs(args, name)
    root = ROOT/"reliability"/name
    stamp = read_json(root/"track-inputs.json")
    if stamp["source"] != d.source or stamp["pilot"] != d.control:
        raise ValueError("Rebuild tracking trials from the current pilot")
    plans = {"baseline": (d, pilot)}
    groups = read_json(root/"proposals.json")["groups"]
    inside = [g for g in groups if d.eligible[g['frame']-1]]
    # Reuse the exact replay with only in-swim proposals. Never mix rows of two tracks.
    if inside and len(inside) != len(groups):
        raise ValueError("Replay only in-swim groups for this new clip")
    for key in ("adaptive", "combined"):
        track = root/key/"boxes.csv"
        trial = copy(d)
        trial.boxes = pd.read_csv(track, float_precision="round_trip")
        if not np.array_equal(trial.boxes.frame, d.boxes.frame):
            raise ValueError("Misaligned tracking replay")
        trial.source = dict(d.source, track=fingerprint(track))
        path = root/key/"mild/raw.npz"
        raw = load_raw(path, pilot, trial)
        old = read_json(args.study/"window-tests"/name/"mild/raw.json")["recipe"]
        new = read_json(path.with_suffix(".json"))["recipe"]
        if any(old[k] != new[k] for k in ["model", "litert", "opencv", "implementation", "colour"]):
            raise ValueError("Stale model in tracking replay")
        plans[key] = trial, raw
    plans["grouped"] = plans["combined" if inside else "adaptive"]
    return plans


def export_confirmed_ankles(d, folder):
    """Create an independent picker-compatible copy after confirming the clicked landmark."""
    result = snapshot(d, "foot_index", "ankle", folder)
    destination = Path("data/motion-labels/ankle")/(d.name+".csv")
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError(f"Preserve current annotations at {destination}")
    meta = dict(video=d.source["video"], original_labels=d.source["labels"], side=d.side,
                landmarks=label_motion.landmarks(d.side, "ankle"))
    # Copy exactly the reviewed rows, preserving original subpixel precision and absent points.
    src = Path("data/motion-labels/foot_index")/destination.name
    old = pd.read_csv(src, dtype=str, keep_default_na=False).set_index("frame")
    keys = result.samples.index[result.samples["all"].eq(True)]
    new = old.loc[keys.astype(str)].copy()
    for suffix in ("x", "y", "z", "visibility"):
        toe = d.side+"_foot_index_"+suffix
        ankle = d.side+"_ankle_"+suffix
        if (new[ankle] != "").any():
            raise ValueError("Existing ankle fields need separate review")
        new[ankle], new[toe] = new[toe].copy(), ""
        omitted = result.source["motion"]["points"][-1]["omitted"]
        new.loc[new.index.isin(map(str, omitted)), ankle] = ""
    write_json(destination.with_suffix(".json"), meta)
    write_csv(destination, new.reset_index())
    write_json(destination.with_suffix(".provenance.json"), dict(
        confirmation="Reviewer confirmed the final clicks on both swims were ankles.",
        source=str(src), **result.source["motion"], initial_copy=fingerprint(destination)))
    return result
