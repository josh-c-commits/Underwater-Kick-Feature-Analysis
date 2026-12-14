"""Experiment-only storage of decoded timestamps and unthresholded tracked predictions."""
from __future__ import annotations

import json
import subprocess
from copy import copy
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .cache import atomic_target, digest, fingerprint, read_json, write_json
from .landmarks import POSE_BACKENDS, named_header
from .pose_extraction import build_row, choose_turn, unturn_landmarks
from .pose_tuning import Clip
from .tracked_pose import TrackedPose

ROOT = Path("out/pose-experiments")
VERTICAL = tuple(i / 100 for i in range(-12, 13, 2))


def timestamps(video, count):
    """Decode presentation timestamps, preserving irregular spacing and frame alignment."""
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "stream=time_base:frame=best_effort_timestamp", "-of", "json", str(video)
    ])
    data = json.loads(result)
    ticks = np.asarray([row["best_effort_timestamp"] for row in data["frames"]], dtype=np.int64)
    if len(ticks) != count or not count or (np.diff(ticks) <= 0).any():
        raise ValueError("Expected one strictly increasing presentation time per tracked frame.")
    return (ticks - ticks[0]) * float(Fraction(data["streams"][0]["time_base"]))


def capture(clip, network, geometry, times):
    count = len(times)
    boxes = np.zeros((count, 4), np.int32)
    presence = np.full(count, np.nan)
    raw = np.full((count, 39, 5), np.nan, np.float32)
    world = np.full((count, 39, 3), np.nan, np.float32)
    for frame, box, rgb in clip.regions(*geometry):
        if rgb is not None:
            i = frame-1
            boxes[i] = box
            presence[i], raw[i], world[i] = network.infer_raw(rgb)
    return dict(frame=np.arange(1, count+1), time_s=times, crop=boxes, presence=presence,
                image_tensor=raw, world_tensor=world)


def project(arrays, turn, size):
    """Use production's rotation, full-frame projection and CSV precision."""
    rows = []
    for frame, box, raw in zip(arrays["frame"], arrays["crop"], arrays["image_tensor"]):
        points = unturn_landmarks(TrackedPose.landmarks(raw), turn) if box[2] else None
        rows.append(build_row(frame, points, None, box, *size, False))
    return pd.DataFrame(rows, columns=named_header(box=True)).replace("", np.nan).astype(float)


def threshold(table, scores, minimum):
    result = table.copy()
    result.iloc[~np.isfinite(scores) | (scores < minimum), 5:] = np.nan
    return result


class PredictionCache:
    """Thresholds, error weights, labels and analysis interval never affect inference."""

    def __init__(self, data, model, stack):
        self.data, self.model, self.stack = data, model, stack
        self.guide = None
        self.clip = self.network = None
        self.times = timestamps(data.video, len(data.boxes))
        self.turn = choose_turn(data.boxes)
        if not self.turn:
            raise ValueError("No direction for upright tracked crops.")
        self.recipe = dict(
            version=1, backend="tracked", backend_version=POSE_BACKENDS["tracked"],
            model=fingerprint(model), video=data.source["video"], track=data.source["track"],
            size=data.size, fps=data.rate, turn=self.turn, time_sha256=digest(self.times.tolist()),
            litert=version("ai-edge-litert"), opencv=cv2.__version__,
            code={name:fingerprint(Path(__file__).with_name(name+".py")) for name in
                  ("tracked_pose","pose_extraction","tracking","export","association","analysis","pose_cache","pose_tuning")}
        )
        self.folder = ROOT / "raw" / digest(self.recipe)[:20]

    def guided(self, pilot_geometry, checks="all"):
        """A separate raw cache, using one frozen first pass for every spatial trial."""
        from . import crop_guidance

        raw, path = self.get(pilot_geometry)
        poses = project(raw, self.turn, self.data.size)
        other = copy(self)
        other.clip = None
        other.guide = crop_guidance.guide(
            self.data.boxes, poses, raw, self.data.size, self.turn, checks
        )
        other.recipe = dict(
            self.recipe,
            guidance=dict(
                checks=checks, pilot=pilot_geometry, sha256=fingerprint(path),
                implementation=fingerprint(crop_guidance.__file__),
                observations=fingerprint(Path(__file__).with_name("observations.py")),
            ),
        )
        other.folder = ROOT / "raw" / digest(other.recipe)[:20]
        return other

    def get(self, geometry):
        key = dict(**self.recipe, scale=geometry[0], horizontal=geometry[1], vertical=geometry[2])
        path = self.folder / (digest(key)[:20]+".npz")
        receipt = path.with_suffix(".json")
        if receipt.is_file() and path.is_file():
            saved = read_json(receipt)
            if digest(saved["recipe"]) == digest(key) and saved["sha256"] == fingerprint(path):
                with np.load(path, allow_pickle=False) as cached:
                    return dict(cached), path
        if self.clip is None:
            if self.guide is None:
                self.clip = Clip(self.data, self.stack, vertical_limit=max(VERTICAL))
            else:
                from .crop_guidance import GuidedClip
                self.clip = GuidedClip(self.data, self.stack, self.guide, max(VERTICAL))
            if self.network is None:
                self.network = TrackedPose(str(self.model), 0, include_world=True)
        arrays = capture(self.clip, self.network, geometry, self.times)
        with atomic_target(path) as tmp:
            np.savez_compressed(tmp, **arrays)
        write_json(receipt, dict(recipe=key, sha256=fingerprint(path)))
        return arrays, path
