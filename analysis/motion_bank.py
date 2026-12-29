"""Raw pose bank shared across independent training folds and loss functions."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np
from scipy.stats import qmc

from . import color_trials, frames, mode_inference, search
from .cache import atomic_target, digest, fingerprint, read_json, write_json
from .motion_inputs import TRACKS, WORK, load_tracks
from .pose_cache import capture
from .pose_extraction import crop_windows, turn_image
from .tracked_pose import TrackedPose

# Track ID, magnification relative to the complete stable square, fractions of
# extra space to allocate forward and down, warm mix, contrast around 160.
START = [(0, 1., 0., 0., .5, 1.), (1, 1., 0., 0., .5, 1.), (2, 1., 0., 0., .5, 1.),
         (0, 1., 0., 0., 0., 1.), (0, 1., 0., 0., 1., 1.),
         (1, 1.16, -.75, .75, 0., 1.1), (2, 1.16, .75, -.75, .75, .95),
         (0, 1.16, -.75, -.75, .25, .95), (1, 1.16, .75, .75, 1., 1.1)]


def space(seed):
    points = qmc.Sobol(6, scramble=True, seed=seed).random_base2(9)
    return START + [(int(3*t), *np.round([1.02+.20*s, 2*x-1, 2*y-1, w, .90+.30*c], 4).tolist())
                    for t, s, x, y, w, c in points]


def colour(warmth, contrast):
    base = np.eye(3, 4)
    warm = next(p["bgr_affine"] for k, _, p in color_trials.variants() if k == "warm")
    matrix = (1-warmth)*base + warmth*np.asarray(warm)
    return (contrast*matrix + np.array([0, 0, 0, 160*(1-contrast)])).astype(np.float32)


def expand(base, size, turn, scale, forward, down):
    """Even at an image edge keep every pixel in the original stable crop."""
    if scale < 1 or max(abs(forward), abs(down)) > 1 or turn not in ("cw", "ccw"):
        raise ValueError("Expected an expansion and bounded shifts for an upright crop")
    x, y, w, h = np.asarray(base, int).T
    if np.any(w != h):
        raise ValueError("Expected square stable windows")
    width = np.minimum(np.rint(w*scale).astype(int), min(size))
    extra = width-w
    left = x - np.rint(extra*(1+(forward if turn == "cw" else -forward))/2).astype(int)
    top = y - np.rint(extra*(1-down)/2).astype(int)
    return np.column_stack([np.clip(left, 0, size[0]-width), np.clip(top, 0, size[1]-width),
                            width, width]).astype(np.int32)


def control_windows(data, scale, shift):
    windows = crop_windows(data.boxes, data.rate, *data.size, adaptive=True, scale=scale, shift=shift)
    return np.array([windows.get(i, (0, 0, 0, 0)) for i in data.boxes.frame], np.int32)


class Bank:
    """Read a lossless union of all allowed squares once. Cache before either cutoff."""
    def __init__(self, args, name, stack):
        self.plans = load_tracks(args, name)
        self.data, self.pilot = self.plans["baseline"]
        self.model, self.stack = args.model, stack
        self.index, self.network = None, None
        self.times = self.pilot["time_s"]
        self.root = WORK/"raw"/name
        self.study = args.study
        self.engine = dict(model=fingerprint(self.model), video=self.data.source["video"],
                           turn=self.data.turn, times=digest(self.times.tolist()),
                           opencv=cv2.__version__, litert=version("ai-edge-litert"),
                           code={k: fingerprint(Path(__file__).with_name(k+".py"))
                                 for k in ("pose_extraction", "tracked_pose", "color_trials", "motion_bank")})

    def windows(self, point):
        if len(point) == 2:
            return self.data, control_windows(self.data, *point), None
        track, scale, x, y, w, c = point
        d, raw = self.plans[TRACKS[track]]
        return d, expand(raw["crop"], d.size, d.turn, scale, x, y), colour(w, c)

    def prepare(self):
        bounds = [control_windows(self.data, max(search.SCALES), x) for x in (min(search.SHIFTS), max(search.SHIFTS))]
        for track in TRACKS:
            d, raw = self.plans[track]
            for x in (-1, 1):
                bounds.append(expand(raw["crop"], d.size, d.turn, 1.22, x, x))
        boxes = np.stack(bounds)
        lo = np.where(boxes[:, :, 2:] > 0, boxes[:, :, :2], self.data.size).min(axis=0)
        hi = (boxes[:, :, :2]+boxes[:, :, 2:]).max(axis=0)
        self.disk = self.stack.enter_context(TemporaryFile())
        self.index = {}
        n = 0
        for n, frame in frames.iter_frames(self.data.video):
            x, y = lo[n-1]
            right, bottom = hi[n-1]
            if right > x and bottom > y:
                patch = frame[y:bottom, x:right]
                self.index[n] = (x, y, patch.shape, self.disk.tell())
                self.disk.write(patch.tobytes())
        if n != len(self.times):
            raise ValueError("Source video length changed")
        self.network = TrackedPose(str(self.model), 0., True)

    def regions(self, windows, matrix):
        for i, box in enumerate(windows, start=1):
            x, y, w, h = box
            if w == 0:
                yield i, box, None
                continue
            l, t, shape, offset = self.index[i]
            self.disk.seek(offset)
            patch = np.frombuffer(self.disk.read(int(np.prod(shape))), np.uint8).reshape(shape)
            image = patch[y-t:y-t+h, x-l:x-l+w]
            if image.shape[:2] != (h, w):
                raise ValueError(f"Invalid cached square at frame {i}")
            if matrix is not None:
                image = color_trials.apply(image, matrix=matrix)
            yield i, box, cv2.cvtColor(turn_image(image, self.data.turn), cv2.COLOR_BGR2RGB)

    def get(self, point):
        d, windows, matrix = self.windows(point)
        if len(point) == 6 and tuple(point[1:]) == START[0][1:]:
            return d, self.plans[TRACKS[point[0]]][1]
        config = dict(**self.engine, crop=digest(windows.tolist()),
                      matrix=None if matrix is None else matrix.tolist())
        path = self.root/(digest(config)[:24]+".npz")
        receipt = path.with_suffix(".json")
        if path.exists() and receipt.exists():
            r = read_json(receipt)
            if r["recipe"] == config and fingerprint(path) == r["sha256"]:
                with np.load(path, allow_pickle=False) as f:
                    return d, dict(f)
        if self.index is None:
            self.prepare()
        raw = capture(self, self.network, (windows, matrix), self.times)
        with atomic_target(path) as tmp:
            np.savez_compressed(tmp, **raw)
        write_json(receipt, dict(recipe=config, sha256=fingerprint(path), point=point))
        return d, raw


def warm(args):
    """Precompute only the shared initial design and label-free maximin prefix."""
    from contextlib import ExitStack
    for name in args.clips:
        with ExitStack() as stack:
            bank = Bank(args, name, stack)
            seen = list(START)
            grid = space(args.seed)
            while len(seen) < args.prefix:
                seen.append(search.propose_point(seen, [], grid, "maximin", args.seed))
            for i, point in enumerate([*search.INITIAL, *seen]):
                bank.get(point)
                print(name, i+1, point, flush=True)


if __name__ == "__main__":
    p = mode_inference.parser()
    p.add_argument("--prefix", type=int, default=len(START))
    p.add_argument("--seed", type=int, default=0)
    warm(p.parse_args())
