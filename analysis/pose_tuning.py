"""Experimental tracked crop search. Never updates the production recipe."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np
import pandas as pd

from . import frames
from .cache import digest, fingerprint, read_json, write_json
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD, POSE_BACKENDS, named_header
from .pose_extraction import (
    DEFAULT_MIN_PRESENCE,
    build_row,
    choose_turn,
    crop_windows,
    turn_image,
    unturn_landmarks,
)
from .search import GRID, INITIAL, METHODS, SCALES, SHIFTS, propose
from .tracked_pose import TrackedPose
from .validation import Evaluation, mean

# Experimental coefficients, explicitly versioned. Never used for measurement.
WEIGHTS = dict(position=1.0, temporal=1.0, gaps=0.2, derived=1.0)


def objective(stats, weights):
    c = stats["coverage"]
    n = c["interval_frames"]
    coverage_loss = 1 - c["observed_pair_frames"] / n
    # Missing labelled points cost one reference body length. Uncapped
    # errors expose gross failures. Treat an explicit "not visible" separately.
    labels = list(stats["labels"].values())
    scale = stats["body_scale_px"]
    position = sum(
        (j["mean_px"] or 0) * j["measured"] / scale + j["labelled"] - j["measured"] + j["false_visible"]
        for j in labels
    ) / sum(j["labelled"] for j in labels)
    step = stats["adjacent_label_error_px"]
    primary = [j for name, j in stats["labels"].items() if name in ("hip", "ankle")]
    expected = sum(j["labelled_steps"] for j in primary)
    proxy = expected == 0
    if proxy:
        jitter = stats["second_difference_px"]
        temporal = jitter / scale if jitter is not None else 1.0
    else:
        measured = sum(j["adjacent_steps"] for j in primary)
        temporal = ((step or 0.0) * measured / scale + expected - measured) / expected
    # Complement raw detection coverage with actual support after tracking.
    gaps = 1 - (stats["supported_triplets"] + stats["centered_speed_frames"]) / (2 * n)
    derived = stats["derived_loss"]
    components = dict(position=position, temporal=temporal, gaps=gaps, derived=derived or 0.0)
    total = coverage_loss + sum(weights[key] * value for key, value in components.items())
    return dict(
        loss=total,
        loss_without_temporal=total - weights["temporal"] * temporal,
        coverage_loss=coverage_loss,
        temporal_proxy=proxy,
        **components,
    )


class Clip:
    """Disk-backed, lossless union of reachable windows, decoded just once per clip."""

    def __init__(self, evaluation, stack, vertical_limit=0.0):
        self.data = evaluation
        self.turn = choose_turn(evaluation.boxes)
        if not self.turn:
            raise SystemExit(f"{evaluation.name}: no clear direction of travel.")
        ends = [self.windows(max(SCALES), min(SHIFTS), -vertical_limit),
                self.windows(max(SCALES), max(SHIFTS), vertical_limit)]
        self.patches = {}
        self.cache = stack.enter_context(TemporaryFile())
        decoded = 0
        for decoded, image in frames.iter_frames(evaluation.video):
            if decoded not in ends[0]:
                continue
            a, b = (windows[decoded] for windows in ends)
            x, y = min(a[0], b[0]), min(a[1], b[1])
            right = max(a[0], b[0]) + a[2]
            bottom = max(a[1], b[1]) + a[3]
            patch = image[y:bottom, x:right]
            self.patches[decoded] = (x, y, patch.shape, self.cache.tell())
            self.cache.write(patch.tobytes())
        if decoded != len(evaluation.boxes):
            raise SystemExit(f"{evaluation.name}: decoded {decoded} of {len(evaluation.boxes)} frames.")

    def windows(self, scale, shift, vertical=0.):
        return crop_windows(
            self.data.boxes, self.data.rate, *self.data.size, adaptive=True, scale=scale, shift=shift,
            vertical_shift=vertical,
        )

    def regions(self, scale, shift, vertical=0.):
        windows = self.windows(scale, shift, vertical)
        for number in self.data.boxes.frame:
            box = windows.get(number)
            rgb = None
            if box:
                x, y, w, h = box
                x0, y0, shape, offset = self.patches[number]
                self.cache.seek(offset)
                patch = np.frombuffer(self.cache.read(int(np.prod(shape))), np.uint8).reshape(shape)
                crop = patch[y - y0 : y - y0 + h, x - x0 : x - x0 + w]
                if crop.shape[:2] != (h, w):
                    raise RuntimeError(f"Invalid cached crop at frame {number}.")
                rgb = cv2.cvtColor(turn_image(crop, self.turn), cv2.COLOR_BGR2RGB)
            yield number, box, rgb

    def predict(self, network, scale, shift):
        rows = []
        for number, box, rgb in self.regions(scale, shift):
            pose = None
            if rgb is not None:
                poses, _ = network.detect(rgb)
                if poses:
                    pose = unturn_landmarks(poses[0], self.turn)
            rows.append(build_row(number, pose, None, box or (0, 0, 0, 0), *self.data.size, False))
        return pd.DataFrame(rows, columns=named_header(box=True)).replace("", np.nan).astype(float)

    def evaluate(self, network, scale, shift, weights):
        stats = self.data.assess(self.predict(network, scale, shift))
        stats["objective"] = objective(stats, weights)
        return stats


def trial(datasets, network, candidate, weights):
    scale, shift = candidate
    stats = {k: clip.evaluate(network, scale, shift, weights) for k, clip in datasets.items()}
    return dict(
        scale=scale,
        shift=shift,
        clips=stats,
        **{
            key: mean([s["objective"][key] for s in stats.values()])
            for key in ("loss", "loss_without_temporal")
        },
    )


def changes(baseline, selected):
    """Signed per-clip changes expose regressions hidden by the study average."""
    deltas = {}
    for name, b in baseline["clips"].items():
        s = selected["clips"][name]
        delta = {k: s[k] - b[k] for k in ("phases", "cycles", "supported_delta_v", "matched_lags")}
        for k in ("pose_frames", "observed_pair_frames", "hip_and_ankle_frames"):
            delta[k] = s["coverage"][k] - b["coverage"][k]
        for k in ("position", "temporal", "gaps", "derived", "loss"):
            delta[k] = s["objective"][k] - b["objective"][k]
        deltas[name] = delta
    return deltas


def tune(clips, holdout, model, trials, settings=None, weights=None, seed=0):
    if seed < 0:
        raise SystemExit("Choose a nonnegative MCMC seed.")
    if not 1 <= trials <= len(GRID):
        raise SystemExit(f"Choose between 1 and {len(GRID)} trials.")
    if not Path(model).is_file():
        raise SystemExit(f"Model file missing: {model}")
    weights = {**WEIGHTS, **(weights or {})}
    if set(weights) != set(WEIGHTS) or any(not np.isfinite(v) or v <= 0 for v in weights.values()):
        raise SystemExit(f"Use positive experimental weights for {list(WEIGHTS)}.")
    settings = settings or {}
    data = [Evaluation(name, settings) for name in clips]
    hashes = [d.source["video"] for d in data]
    if holdout:
        hashes.append(fingerprint(Path("data/normalized") / (Path(holdout).stem + ".mp4")))
    if len(set(hashes)) != len(hashes):
        raise SystemExit("Use distinct videos for tuning and the holdout, without duplicates.")
    code = {
        f: fingerprint(Path(__file__).with_name(f + ".py"))
        for f in (
            "pose_tuning",
            "search",
            "validation",
            "observations",
            "kicks",
            "pose_extraction",
            "tracked_pose",
            "calibration",
            "export",
            "analysis",
        )
    }
    recipe = dict(
        version=2,
        backend_version=POSE_BACKENDS["tracked"],
        model=fingerprint(model),
        clips=[d.source for d in data],
        presence=DEFAULT_MIN_PRESENCE,
        visibility=DEFAULT_VISIBILITY_THRESHOLD,
        methods=METHODS,
        seed=seed,
        weights=weights,
        initial=INITIAL,
        code=code,
    )
    folder = Path("out/pose-tuning") / digest(recipe)[:16]
    log = folder / "trials.json"
    study = (
        read_json(log) if log.exists() else dict(recipe=recipe, trials={}, histories={m: [] for m in METHODS})
    )
    if digest(study["recipe"]) != digest(recipe):
        raise ValueError("Study recipe mismatch.")
    network = None
    results = {}
    with ExitStack() as stack:
        datasets = {}
        for method, keys in study["histories"].items():
            history = [study["trials"][k] for k in keys][:trials]
            while len(history) < trials:
                candidate = propose(history, method, seed)
                key = digest(candidate)[:16]
                if key not in study["trials"]:
                    if not datasets:
                        network = TrackedPose(str(model), DEFAULT_MIN_PRESENCE, include_world=False)
                        datasets = {d.name: Clip(d, stack) for d in data}
                    study["trials"][key] = trial(datasets, network, candidate, weights)
                keys.append(key)
                history.append(study["trials"][key])
                write_json(log, study)
                print(
                    f"{method} {len(history)}/{trials} {candidate} loss {history[-1]['loss']:.5f}", flush=True
                )
            ranked = sorted(history, key=lambda t: t["loss"])
            ablated = sorted(history, key=lambda t: t["loss_without_temporal"])
            results[method] = dict(
                selected=ranked[0],
                selected_without_temporal=ablated[0],
                ranks=[
                    dict(
                        scale=t["scale"],
                        shift=t["shift"],
                        rank=i + 1,
                        rank_without_temporal=ablated.index(t) + 1,
                    )
                    for i, t in enumerate(ranked)
                ],
            )
    # No access to holdout targets before both selections are frozen.
    report = dict(
        trials_per_method=trials, baseline=history[0], methods=results, recipe=recipe, experimental=True
    )
    if holdout:
        check = Evaluation(holdout, settings)
        compare = folder / ("check-" + digest(check.source)[:16] + ".json")
        saved = read_json(compare) if compare.exists() else dict(source=check.source, trials={})
        with ExitStack() as stack:
            test = None
            for label, t in [("baseline", history[0])] + [(m, r["selected"]) for m, r in results.items()]:
                pair = (t["scale"], t["shift"])
                key = digest(pair)[:16]
                if key not in saved["trials"]:
                    if test is None:
                        network = network or TrackedPose(
                            str(model), DEFAULT_MIN_PRESENCE, include_world=False
                        )
                        test = Clip(check, stack)
                    saved["trials"][key] = trial({check.name: test}, network, pair, weights)
                    write_json(compare, saved)
                report.setdefault("holdout", {})[label] = saved["trials"][key]
        report["holdout_source"] = check.source
    for method, result in results.items():
        result["change_from_baseline"] = changes(report["baseline"], result["selected"])
        if holdout:
            result["holdout_change"] = changes(report["holdout"]["baseline"], report["holdout"][method])
    path = folder / f"report-{trials}-{digest(report.get('holdout_source'))[:12]}.json"
    write_json(path, report)
    print(f"Saved {path}. Production settings unchanged.")
    return report
