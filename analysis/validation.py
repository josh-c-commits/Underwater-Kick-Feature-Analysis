"""Offline comparisons. Labels and artificial gaps never enter ordinary measurements."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import frames, groundtruth
from .analysis import camera_path
from .cache import digest, fingerprint, read_json, write_json
from .calibration import Calibration
from .kicks import measure_kicks
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD
from .observations import interval, joint, observations, runs, validate_pose_frames
from .workflow import measurement_options


def mean(values):
    x = np.asarray(values, float)
    finite = x[np.isfinite(x)]
    return float(finite.mean()) if len(finite) else None


def error(predicted, target):
    diff = np.asarray(predicted, float) - np.asarray(target, float)
    return dict(n=int(np.isfinite(diff).sum()), mae=mean(abs(diff)), bias=mean(diff))


def match_events(truth, predicted, phase=False):
    """One-to-one, maximum total interval overlap, matching phase identity."""
    a, b = truth.reset_index(drop=True), predicted.reset_index(drop=True)
    left = np.maximum.outer(a.start_frame.to_numpy(float), b.start_frame.to_numpy(float))
    right = np.minimum.outer(a.end_frame.to_numpy(float), b.end_frame.to_numpy(float))
    weight = np.maximum(right - left, 0)
    if phase:
        weight *= np.equal.outer(a.phase.to_numpy(), b.phase.to_numpy())
    i, j = linear_sum_assignment(-weight)
    ok = weight[i, j] > 0
    return a.iloc[i[ok]], b.iloc[j[ok]]


def compare(reference, result, *, labels_only=False):
    """No timing pass threshold. Keep denominators even if every event is lost."""
    samples, phases, cycles, _ = reference
    actual, p, c, _ = result
    if labels_only:
        # A predicted event outside the dense labels is unevaluated, never an extra.
        seen = samples.pair_observed.to_numpy()

        def restrict(table):
            return table.loc[[seen[a - 1 : b].all() for a, b in zip(table.start_frame, table.end_frame)]]

        p, c = restrict(p), restrict(c)
    speed = error(actual.hip_speed_m_s, samples.hip_speed_m_s)
    acceleration = error(
        np.diff(actual.hip_speed_m_s) / np.diff(actual.elapsed_s),
        np.diff(samples.hip_speed_m_s) / np.diff(samples.elapsed_s),
    )
    stats = dict(speed_m_s=speed, acceleration_m_s2=acceleration)
    for kind, truth, predicted in [("phase", phases, p), ("cycle", cycles, c)]:
        a, b = match_events(truth, predicted, kind == "phase")
        fields = ["duration_s", "delta_v_m_s", "start_s", "end_s"]
        fields += (
            ["ankle_excursion_m"]
            if kind == "phase"
            else ["deep_s", "frequency_hz", "kick_size_m", "hip_ankle_lag_s", "hip_ankle_lag_fraction"]
        )
        stats[kind] = dict(
            reference=len(truth),
            matched=len(a),
            missed=len(truth) - len(a),
            extra=len(predicted) - len(a),
            **{key: error(b[key], a[key]) for key in fields},
        )
    return stats


def derived_loss(reference, errors):
    """Experimental unitless errors. Missing labelled measurements cost one unit."""
    samples, phases, cycles, _ = reference
    terms = []

    def add(metric, values, unit):
        n = int(np.isfinite(np.asarray(values, float)).sum())
        if n and unit and unit > 0:
            k = metric["n"]
            terms.append(((metric["mae"] or 0.0) * k / unit + n - k) / n)

    speed = samples.hip_speed_m_s.to_numpy()
    scale = mean(abs(speed))
    add(errors["speed_m_s"], speed, scale)
    for key, table in (("phase", phases), ("cycle", cycles)):
        if table.empty:
            continue
        stats = errors[key]
        terms.append((stats["missed"] + stats["extra"]) / len(table))
        for field in ("start_s", "end_s", "duration_s", "delta_v_m_s"):
            unit = scale if field == "delta_v_m_s" else table.duration_s.mean()
            add(stats[field], table[field], unit)
        if key == "cycle":
            for field in ("frequency_hz", "kick_size_m"):
                add(stats[field], table[field], table[field].mean())
            add(stats["hip_ankle_lag_fraction"], table.hip_ankle_lag_fraction, 1.0)
            add(stats["deep_s"], table.deep_s, table.duration_s.mean())
    return mean(terms)


def sweep_bridge(values, clean, visibility, fps, *, limit_s, min_visibility, slope_ratio):
    """Candidate rule for relative depth only. Never chain interpolations."""
    out = values.copy()
    for a, b in runs(~np.isfinite(values)):
        if a < 2 or b + 2 > len(values) or (b - a) / fps > limit_s or not clean[a - 2 : b + 2].all():
            continue
        support = [a - 2, a - 1, b, b + 1]
        if not (visibility[support] >= min_visibility).all():
            continue
        slopes = np.diff(values[support]) / np.diff(support)
        if not ((slopes > 0).all() or (slopes < 0).all()):
            continue
        if abs(slopes).max() <= slope_ratio * abs(slopes).min():
            out[a:b] = np.linspace(values[a - 1], values[b], b - a + 2)[1:-1]
    return out


def masking_trials(poses, boxes, measure, reference, block_sizes, bridge):
    """Mask known observations, comparing recovery to that same unmasked trace."""
    samples, phases, _, report = reference
    side = report["side"]
    targets = {}
    for phase in phases.itertuples():
        targets[(phase.start_frame + phase.end_frame) // 2] = "sweep"
        for f in (phase.start_frame, phase.end_frame):
            targets[f] = samples.turn.iloc[f - 1]
    trials = []

    def isolated_bridge(values, clean, visibility, fps, lo, hi):
        # Leave naturally occurring gaps identical to the reference. Otherwise
        # an unrelated recovery elsewhere can obscure the artificial mask.
        candidate = bridge(values, clean, visibility, fps)
        out = values.copy()
        out[lo:hi] = candidate[lo:hi]
        return out

    def record(method, result, context):
        trials.append(
            dict(
                **context,
                method=method,
                bridged_frames=result[3]["bridged_frames"],
                **compare(reference, result),
            )
        )

    for frame, kind in sorted(targets.items()):
        for length in block_sizes:
            a = frame - 1 - length // 2
            b = a + length
            if a < 1 or b >= len(samples) or not samples.pair_observed.iloc[a - 1 : b + 1].all():
                continue
            add = partial(record, context=dict(frame=int(frame), kind=kind, first=a + 1, last=b))

            local = partial(isolated_bridge, lo=a, hi=b)
            masked = poses.copy()
            masked.loc[masked.index[a:b], side + "_ankle_visibility"] = 0.0
            add("direct", measure(masked, boxes))
            add("candidate_bridge", measure(masked, boxes, bridge=local))
            if kind != "sweep":
                mark = dict(side=side, frame=int(frame), kind=kind, source="simulated_timing")
                add("known_turn", measure(masked, boxes, marks=[mark]))
            masked.loc[masked.index[a:b], side + "_hip_visibility"] = 0.0
            add("pose_outage", measure(masked, boxes))
            conflict = boxes.copy()
            conflict.loc[conflict.index[a:b], "merged"] = True
            add("overlap", measure(poses, conflict, bridge=local))
            other = "right" if side == "left" else "left"
            swapped = poses.copy()
            if all(
                other + "_" + j + "_" + axis in poses
                for j in ("hip", "ankle")
                for axis in ("x", "y", "visibility")
            ):
                for name in ("hip", "ankle"):
                    for axis in ("x", "y", "visibility"):
                        suffix = "_" + name + "_" + axis
                        swapped.loc[swapped.index[a:b], side + suffix] = (
                            poses[other + suffix].iloc[a:b].values
                        )
                add("side_swap", measure(swapped, boxes))
    return trials


def label_errors(poses, labels, visible, eligible, size, side):
    """Pixel errors and adjacent changes in error, with separate availability counts."""
    result = {}
    residuals = []
    for suffix in ("hip", "ankle", "foot_index", "knee", "wrist", "index", "shoulder"):
        name = side + "_" + suffix
        x, y, _ = joint(poses, name)
        tx, ty, tv = joint(labels, name)
        known = eligible & np.isfinite(tx) & np.isfinite(ty)
        if not known.any() and not (eligible & (tv == 0)).any():
            continue
        supported = known & visible[name]
        diff = np.column_stack((x - tx, y - ty)) * size
        diff[~supported] = np.nan
        distance = np.linalg.norm(diff, axis=1)
        steps = np.linalg.norm(np.diff(diff, axis=0), axis=1)
        result[suffix] = dict(
            labelled=int(known.sum()),
            measured=int(supported.sum()),
            false_visible=int((visible[name] & (tv == 0)).sum()),
            mean_px=mean(distance),
            median_px=float(np.nanmedian(distance)) if supported.any() else None,
            labelled_steps=int((known[1:] & known[:-1]).sum()),
            adjacent_steps=int(np.isfinite(steps).sum()),
            step_error_px=mean(steps),
        )
        if suffix in ("hip", "ankle"):
            residuals.extend(steps[np.isfinite(steps)])
    return result, mean(residuals)


def load_labels(path, count):
    labels = pd.read_csv(path)
    if labels.frame.duplicated().any() or not labels.frame.isin(range(1, count + 1)).all():
        raise ValueError(f"Invalid or duplicate label frame in {path}.")
    return labels.set_index("frame").reindex(range(1, count + 1)).copy().reset_index()


class Evaluation:
    """Immutable interval, side, calibration and labels throughout a comparison."""

    def __init__(self, name, settings, whole=False, *, events_dir="data/events", labels_dir="data/labels"):
        self.name = Path(name).stem
        self.out = Path("out") / self.name
        self.video = str(Path("data/normalized") / (self.name + ".mp4"))
        track = self.out / "boxes.csv"
        labels = Path(groundtruth.labels_path(self.video, str(labels_dir)))
        for path in (Path(self.video), track, labels):
            if not path.is_file():
                raise SystemExit(f"Missing {path}. Evaluation needs a normalized clip, track and labels.")
        self.size = frames.frame_size(self.video)
        self.rate = frames.fps(self.video, default=np.nan)
        count = frames.frame_count(self.video)
        if not np.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("Evaluation requires a measured frame rate.")
        self.boxes = pd.read_csv(track, float_precision="round_trip")
        self.labels = load_labels(labels, count)
        validate_pose_frames(self.labels, self.boxes)
        self.source = dict(
            clip=self.name,
            video=fingerprint(self.video),
            track=fingerprint(track),
            labels=fingerprint(labels),
            fps=self.rate,
            scope="whole" if whole else "eligible",
        )
        self.events = {}
        self.options = {}
        self.eligible = np.ones(count, bool)
        self.cal = None
        if not whole:
            event = Path(events_dir) / (self.name + ".json")
            geometry = Path("data/calibrations") / (self.name + ".json")
            if not event.is_file() or not geometry.is_file():
                raise SystemExit(f"{self.name} needs per-clip calibration and wall/interval inputs from run.")
            self.events = read_json(event)
            if self.events.get("video_sha256") != self.source["video"]:
                raise SystemExit("Evaluation interval belongs to another video.")
            self.cal = Calibration.load(geometry)
            if self.cal.frame_size != self.size or (
                self.cal.video and Path(self.cal.video.replace("\\", "/")).stem != self.name
            ):
                raise SystemExit("Evaluation calibration belongs to another clip or size.")
            self.options = measurement_options(self.events, settings)
            self.eligible, _, _ = interval(
                count,
                self.rate,
                self.events["departure"],
                self.options["guard_s"],
                self.options["start_frame"],
                self.options["end_frame"],
            )
            self.source.update(calibration=fingerprint(geometry), events=fingerprint(event))
        labelled = {
            s: int(np.isfinite(joint(self.labels, s + "_hip")[0][self.eligible]).sum())
            for s in ("left", "right")
        }
        self.side = self.options.get("side") or max(labelled, key=labelled.get)
        if not labelled[self.side]:
            raise SystemExit(f"{self.name} needs {self.side} hip labels within the measurement interval.")
        self.options["side"] = self.side
        self.source["options"] = self.options
        # One constant image scale for every setting, including hard frames.
        self.scale = groundtruth.body_length(groundtruth.read_labels(labels, *self.size))
        if not self.scale:
            self.scale = float(self.boxes.box_w.median())
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Missing reference body scale.")
        self.reference = self.measure(self.labels, self.boxes) if self.cal else None

    def read_poses(self, path=None):
        csv = Path(path) if path else self.out / "poses.csv"
        receipt = read_json(csv.with_suffix(".json"))
        if (
            receipt.get("video_sha256") != self.source["video"]
            or receipt.get("boxes_sha256") not in (None, self.source["track"])
            or receipt.get("csv_sha256") != fingerprint(csv)
        ):
            raise SystemExit("Pose receipt does not match evaluation inputs.")
        return pd.read_csv(csv), receipt

    def measure(self, poses, boxes, **kwargs):
        return measure_kicks(
            poses, boxes, self.cal, self.rate, self.events["departure"], **self.options, **kwargs
        )

    def assess(self, poses, *, smoothing_s=0.08, visibility=DEFAULT_VISIBILITY_THRESHOLD):
        coverage, _, visible, clean = observations(poses, self.boxes, self.eligible, visibility, self.side)
        labels, step = label_errors(poses, self.labels, visible, self.eligible, self.size, self.side)
        x, y, _ = joint(poses, self.side + "_hip")
        u, v, _ = joint(poses, self.side + "_ankle")
        dx, dy = camera_path(self.boxes)
        pair = clean & visible[self.side + "_hip"] & visible[self.side + "_ankle"]
        # Sparse-label proxy only. Report both absolute hip motion and changing leg vector.
        motion = np.column_stack(
            (x * self.size[0] - dx, y * self.size[1] - dy, (u - x) * self.size[0], (v - y) * self.size[1])
        )
        motion[~pair] = np.nan
        curvature = np.linalg.norm(np.diff(motion, n=2, axis=0), axis=1)
        gaps = [int(b - a) for a, b in runs(self.eligible & ~pair)]
        stats = dict(
            coverage=coverage,
            labels=labels,
            body_scale_px=self.scale,
            adjacent_label_error_px=step,
            second_difference_px=mean(curvature),
            supported_triplets=int(np.isfinite(curvature).sum()),
            gap_frames=gaps,
        )
        if self.cal:
            result = self.measure(poses, self.boxes, smoothing_s=smoothing_s, visibility=visibility)
            _, phases, cycles, report = result
            stats.update(
                possible_side_swap_steps=report["possible_side_swap_steps"],
                comparable_side_steps=report["comparable_side_steps"],
                centered_speed_frames=report["centered_speed_frames"],
                phases=len(phases),
                cycles=len(cycles),
                matched_lags=report["matched_lags"],
                supported_delta_v=int(cycles.delta_v_m_s.count()),
            )
            stats["derived"] = compare(self.reference, result, labels_only=True)
            stats["derived_loss"] = derived_loss(self.reference, stats["derived"])
        return stats


def association(tables, predictors, added):
    """Whole-clip cross-validation on identical complete cases, always retrospective."""
    data = pd.concat(tables, ignore_index=True)
    data = data.dropna(subset=[*predictors, *added, "delta_v_m_s"])
    folds = []
    for clip in data["clip"].unique():
        train, test = data[data["clip"] != clip], data[data["clip"] == clip]
        if len(train) <= len(predictors) + len(added) + 1:
            continue
        losses = {}
        for key, cols in [("baseline", predictors), ("augmented", [*predictors, *added])]:
            x = np.column_stack((np.ones(len(train)), train[cols].to_numpy(float)))
            if np.linalg.matrix_rank(x) < x.shape[1]:
                break
            beta = np.linalg.lstsq(x, train.delta_v_m_s.to_numpy(float), rcond=None)[0]
            y = beta[0] + test[cols].to_numpy(float) @ beta[1:]
            losses[key] = error(y, test.delta_v_m_s)
        if "augmented" in losses:
            folds.append(
                dict(
                    clip=clip,
                    **losses,
                    mae_reduction_m_s=losses["baseline"]["mae"] - losses["augmented"]["mae"],
                )
            )
    return dict(
        complete_cases=len(data),
        folds=folds,
        predictors=predictors,
        added=added,
        status="exploratory" if folds else "insufficient_independent_clips_or_rank",
    )


ENTRY = ["entry_hip_speed_m_s", "entry_hip_depth_m"]
RHYTHM = ["frequency_hz", "kick_size_m"]


def lag_association(tables):
    return association(tables, ENTRY + RHYTHM, ["hip_ankle_lag_fraction"])


def validate(args):
    settings = read_json(Path(args.settings))
    study = dict(clips={}, experimental=True)
    tables = []
    seen = set()
    for name in args.clips:
        clip = Evaluation(name, settings, args.whole_clip)
        if clip.source["video"] in seen:
            raise SystemExit("Select each distinct recording only once.")
        seen.add(clip.source["video"])
        poses, receipt = clip.read_poses(args.poses)
        item = dict(source=clip.source, receipt=receipt, baseline=clip.assess(poses))
        study["clips"][clip.name] = item
        if clip.cal:
            result = clip.measure(poses, clip.boxes)
            tables.append(result[2].assign(clip=clip.name))
            item["sensitivity"] = [
                dict(smoothing_s=w, visibility=v, metrics=clip.assess(poses, smoothing_s=w, visibility=v))
                for w in args.windows
                for v in args.visibility
            ]
            if args.mask:
                rule = dict(
                    limit_s=args.bridge_seconds,
                    min_visibility=args.bridge_visibility,
                    slope_ratio=args.slope_ratio,
                )
                bridge = partial(sweep_bridge, **rule)
                item["bridge_proposal"] = rule
                recovered = clip.measure(poses, clip.boxes, bridge=bridge)
                item["real_gaps"] = dict(
                    bridged_frames=recovered[3]["bridged_frames"],
                    phases=len(recovered[1]),
                    cycles=len(recovered[2]),
                    labelled_errors=compare(clip.reference, recovered, labels_only=True),
                    change_from_direct=compare(result, recovered),
                )
                item["reviewed"] = compare(
                    clip.reference,
                    clip.measure(poses, clip.boxes, marks=clip.events.get("turns", [])),
                    labels_only=True,
                )
                item["masked"] = masking_trials(poses, clip.boxes, clip.measure, result, args.mask, bridge)
                item["masked_reference"] = "unmasked_model_self_consistency"
                if len(clip.reference[1]):
                    item["masked_labels"] = masking_trials(
                        clip.labels, clip.boxes, clip.measure, clip.reference, args.mask, bridge
                    )
        c = item["baseline"]["coverage"]
        print(
            f"{name} ({clip.source['scope']}, {clip.side}) / {c['interval_frames']} frames: "
            f"{c['pose_frames']} poses, {c['observed_pair_frames']} pairs, "
            f"{c['hip_and_ankle_frames']} usable pairs."
        )
    if tables:
        study["rhythm_size_association"] = association(tables, ENTRY, RHYTHM)
        study["lag_association"] = lag_association(tables)
    path = Path("out/validation") / (digest(study)[:16] + ".json")
    write_json(path, study)
    print(f"Saved {path}")
    return study
