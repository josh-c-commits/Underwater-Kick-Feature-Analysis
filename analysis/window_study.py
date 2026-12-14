"""Matched offline comparisons on the exact inputs of an existing guided experiment."""
from __future__ import annotations

import argparse
import inspect
from contextlib import ExitStack
from pathlib import Path
from importlib.metadata import version

import cv2
import numpy as np
import pandas as pd

from . import frames, stable_crop
from .cache import Records, atomic_target, digest, fingerprint, read_json, write_json
from .experiment_review import HEIGHT, WIDTH, Review
from .export import VideoOut
from .landmarks import LANDMARK_NAMES
from .observations import clean_track, joint
from .pose_cache import project, threshold
from .pose_experiment import BASE, loss, write_csv
from .stable_pose import infer
from .reconstruction import Trajectories
from .validation import Evaluation


def inputs(study, data, model):
    """Check that the older raw arrays still refer to precisely this recording and network."""
    selection = read_json(study / "selection.json")
    report = read_json(study / "report.json")
    source = read_json(study.parent / "recipe.json")["training"]
    results = report["training"].get(data.name)
    if results is None:
        for path in (study / "holdout").glob("*/report.json"):
            held = read_json(path)
            if data.name in held["holdout"] and held["selection"] == digest(selection):
                results, source = held["holdout"][data.name], held["source"]
                break
    if results is None or "direct" not in results:
        raise ValueError("Need a study with both production and direct predictions for this swim.")
    if not any(digest(s["source"]) == digest(data.source) for s in source):
        raise ValueError("Study inputs have changed. Refresh the original study first.")
    arrays, files = {}, {}
    for label, key in [("production", "production"), ("previous", "direct")]:
        path = Path(results[key]["raw"])
        record = read_json(path.with_suffix(".json"))
        recipe = record["recipe"]
        if (record["sha256"] != fingerprint(path) or recipe["video"] != data.source["video"]
                or recipe["track"] != data.source["track"] or recipe["model"] != fingerprint(model)
                or recipe["litert"] != version("ai-edge-litert") or recipe["opencv"] != cv2.__version__):
            raise ValueError(f"Stale comparison input at {path}")
        with np.load(path, allow_pickle=False) as raw:
            arrays[label] = dict(raw)
        files[label] = dict(path=str(path), sha256=record["sha256"], turn=recipe["turn"])
    pilot, old = arrays.values()
    if (files["production"]["turn"] != files["previous"]["turn"]
            or not np.array_equal(pilot["frame"], data.boxes.frame.to_numpy())
            or not np.array_equal(old["frame"], pilot["frame"])
            or not np.array_equal(old["time_s"], pilot["time_s"])):
        raise ValueError("Inconsistent orientation, frame indices or timestamps.")
    return selection, arrays, files


def geometry(data, raw, pilot_table):
    """Independent human clicks and pilot extremities have separate denominators."""
    boxes = raw["crop"]
    x, y, w, h = boxes.T
    valid = data.eligible & (w > 0)
    steps = valid[:-1] & valid[1:]
    changes = np.abs(np.diff(w))[steps] / w[:-1][steps]
    path = np.column_stack([x + w/2, y + h/2])
    shifts = np.linalg.norm(np.diff(path, axis=0), axis=1)[steps]
    peak = lambda a: float(a.max()) if a.size else None
    out = dict(
        width_median=float(np.median(w[valid])) if valid.any() else None,
        shift_max=peak(shifts), shift_p95=float(np.percentile(shifts, 95)) if shifts.size else None,
        shift_over20=int((shifts > 20).sum()), zoom_over10=int((changes > .10).sum()),
        max_zoom=peak(changes), crop_steps=int(steps.sum()))
    for prefix, table in [("label", data.labels), ("pilot", pilot_table)]:
        n = misses = 0
        for name in LANDMARK_NAMES:
            xx, yy, v = joint(table, name)
            xx, yy = xx * data.size[0], yy * data.size[1]
            ok = data.eligible & np.isfinite(xx) & np.isfinite(yy)
            if prefix == "pilot":
                ok &= ((v >= .5) & (xx >= 0) & (yy >= 0) & (xx < data.size[0]) & (yy < data.size[1]))
            missed = ok & ~((x <= xx) & (xx < x+w) & (y <= yy) & (yy < y+h))
            if prefix == "label" or name.endswith(("_index", "_pinky", "_thumb")):
                n += int(ok.sum())
                misses += int(missed.sum())
        out[prefix + "_targets"] = n
        out[prefix + "_outside"] = misses
    return out


def score_set(d, raw, turn, scales, pair, folder=None):
    pose = project(raw, turn, d.size)
    traj = Trajectories(d, raw["time_s"])
    table = threshold(pose, raw["presence"], pair[0])
    stats, details = traj.evaluate(table, pair[1], .25, details=True)
    terms = loss(stats, "direct", scales, 1., .5)
    c = stats["counts"]
    p, s = details["direct"]
    if folder:
        write_json(folder / "scores.json", dict(thresholds=pair, estimates=stats, direct=terms))
        write_csv(folder / "positions.csv", p)
        write_csv(folder / "speeds.csv", s)
    fields = dict(presence=pair[0], visibility=pair[1], eligible=c["interval_frames"],
                  poses=c["pose_frames"], pairs=c["observed_pair_frames"],
                  clean_pairs=c["hip_and_ankle_frames"], clean_hips=c["hip_frames"],
                  clean_frames=int((clean_track(d.boxes) & d.eligible).sum()))
    for key in ("coverage", "half_second", "two_thirds", "max_spacing_s", "G", "error", "loss"):
        fields[key] = terms[key]
    for key in ("position", "speed"):
        fields.update({key+"_"+k: v for k, v in terms[key].items()})
    return fields, (p, s)


def common(before, after):
    result = {}
    for k, ref, new, cols in (("position", before[0], after[0], ["x_m", "depth_m"]),
                              ("speed", before[1], after[1], ["mean_m_s"])):
        target = ["truth_" + key for key in cols]
        if not ref[target].equals(new[target]):
            raise ValueError("Targets changed across paired evaluation")
        err = np.stack([(t[cols].to_numpy() - t[target].to_numpy()) for t in [ref, new]])
        mask = np.isfinite(err).all(axis=(0, 2))
        result[k+"_common"] = int(mask.sum())
        for i, key in enumerate(["before", "after"]):
            result[k+"_"+key] = float(np.sqrt(np.mean(np.sum(err[i, mask]**2, axis=1)))) if mask.any() else None
    return result

def review(d, folder, turn, arrays, transforms, pairs, candidates):
    """Side-by-side comparison at matched source frames. Unscored tracks keep their colour."""
    pending = []
    records = Records(folder / "video-receipts.json")
    with ExitStack() as stack:
        for a, b in candidates:
            path = folder / b / "review.mp4"
            params = dict(source=d.source, turn=turn, labels=[a,b], code=digest(inspect.getsource(review)),
                          review=fingerprint(Path(__file__).with_name("experiment_review.py")),
                          inputs=[dict(thresholds=pairs[k], raw=digest_arrays(arrays[k]),
                                       correction=transforms[k][1]) for k in (a,b)])
            if records.current(b, params, [path]):
                continue
            panels = [Review(d, arrays[k], turn, pairs[k], k.replace("_"," ").upper()) for k in (a,b)]
            temp = stack.enter_context(atomic_target(path))
            writer = VideoOut(str(temp), 2 * WIDTH, HEIGHT, d.rate)
            stack.callback(writer.close)
            pending.append((b, params, path, panels, writer, [transforms[k][0] for k in (a,b)]))
        if pending:
            n = 0
            for n, image in frames.iter_frames(d.video):
                for _, _, _, panels, writer, corrections in pending:
                    writer.write(np.hstack([panel.draw(n - 1, fn(image) if fn else image)
                                            for panel, fn in zip(panels, corrections)]))
            if n != len(d.boxes):
                raise ValueError("Review frame count mismatch.")
    for name, params, path, *_ in pending:
        records.done(name, params, [path])


def digest_arrays(raw):
    import hashlib
    h = hashlib.sha256()
    for k in ("frame", "time_s", "crop", "presence", "image_tensor"):
        h.update(raw[k].tobytes())
    return h.hexdigest()


def compare_mild(d, folder, turn, arrays, transforms, scales, pilot_table, refs):
    """Follow up the mild color trial at production cutoffs with the same raw predictions."""
    destination = folder / "production-cutoffs"
    rows, common_rows = [], []
    pairs = {name: BASE for name in ("kalman", "mild", "compact_mild")}
    targets = {}
    for name, pair in pairs.items():
        metrics, targets[name] = score_set(d, arrays[name], turn, scales, pair, destination / name)
        rows.append(dict(clip=d.name, method=name, **metrics, **geometry(d, arrays[name], pilot_table)))
    for name, ref in (("kalman", targets["kalman"]), ("compact_mild", targets["compact_mild"]),
                      ("production", refs["production"]),
                      ("previous", refs["previous"]), ("mild_original_cutoffs", refs["mild"])):
        common_rows.append(dict(clip=d.name, baseline=name, candidate="mild",
                                **common(ref, targets["mild"])))
    write_csv(destination / "overview.csv", pd.DataFrame(rows))
    write_csv(destination / "matched.csv", pd.DataFrame(common_rows))
    write_json(destination / "recipe.json", dict(
        thresholds=BASE, parent="../recipe.json",
        predictions={k: dict(path=f"../{k}/raw.npz", sha256=fingerprint(folder / k / "raw.npz"))
                     for k in pairs}))
    review(d, destination, turn, arrays, transforms, pairs,
           [("kalman", "mild"), ("mild", "compact_mild")])


def run(args):
    model, study = args.model, args.study
    d = Evaluation(args.clip, read_json(args.settings))
    sel, arrays, sources = inputs(study, d, model)
    pilot, previous = arrays["production"], arrays["previous"]
    turn = sources["production"]["turn"]
    e = stable_crop.evidence(d.boxes, pilot, d.size, turn, d.rate)
    folder = study / "window-tests" / d.name
    plans = {}
    candidates = []
    for mode in ("centre", "size", "stable"):
        windows, report = stable_crop.plan(e, d.size, previous["crop"], mode)
        plans[mode] = windows
        write_csv(folder / mode / "windows.csv", report)
        candidates.append((dict(centre="previous", size="centre", stable="previous")[mode], mode))
    for mode in ("compact", "guarded", "protected"):
        plans[mode], report = stable_crop.plan(
            e, d.size, previous["crop"], margin=.06, hand_guard=mode == "guarded",
            protect_loss=mode == "protected",
        )
        write_csv(folder / mode / "windows.csv", report)
        candidates.append(("previous", mode))
    transforms = {key: (None, None) for key in [*arrays, *plans]}
    if args.stage != "stable":
        from . import reach_filter

        write_csv(folder / "length-mask.csv", reach_filter.masking_check(e, d.eligible))
        for mode, windows, report in reach_filter.variants(e, d.size, previous["crop"]):
            plans[mode] = windows
            transforms[mode] = (None, None)
            write_csv(folder / mode / "windows.csv", report)
            candidates.append(("compact", mode))
    implementation = {"stable": fingerprint(stable_crop.__file__), "runner": fingerprint(__file__)}
    if args.stage != "stable":
        implementation["reach_filter"] = fingerprint(reach_filter.__file__)
    if args.stage == "color":
        from . import color_trials

        implementation["color_trials"] = fingerprint(color_trials.__file__)
        for name, fn, params in color_trials.variants():
            plans[name] = plans["kalman"]
            transforms[name] = (fn, dict(params, code=implementation["color_trials"]))
            candidates.append(("kalman", name))
        # Separate the effects of the length estimate and the selected color mix.
        plans["compact_mild"] = plans["compact"]
        transforms["compact_mild"] = transforms["mild"]
        candidates.append(("compact", "compact_mild"))
    pair = tuple(sel["selected"]["direct"]["thresholds"])
    pairs = {name: pair for name in transforms}
    pairs["production"] = BASE
    arrays.update(infer(d, model, pilot, turn, folder, plans, transforms))
    pilot_table = threshold(project(pilot, turn, d.size), pilot["presence"], .3)
    rows, matched, refs, sensitivity = [], [], {}, []
    for name, raw in arrays.items():
        geo = geometry(d, raw, pilot_table)
        metrics, refs[name] = score_set(d, raw, turn, sel["scales"], pairs[name], folder / name)
        rows.append(dict(clip=d.name, method=name, **metrics, **geo))
        print(name, metrics["poses"], metrics["clean_pairs"], metrics["loss"],
              geo["zoom_over10"], geo["shift_over20"], geo["label_outside"], flush=True)
        for cut in sorted({pair, BASE, (.1,.5), (.3,.7)}):
            alt = metrics if cut == pairs[name] else score_set(d, raw, turn, sel["scales"], cut)[0]
            sensitivity.append(dict(clip=d.name, method=name, **alt))
    for i, name in enumerate(arrays):
        for prior in list(arrays)[:i]:
            matched.append(dict(clip=d.name, baseline=prior, candidate=name, **common(refs[prior], refs[name])))
    write_csv(folder / "overview.csv", pd.DataFrame(rows))
    write_csv(folder / "thresholds.csv", pd.DataFrame(sensitivity))
    write_csv(folder / "matched.csv", pd.DataFrame(matched))
    write_json(folder / "recipe.json", dict(stage=args.stage, source=d.source, pilot_files=sources,
               study=digest(sel), scales=sel["scales"], parameters=pairs, implementation=implementation,
               lambda_gap=1., tau=.5, limit_s=.25, estimator="direct"))
    # Bound simultaneous H.264 encoders and checkpoint each completed group.
    for end in range(len(candidates), 0, -3):
        review(d, folder, turn, arrays, transforms, pairs, candidates[max(0, end-3):end])
    if args.stage == "color":
        compare_mild(d, folder, turn, arrays, transforms, sel["scales"], pilot_table, refs)
    print(f"Verified input alignment and finished reviews in {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--study", required=True, type=Path, help="experiment-pose budget directory")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--settings", default="workflow.json", type=Path)
    parser.add_argument("--stage", choices=["stable", "kalman", "color"], default="stable")
    run(parser.parse_args())
