"""Nested crop/threshold search with frozen references. Isolated from 'run' and 'tune-pose'."""

from __future__ import annotations

from contextlib import ExitStack
from itertools import product
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from .cache import atomic_target, digest, fingerprint, read_json, write_json
from .landmarks import DEFAULT_VISIBILITY_THRESHOLD
from .pose_cache import ROOT, VERTICAL, PredictionCache, project, threshold
from .pose_extraction import DEFAULT_MIN_PRESENCE
from .pose_tuning import WEIGHTS, objective
from .reconstruction import AXES, ESTIMATORS, Trajectories, masked_points
from .search import GRID, INITIAL, propose, propose_point
from .validation import Evaluation
from .workflow import model_settings

BASE = (DEFAULT_MIN_PRESENCE, DEFAULT_VISIBILITY_THRESHOLD)
START = [(*p, 0.0) for p in INITIAL] + [(*INITIAL[0], v) for v in (-0.08, 0.08)]
SPACE = [(*p, v) for p in GRID for v in VERTICAL]
METRICS = ("position", "speed")


def reference(baseline, multiple):
    """Pool production residuals once, only on training clips, before tuning."""
    result = {}
    for key in METRICS:
        rows = [c["estimates"]["direct"][key] for c in baseline.values()]
        total = sum(r["total"] for r in rows)
        missing = sum(r["unsupported"] for r in rows)
        sse = sum(r["sse"] for r in rows)
        if total <= missing or sse <= 0:
            raise ValueError(f"A positive, supported production {key} RMSE is needed for normalization.")
        cost = multiple * sqrt(sse / (total - missing))
        result[key] = dict(missing_cost=cost, baseline_rmse=sqrt((sse + missing * cost**2) / total))
    return result


def loss(stats, method, scales, weight, tau):
    """Keep actual and missing-cost-adjusted RMSE separate, even for failed trials."""
    scores = {}
    for key in METRICS:
        r = stats["estimates"][method][key]
        fixed = scales[key]
        value = sqrt((r["sse"] + r["unsupported"] * fixed["missing_cost"] ** 2) / r["total"])
        scores[key] = dict(**r, rmse=value, normalized=value / fixed["baseline_rmse"])
    rms = sqrt(sum(s["normalized"] ** 2 for s in scores.values()) / 2)
    gap = stats["gaps"]
    distance = gap["mean_distance_s"]
    g = distance / tau if distance is not None else None
    penalty = weight * g if g is not None else None
    return dict(
        **scores,
        **gap,
        error=rms,
        G=g,
        gap_penalty=penalty,
        loss=rms + penalty if penalty is not None else None,
    )


def score(point, pair, clips, method, scales, weight, tau):
    by_clip = {name: loss(stats, method, scales, weight, tau) for name, stats in clips.items()}
    values = list(by_clip.values())
    feasible = all(s["two_thirds"] for s in values)
    hard = all(s["half_second"] for s in values)
    losses = [s["loss"] for s in values]
    return dict(
        crop=point,
        thresholds=pair,
        method=method,
        axes=AXES[method],
        clips=by_clip,
        feasible=feasible,
        hard_feasible=feasible and hard,
        min_coverage=min(s["coverage"] for s in values),
        loss=sum(losses) / len(values) if None not in losses else None,
    )


def best(rows, hard=False):
    gate = "hard_feasible" if hard else "feasible"
    return min((r for r in rows if r[gate]), key=lambda r: r["loss"], default=None)


def search(evaluate, trials, seed, pairs, scales, weight, tau, control_evaluate=None, *, joint=False):
    """Optimize both axes and thresholds inside each crop, or retain separate legacy arms."""
    methods = tuple(AXES) if joint else ESTIMATORS
    histories = {}
    baseline = control_evaluate or evaluate
    control = []
    for _ in range(trials):
        x, y = propose(control, seed=seed)
        trial = baseline((x, y, 0.0))
        control.append(dict(scale=x, shift=y, loss=trial["original_loss"]))
    histories["control"] = [(s["scale"], s["shift"], 0.0) for s in control]
    selected = min(control, key=lambda s: s["loss"])
    old = (selected["scale"], selected["shift"], 0.0)

    def assess(point, pair, method):
        return score(point, pair, evaluate(point)["grid"][pair], method, scales, weight, tau)

    winners = {
        arm: score(point, BASE, baseline(point)["grid"][BASE], "direct", scales, weight, tau)
        for arm, point in (("production", START[0]), ("control", old))
    }
    arms = ("joint", "maximin") if joint else (*ESTIMATORS, "maximin")
    for arm in arms:
        candidates = methods if arm in ("joint", "maximin") else (arm,)
        seen, values, deficits = [], [], []
        for step in range(trials):
            if step < len(START):
                point = START[step]
            else:
                # An infeasible point has no admissible loss. Give the GP a finite
                # target worse than any feasible value for acquisition only.
                worst = max((v for v in values if v is not None), default=0.0)
                guide = [v if v is not None else worst + 1 + d for v, d in zip(values, deficits)]
                point = propose_point(
                    seen, guide, SPACE, "maximin" if arm == "maximin" else "ei_mcmc", seed
                )
            seen.append(point)
            if arm == "maximin":
                evaluate(point)
                continue
            rows = [assess(point, pair, m) for pair in pairs for m in candidates]
            winner = best(rows)
            values.append(winner["loss"] if winner else None)
            deficits.append(max(0, 2 / 3 - max(row["min_coverage"] for row in rows)))
        histories[arm] = seen
        if joint:
            key = "maximin_joint" if arm == "maximin" else arm
            winners[key] = best(assess(p, pair, m) for p in seen for pair in pairs for m in methods)
        else:
            for method in candidates:
                key = "maximin_" + method if arm == "maximin" else arm
                winners[key] = best(assess(p, pair, method) for p in seen for pair in pairs)
    return dict(histories=histories, original_control=control, selected=winners, methods=methods)


def evaluate_crop(bank, point, pairs, limit, weights, control=False):
    """One raw inference per spatial setting and clip. Cross both thresholds offline."""
    result = dict(grid={pair: {} for pair in pairs}, files={}, controls={})
    for cache, trajectories in bank:
        data = cache.data
        raw, path = cache.get(point)
        result["files"][data.name] = dict(path=str(path), sha256=fingerprint(path))
        table = project(raw, cache.turn, data.size)
        for p in sorted(set(pair[0] for pair in pairs)):
            poses = threshold(table, raw["presence"], p)
            if control and p == BASE[0]:
                result["controls"][data.name] = objective(data.assess(poses), weights)
            for pair in pairs:
                if pair[0] == p:
                    stats, _ = trajectories.evaluate(poses, pair[1], limit)
                    result["grid"][pair][data.name] = stats
    if control:
        result["original_loss"] = float(np.mean([r["loss"] for r in result["controls"].values()]))
    return result


def saved_evaluator(folder, bank, pairs, limit, weights):
    """Atomic sufficient statistics per crop, reusable across acquisition arms and resumes."""
    memory = {}

    def evaluate(point):
        if point in memory:
            return memory[point]
        path = folder / "crops" / (digest(point)[:20] + ".json")
        result = read_json(path) if path.is_file() else None
        if (
            result
            and tuple(result["point"]) == point
            and all(
                Path(f["path"]).is_file() and fingerprint(f["path"]) == f["sha256"]
                for f in result["files"].values()
            )
        ):
            result["grid"] = {tuple(r["thresholds"]): r["clips"] for r in result["grid"]}
        else:
            print(f"Evaluating crop {point}", flush=True)
            result = evaluate_crop(bank, point, sorted(set(pairs) | {BASE}), limit, weights, control=True)
            grid = [dict(thresholds=k, clips=v) for k, v in result["grid"].items()]
            write_json(path, {**result, "point": point, "grid": grid})
        memory[point] = result
        return result

    return evaluate


def write_csv(path, frame):
    with atomic_target(path) as tmp:
        frame.to_csv(tmp, index=False)


def summarize(folder, result, evaluate, pairs, scales, args, control_evaluate=None):
    """Matched comparisons and post-hoc sensitivity on the same evaluated candidates."""
    histories = result["histories"]
    points = list(dict.fromkeys(p for arm, history in histories.items()
                               if arm != "control" or control_evaluate is None for p in history))
    baseline = (control_evaluate or evaluate)(START[0])["grid"][BASE]
    result["unique_crops"] = len(points)
    sensitivity, rows = [], []
    for method in result["methods"]:
        for multiple in sorted({1.0, 2.0, 3.0, args.missing_cost}):
            fixed = reference(baseline, multiple)
            ratios = {args.gap_weight / args.tau}
            if multiple == args.missing_cost:
                ratios.update([0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
            for ratio in sorted(ratios):
                options = [
                    score(
                        point,
                        pair,
                        evaluate(point)["grid"][pair],
                        method,
                        fixed,
                        ratio * args.tau,
                        args.tau,
                    )
                    for point in points
                    for pair in pairs
                ]
                for hard in (False, True):
                    winner = best(options, hard)
                    sensitivity.append(
                        dict(
                            method=method,
                            missing_multiple=multiple,
                            lambda_over_tau=ratio,
                            hard=hard,
                            tested=len(options),
                            feasible=sum(o["hard_feasible" if hard else "feasible"] for o in options),
                            winner=winner,
                        )
                    )
        for point in points:
            for pair in pairs:
                clips = evaluate(point)["grid"][pair]
                candidate = score(point, pair, clips, method, scales, args.gap_weight, args.tau)
                for name, terms in candidate["clips"].items():
                    counts = clips[name]["counts"]
                    rows.append(
                        dict(
                            scale=point[0],
                            horizontal=point[1],
                            vertical=point[2],
                            presence=pair[0],
                            visibility=pair[1],
                            method=method,
                            x_method=AXES[method][0],
                            depth_method=AXES[method][1],
                            **{axis + "_supported_rmse": clips[name]["estimates"][method][axis]["supported_rmse"]
                               for axis in ("x", "depth")},
                            clip=name,
                            mean_loss=candidate["loss"],
                            feasible=candidate["feasible"],
                            **{
                                k: counts[k]
                                for k in (
                                    "interval_frames",
                                    "pose_frames",
                                    "observed_pair_frames",
                                    "hip_and_ankle_frames",
                                )
                            },
                            **{k: v for k, v in terms.items() if k not in METRICS},
                            **{f"{k}_{field}": v for k in METRICS for field, v in terms[k].items()},
                        )
                    )
    write_json(folder / "sensitivity.json", sensitivity)
    components = pd.DataFrame(rows)
    write_csv(folder / "components.csv", components)
    # One row per configuration regardless of how many clips were scored.
    unique = components.drop_duplicates(
        ["method", "scale", "horizontal", "vertical", "presence", "visibility"]
    ).copy()
    unique["eligible_loss"] = unique.mean_loss.where(unique.feasible)
    summary = unique.groupby(["method", "presence", "visibility"]).agg(
        evaluated=("feasible", "size"),
        feasible=("feasible", "sum"),
        best_loss=("eligible_loss", "min"),
        median_loss=("eligible_loss", "median"),
    )
    write_csv(folder / "thresholds.csv", summary.reset_index())


def audit(folder, bank, selected, scales, args, controls=None):
    """Re-evaluate only frozen settings. Pair each comparison on common supported labels."""
    results = {}
    for i, (cache, trajectories) in enumerate(bank):
        d = cache.data
        tables = {}
        if controls:
            write_csv(folder / d.name / "crop-guidance.csv", cache.guide)
        for arm, winner in selected.items():
            if not winner:
                continue
            point, pair, method = tuple(winner["crop"]), winner["thresholds"], winner["method"]
            use_pilot = bool(controls) and arm in ("production", "control")
            source = controls[i][0] if use_pilot else cache
            key = (use_pilot, point, *pair)
            if key not in tables:
                raw, path = source.get(point)
                poses = threshold(project(raw, cache.turn, d.size), raw["presence"], pair[0])
                stats, details = trajectories.evaluate(poses, pair[1], args.bridge_seconds, details=True)
                tables[key] = stats, details, str(path)
            stats, details, path = tables[key]
            report = dict(
                raw=path,
                counts=stats["counts"],
                spectrum=stats["spectrum"],
                paired_estimators={
                    m: loss(stats, m, scales, args.gap_weight, args.tau) for m in trajectories.methods
                },
            )
            trajectory, speed = details[method]
            base = tables[(bool(controls), START[0], *BASE)][1]["direct"]
            shared = {}
            for k, table, ref, cols, truth in [
                ("position", trajectory, base[0], ["x_m", "depth_m"], ["truth_x_m", "truth_depth_m"]),
                ("speed", speed, base[1], ["mean_m_s"], ["truth_mean_m_s"]),
            ]:
                actual = table[truth].to_numpy()
                errors = np.stack([t[cols].to_numpy() - actual for t in (ref, table)])
                ok = np.isfinite(errors).all(axis=(0, 2))
                rms = (
                    np.sqrt((errors[:, ok] ** 2).sum(axis=2).mean(axis=1)).tolist()
                    if ok.any()
                    else [None, None]
                )
                shared[k] = dict(n=int(ok.sum()), production=rms[0], candidate=rms[1])
            report["shared_with_production"] = shared
            report["selected"] = report["paired_estimators"][method]
            results.setdefault(d.name, {})[arm] = report
            trajectory = trajectory.assign(eligible=d.eligible[trajectory.frame.to_numpy() - 1])
            write_csv(folder / d.name / (arm + "-trajectory.csv"), trajectory)
            write_csv(folder / d.name / (arm + "-speed.csv"), speed)
    return results


def experiment(args):
    settings, model = model_settings(args)
    if not model or not Path(model).is_file():
        raise SystemExit("experiment-pose needs a tracked .task model file.")
    if not 1 <= args.trials <= len(GRID) or args.seed < 0:
        raise SystemExit(f"Use 1 to {len(GRID)} trials and a nonnegative seed.")
    if any(length < 1 for length in args.mask):
        raise SystemExit("Mask lengths must be positive frame counts.")
    if not all(0 <= v <= 1 for v in args.presence + args.visibility):
        raise SystemExit("Thresholds must be between zero and one.")
    if (
        not np.isfinite([args.tau, args.gap_weight, args.bridge_seconds, args.missing_cost]).all()
        or min(args.tau, args.bridge_seconds, args.missing_cost) <= 0
        or args.gap_weight < 0
    ):
        raise SystemExit("Use positive tau, bridge seconds and missing cost with nonnegative gap weight.")
    weights = {**WEIGHTS, **(settings.get("tuning_weights") or {})}
    if set(weights) != set(WEIGHTS) or any(not np.isfinite(v) or v <= 0 for v in weights.values()):
        raise SystemExit("Invalid original control weights.")
    pairs = sorted(set(product(args.presence, args.visibility)))
    methods = tuple(AXES) if args.joint_reconstruction else ESTIMATORS
    videos = [
        fingerprint(Path("data/normalized") / (Path(n).stem + ".mp4")) for n in args.clips + args.holdout
    ]
    if len(videos) != len(set(videos)):
        raise SystemExit("Use distinct videos throughout training and holdout.")

    with ExitStack() as stack:

        def prepare(names):
            for name in names:
                d = Evaluation(name, settings, events_dir=args.events_dir, labels_dir=args.labels_dir)
                cache = PredictionCache(d, Path(model), stack)
                yield cache, Trajectories(d, cache.times, methods=methods)

        def banks(names):
            original = list(prepare(names))
            if not args.guided_crop:
                return original, None
            guided = [(c.guided(START[0], args.guided_crop), t) for c, t in original]
            return guided, original

        bank, controls = banks(args.clips)
        code = {
            n: fingerprint(Path(__file__).with_name(n + ".py"))
            for n in (
                "pose_experiment",
                "reconstruction",
                "search",
                "observations",
                "validation",
                "calibration",
                "kicks",
                "landmarks",
                "workflow",
                "groundtruth",
            )
        }
        recipe = dict(
            version=1,
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            code=code,
            training=[dict(source=c.data.source, raw=c.recipe) for c, _ in bank],
            seed=args.seed,
            weights=weights,
            grid=pairs,
            tau=args.tau,
            gap_weight=args.gap_weight,
            missing_multiple=args.missing_cost,
            bridge_seconds=args.bridge_seconds,
            initial=START,
            reconstruction={m: AXES[m] for m in methods},
        )
        folder = ROOT / "studies" / digest(recipe)[:20]
        write_json(folder / "recipe.json", recipe)
        evaluate = saved_evaluator(folder, bank, pairs, args.bridge_seconds, weights)
        original = (saved_evaluator(folder / "control", controls, [BASE], args.bridge_seconds, weights)
                    if controls else None)
        scales = reference((original or evaluate)(START[0])["grid"][BASE], args.missing_cost)
        result = search(evaluate, args.trials, args.seed, pairs, scales, args.gap_weight, args.tau, original,
                        joint=args.joint_reconstruction)
        out = folder / f"budget-{args.trials}"
        result.update(scales=scales, recipe=digest(recipe), trials_per_arm=args.trials)
        summarize(out, result, evaluate, pairs, scales, args, original)
        write_json(out / "selection.json", result)
        result["training"] = audit(out / "training", bank, result["selected"], scales, args, controls)
        reviews = [(out / "training", bank, result["training"])]
        write_json(out / "report.json", result)
        print(f"Development report saved to {out}/report.json", flush=True)
        if args.mask:
            for cache, trajectories in controls or bank:
                raw, _ = cache.get(START[0])
                poses = threshold(project(raw, cache.turn, cache.data.size), raw["presence"], BASE[0])
                controls = masked_points(
                    trajectories, poses, BASE[1], args.bridge_seconds, sorted(set(args.mask))
                )
                write_csv(out / "training" / cache.data.name / "masked.csv", controls)
        if args.holdout:
            held, held_controls = banks(args.holdout)
            sources = [dict(source=c.data.source, raw=c.recipe) for c, _ in held]
            path = out / "holdout" / digest(sources)[:20]
            comparison = audit(path, held, result["selected"], scales, args, held_controls)
            reviews.append((path, held, comparison))
            write_json(
                path / "report.json",
                dict(
                    source=sources,
                    selection=digest(read_json(out / "selection.json")),
                    scales=scales,
                    holdout=comparison,
                ),
            )
            print(f"Frozen holdout report saved to {path}/report.json")
        from .experiment_review import render_reviews
        for root, datasets, reports in reviews:
            for cache, _ in datasets:
                render_reviews(root / cache.data.name, cache, result["selected"], reports[cache.data.name])
        return out
