"""Cross-clip calibration diagnostic on frozen pilots. No search or production changes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import confidence_fit as cf, mode_inference
from .cache import fingerprint, write_json
from .calibration import series_world_x
from .observations import clean_track, filtered
from .pose_cache import ROOT, project, threshold
from .pose_experiment import BASE, loss, write_csv
from .reconstruction import Trajectories, compare

MODELS = {"constant": ("constant", 1), "sqrt": ("parametric", .5),
          "linear": ("parametric", 1), "square": ("parametric", 2),
          "bins": ("empirical", 1)}


def metric_paths(tr, observed, points, *, fill, distal="foot_index"):
    """Convert camera-corrected pixel estimates. Keep the normal hip X filter on observed runs."""
    paths = observed.copy()
    d = tr.data
    for part, pixel in zip((*cf.PARTS[:-1], distal), points):
        key = part if part == "nose" else d.side+"_"+part
        if key not in observed:
            continue
        x, y = pixel.T
        path = np.column_stack((series_world_x(d.cal, x, y), d.cal.depth(x, y)))
        measured = np.isfinite(observed[key]).all(axis=1)
        if not np.array_equal(measured & np.isfinite(path).all(axis=1), measured):
            raise ValueError("Lost an accepted observation")
        if key == tr.hip:
            original_runs = np.where(measured, path[:, 0], np.nan)
            path[measured, 0] = filtered(original_runs, d.rate)[measured]
        if not fill:
            path[~measured] = np.nan
        paths[key] = path
    return paths


def diagnostic(model, errors):
    var = model.predict(errors)*errors.scale.to_numpy()[:, None]**2
    delta = errors[["dx", "dy"]].to_numpy()
    sigma = np.sqrt(var)
    nll = .5*(np.log(2*np.pi*var) + delta**2/var)
    return dict(n=len(delta), nll_px=float(nll.mean()), within_sd=float((abs(delta) <= sigma).mean()),
                rms_px=float(np.sqrt((delta**2).sum(axis=1).mean())),
                predicted_rms_px=float(np.sqrt(var.sum(axis=1).mean()))), sigma


def score(folder, name, tr, stats, observed, prediction):
    cfg = tr.data.reference
    metrics, tables = compare(tr.times, tr.truth, observed, prediction, tr.hip, tr.direction, True)
    result = loss(dict(estimates={"trial": metrics}, gaps=stats["gaps"]), "trial", cfg["scales"],
                  cfg["lambda_gap"], cfg["tau"])
    write_json(folder/name/"loss.json", dict(**result, metrics=metrics))
    for file, rows in zip(("positions", "speeds"), tables):
        # "source" records pre-filter support. A fitted value is always an estimate.
        write_csv(folder/name/(file+".csv"), rows.rename(columns={"source": "support"}).assign(method=name))
    p, s = result["position"], result["speed"]
    return dict(method=name, x_m=metrics["x"]["supported_rmse"], depth_m=metrics["depth"]["supported_rmse"],
                position_m=p["supported_rmse"], speed_m_s=s["supported_rmse"],
                measured=p["observed"], filled=p["reconstructed"], speed_intervals=s["observed"],
                recovered_intervals=s["reconstructed"], coverage=result["coverage"], error=result["error"],
                gap=result["gap_penalty"], loss=result["loss"])


def evaluate(d, raw, poses, table, errors, train, folder):
    times = raw["time_s"]
    limit = d.reference["limit_s"]
    tr = Trajectories(d, times, methods=("direct", "linear"))
    stats, paths = tr.paths(threshold(poses, raw["presence"], BASE[0]), BASE[1], limit)
    observed = paths["direct"]
    results = [score(folder, k, tr, stats, observed, p) for k, p in paths.items()]
    clean = d.eligible & clean_track(d.boxes)
    diagnostics, models = [], {}
    errors = errors.copy()
    for k, (mode, power) in MODELS.items():
        model = cf.Calibration.fit(train, mode, power)
        summary, sigma = diagnostic(model, errors)
        errors[[k+"_sx_px", k+"_sy_px"]] = sigma
        diagnostics.append(dict(model=k, **summary))
        models[k] = dict(mode=mode, power=power, fits={p: a.tolist() for p, a in model.models.items()})
        variance = model.predict(table)
        options = [(True, 0.)]
        if k in ("constant", "linear", "bins"):
            options.append((False, 0.))
        if k in ("linear", "bins"):
            options.append((True, cf.ANATOMY))
        for soft, weight in options:
            name = k+("_soft" if soft else "_hard")+("_anatomy" if weight else "")
            points = cf.smooth(table, times, clean, variance, soft=soft, anatomy=weight, limit=limit)
            points *= table.scale.iat[0]
            xy = points.reshape(-1, 2)
            trajectory = table[["frame", "key", "trusted", "valid"]].copy()
            trajectory["x_px"] = xy[:, 0] + np.tile(tr.dx, len(cf.PARTS))
            trajectory["y_px"] = xy[:, 1] + np.tile(tr.dy, len(cf.PARTS))
            trajectory["input_used"] = (np.isfinite(xy).all(axis=1) &
                                        (table.valid if soft else table.trusted))
            trajectory["source"] = np.where(table.trusted, "smoothed",
                                             np.where(np.isfinite(xy[:, 0]), "gap", "unsupported"))
            write_csv(folder/name/"trajectory.csv", trajectory)
            for fill in (False, True):
                fit = metric_paths(tr, observed, points, fill=fill, distal=table.part.iat[-1])
                tag = name if fill else name+"_matched"
                results.append(score(folder, tag, tr, stats, observed, fit))
    write_csv(folder/"raw-errors.csv", errors)
    write_csv(folder/"features.csv", table)
    write_csv(folder/"calibration.csv", pd.DataFrame(diagnostics))
    write_csv(folder/"results.csv", pd.DataFrame(results))
    write_json(folder/"models.json", models)
    print(d.name, flush=True)
    print(pd.DataFrame(diagnostics).round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(results).round(5).to_string(index=False), flush=True)


def run(args):
    if len(set(args.clips)) < 2 or len(set(args.clips)) != len(args.clips) or args.preview:
        raise ValueError("Use at least two distinct calibrated clips.")
    pilots, sources = {}, {}
    for name in args.clips:
        d, raw, _ = mode_inference.inputs(args, name)
        poses = project(raw, d.turn, d.size)
        table = cf.features(d, raw, poses)
        errors = cf.labeled_errors(d, table)
        if errors.empty or any(x["video"] == d.source["video"] for x in sources.values()):
            raise ValueError("Need distinct videos with labeled raw predictions.")
        pilots[name] = d, raw, poses, table, errors
        sources[name] = dict(**d.source, raw=d.control)
    for name, pilot in pilots.items():
        folder = args.out/name/"confidence"
        training = [k for k in pilots if k != name]
        train = pd.concat([pilots[k][-1] for k in training], ignore_index=True)
        evaluate(*pilot, train, folder)
        write_json(folder/"recipe.json", dict(sources=sources, training=training, evaluation=name,
                   thresholds=BASE, anatomy=cf.ANATOMY, implementation=fingerprint(__file__),
                   model_code=fingerprint(cf.__file__), reference=pilot[0].reference["scales"]))


if __name__ == "__main__":
    parser = mode_inference.parser()
    parser.set_defaults(out=ROOT/"reliability")
    run(parser.parse_args())
