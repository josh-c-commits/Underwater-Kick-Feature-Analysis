"""Compare frozen LiteRT, MediaPipe IMAGE and VIDEO predictions. No production writes."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .analysis import camera_path
from .cache import atomic_target, fingerprint, write_json
from .mode_inference import inputs, parser, predictions
from .observations import clean_track, joint, observations, runs
from .pose_experiment import BASE, loss, write_csv
from .reconstruction import Trajectories, gaps

PRIMARY = ("litert", "image", "video")


def dropouts(times, rate, eligible, available):
    """Intervals of unavailable frames, including entry and exit. Durations use display time."""
    edges = np.r_[times, times[-1] + 1/rate]
    return [dict(first=int(a+1), last=int(b), frames=int(b-a), seconds=float(edges[b]-edges[a]))
            for a, b in runs(eligible & ~available)]


def jitter(poses, boxes, size, side, pair):
    """Existing validation proxy, before smoothing. Keep frame alignment for paired comparisons."""
    hip, ankle = [np.column_stack(joint(poses, side+"_"+k)[:2]) * size for k in ("hip", "ankle")]
    camera = np.column_stack(camera_path(boxes))
    motion = np.column_stack((hip-camera, ankle-hip))
    motion[~pair] = np.nan
    values = np.full(len(pair), np.nan)
    values[1:-1] = np.linalg.norm(np.diff(motion, n=2, axis=0), axis=1)
    return values


def average(values):
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if len(finite) else None


def outside_crop(poses, size, name):
    """Diagnostic only. Visibility and measurement eligibility stay defined in the full frame."""
    x, y, _ = joint(poses, name)
    offset = np.column_stack((x, y)) * size - poses[["box_x", "box_y"]].to_numpy()
    extent = poses[["box_w", "box_h"]].to_numpy()
    return np.any((offset < 0) | (offset >= extent), axis=1)


def residuals(tables):
    """One error per fixed ground-truth position or interval. Keep unsupported rows as NaN."""
    coords, speeds = tables
    target = coords.truth_x_m.notna() & coords.truth_depth_m.notna()
    return dict(position_m=np.hypot(coords.x_m-coords.truth_x_m,
                                    coords.depth_m-coords.truth_depth_m)[target].to_numpy(),
                speed_m_s=(speeds.mean_m_s-speeds.truth_mean_m_s).to_numpy())


def matched(errors, names):
    """Only score targets supported by every named method, without bridging detection gaps."""
    rows = {name: dict(arm=name, comparison="+".join(names)) for name in names}
    for key in errors[names[0]]:
        series = np.array([errors[name][key] for name in names])
        common = np.isfinite(series).all(axis=0)
        for name, values in zip(names, series):
            rows[name][key+"_n"] = int(common.sum())
            if key == "jitter_px":
                rows[name][key] = average(values[common])
            else:
                rows[name][key+"_rmse"] = float(np.sqrt(np.mean(values[common]**2))) if common.any() else None
    return list(rows.values())


def evaluate(data, times, tables, folder):
    """Report per-arm coverage, actual and cost-adjusted errors, and common-support metrics."""
    scores, errors, periods = [], {}, []
    availability = pd.DataFrame(dict(frame=data.boxes.frame, time_s=times, eligible=data.eligible,
                                     track_clean=clean_track(data.boxes)))
    tr = Trajectories(data, times) if data.cal is not None else None
    for arm, poses in tables.items():
        counts, detected, visible, clean = observations(poses, data.boxes, data.eligible, BASE[1], data.side)
        both = visible[data.side+"_hip"] & visible[data.side+"_ankle"]
        pair = clean & both
        curve = jitter(poses, data.boxes, data.size, data.side, pair)
        gap = gaps(times[data.eligible], pair[data.eligible])
        row = dict(clip=data.name, arm=arm, side=data.side, eligible=counts["interval_frames"],
                   poses=counts["pose_frames"], visible_pairs=int(both.sum()), clean_track=int(clean.sum()),
                   clean_pairs=int(pair.sum()), jitter_px=average(curve),
                   triplets=int(np.isfinite(curve).sum()), **gap)
        availability[arm+"_jitter_px"] = curve
        for key in ("nose", data.side+"_hip", data.side+"_ankle"):
            outside = clean & visible[key] & outside_crop(poses, data.size, key)
            availability[arm+"_"+key+"_outside_crop"] = outside
            row[key+"_outside_crop"] = int(outside.sum())
        for key, mask in (("pose", detected & data.eligible), ("visible_pair", both), ("clean_pair", pair)):
            availability[arm+"_"+key] = mask
            holes = dropouts(times, data.rate, data.eligible, mask)
            periods.extend(dict(clip=data.name, arm=arm, type=key, **item) for item in holes)
            row[key+"_gaps"] = len(holes)
            row[key+"_max_s"] = max((item["seconds"] for item in holes), default=0.)
            row[key+"_max_frames"] = max((item["frames"] for item in holes), default=0)
        errors[arm] = dict(jitter_px=curve)
        if tr is not None:
            cfg = data.reference
            stats, fits = tr.evaluate(poses, BASE[1], cfg["limit_s"], details=True)
            terms = loss(stats, "direct", cfg["scales"], cfg["lambda_gap"], cfg["tau"])
            errors[arm].update(residuals(fits["direct"]))
            for key in ("position", "speed"):
                row.update({key+"_"+k: v for k, v in terms[key].items()})
            row.update({k: terms[k] for k in ("G", "gap_penalty", "error", "loss")})
            write_json(folder / arm / "direct.json",
                       dict(loss=terms, counts=counts, joints=stats["estimates"]["direct"]["joints"]))
            for name, detail in zip(("positions", "speeds"), fits["direct"]):
                write_csv(folder / arm / (name+".csv"), detail)
        scores.append(row)
    control = availability.litert_clean_pair
    for row in scores:
        pair = availability[row["arm"]+"_clean_pair"]
        row.update(gained_vs_litert=int((pair & ~control).sum()),
                   lost_vs_litert=int((~pair & control).sum()))
    comparisons = []
    for names in (PRIMARY, *combinations(tables, 2), tuple(tables)):
        if all(k in tables for k in names):
            comparisons.extend(dict(clip=data.name, **r) for r in matched(errors, names))
    write_csv(folder / "availability.csv", availability)
    return scores, comparisons, periods


def timeline(folder, clips):
    """Show where tracking limits all methods, separate from the pose model's misses."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ("#008575", "#F5AE60", "#CED5DF")
    labels = ("Observed hip and ankle", "Missing joint or pose", "Track excluded")
    panels = [pd.read_csv(folder / clip / "availability.csv") for clip in clips]
    limit = int(np.ceil(max(p.time_s[p.eligible].max() + np.median(np.diff(p.time_s)) for p in panels)))
    fig, axes = plt.subplots(len(clips), 1, figsize=(11, 1.95*len(clips)+1.6), squeeze=False)
    fig.subplots_adjust(left=.12, right=.91, top=1-1.25/fig.get_figheight(),
                        bottom=.65/fig.get_figheight(), hspace=.75)
    fig.text(.035, 1-.36/fig.get_figheight(), "When each method found both joints",
             fontsize=17, weight="bold", color="#13293D")
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               loc="upper left", bbox_to_anchor=(.027, 1-.48/fig.get_figheight()),
               ncol=3, frameon=False, fontsize=10)
    for clip, table, ax in zip(clips, panels, axes[:, 0]):
        times = table.time_s.to_numpy()
        edges = np.r_[times, times[-1]+np.median(np.diff(times))]
        active = table.eligible.to_numpy()
        frames = table.frame[active]
        ax.set_title(f"{clip}     /     frames {frames.min()}–{frames.max()}", loc="left",
                     fontsize=11, weight="bold", color="#13293D", pad=7)
        for y, arm in enumerate(PRIMARY):
            pair = table[arm+"_clean_pair"].to_numpy()
            states = np.where(~table.track_clean, 2, np.where(pair, 0, 1))
            for k, color in enumerate(colors):
                spans = [(edges[a], edges[b]-edges[a]) for a, b in runs(active & (states == k))]
                ax.broken_barh(spans, (y-.38, .76), facecolors=color, linewidths=0, antialiased=False)
            ax.text(limit+.12, y, f"{pair[active].mean():.1%}", va="center", weight="bold", color="#13293D")
        ax.set(ylim=(2.5, -.5), xlim=(0, limit), xticks=range(limit+1))
        ax.set_yticks(range(3), ["LiteRT", "IMAGE", "VIDEO"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#344E61", labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E2E8EF")
    axes[-1, 0].set_xlabel("Seconds from the first video frame", labelpad=7)
    with atomic_target(folder / "coverage.png") as tmp:
        fig.savefig(tmp, dpi=160, facecolor="white")
    plt.close(fig)


def run(args):
    scores, comparisons, periods = [], [], []
    sources = {}
    for name in args.clips:
        data, raw, correct = inputs(args, name)
        tables = predictions(args, data, raw, correct, cached_only=True)
        folder = args.out / name
        s, c, p = evaluate(data, raw["time_s"], tables, folder)
        scores.extend(s)
        comparisons.extend(c)
        periods.extend(p)
        sources[name] = dict(recipe=fingerprint(folder / "recipe.json"), reference=data.reference)
    summary = pd.DataFrame(scores)
    write_csv(args.out / "overview.csv", summary)
    write_csv(args.out / "matched.csv", pd.DataFrame(comparisons))
    write_csv(args.out / "dropouts.csv", pd.DataFrame(periods))
    timeline(args.out, args.clips)
    write_json(args.out / "evaluation.json", dict(sources=sources, method="direct", runner=fingerprint(__file__)))
    print(summary[["clip", "arm", "eligible", "poses", "clean_pairs", "jitter_px", "clean_pair_max_s"]]
          .to_string(index=False))


if __name__ == "__main__":
    run(parser().parse_args())
