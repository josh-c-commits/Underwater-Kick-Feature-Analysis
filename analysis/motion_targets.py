"""Additional replay with older compatible labels, without changing fitted models or selection."""
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import camera_path, direction_of_travel
from .cache import fingerprint, read_json
from .calibration import Calibration, series_world_x
from .pose_experiment import loss, write_csv
from .reconstruction import compare


def supplement(name, source):
    """Recover only the extra nose and near hip. A foot tip is never an ankle."""
    path = Path("data/labels")/(name+".csv")
    track = Path("out")/name/"boxes.csv"
    cal = Path("data/calibrations")/(name+".json")
    if any(fingerprint(p) != source[k] for p, k in
           ((path, "labels"), (track, "track"), (cal, "calibration"))):
        raise ValueError("Source changed after the study")
    original = pd.read_csv(path).set_index("frame")
    dense = pd.read_csv(Path("data/motion-labels/ankle")/(name+".csv")).set_index("frame")
    options = source["options"]
    extra = original.loc[options["start_frame"]:options["end_frame"]]
    extra = extra.loc[~extra.index.isin(dense.index)]
    geometry = Calibration.load(cal)
    dx, dy = camera_path(pd.read_csv(track, float_precision="round_trip"))
    ids = extra.index.to_numpy()-1
    result = {}
    for k in ("nose", options["side"]+"_hip"):
        x = extra[k+"_x"].to_numpy()*geometry.frame_size[0]-dx[ids]
        y = extra[k+"_y"].to_numpy()*geometry.frame_size[1]-dy[ids]
        coords = np.column_stack((series_world_x(geometry, x, y), geometry.depth(x, y)))
        result[k] = ids, coords
    return result


def extend(positions, extra, hip):
    truth, observed, estimate = {}, {}, {}
    for k, rows in positions.groupby("landmark", sort=False):
        times = rows.time_s.to_numpy()
        if not np.array_equal(rows.frame, np.arange(len(times))+1):
            raise ValueError("Positions are misaligned")
        truth[k] = rows[["truth_x_m", "truth_depth_m"]].to_numpy(copy=True)
        if k in extra:
            ids, coords = extra[k]
            if np.isfinite(truth[k][ids]).any():
                raise ValueError("A reviewed label would be overwritten")
            truth[k][ids] = coords
        estimate[k] = rows[["x_m", "depth_m"]].to_numpy()
        observed[k] = np.where(rows.input_support.eq("observed").to_numpy()[:,None], estimate[k], np.nan)
    direction = direction_of_travel(truth[hip][:, 0])
    return compare(times, truth, observed, estimate, hip, direction, True)


def replay(root):
    sources = read_json(root/"recipe.json")["sources"]
    extra = {name: supplement(name, src) for name, src in sources.items()}
    records = []
    for folder in [root/"pooled", *sorted(root.glob("train-*"))]:
        plan = read_json(folder/"selection.json")
        scope = "training" if folder.name == "pooled" else "held"
        for name in sources:
            if scope == "held" and name in plan["training"]:
                continue
            hip = sources[name]["options"]["side"]+"_hip"
            for arm in plan["arms"]:
                directory = folder/scope/name/arm
                positions = pd.read_csv(directory/"positions.csv", float_precision="round_trip")
                metrics, tables = extend(positions, extra[name], hip)
                info = read_json(directory/"metrics.json")["score"]
                value = loss(dict(estimates={"frozen":metrics}, gaps=dict(mean_distance_s=info["mean_distance_s"])),
                             "frozen", plan["scales"], 1., .5)
                for k, table in zip(("positions","speeds"), tables):
                    write_csv(directory/("all-"+k+".csv"), table.rename(columns={"source":"input_support"}))
                records.append(dict(scope=scope, clip=name, arm=arm, dense_loss=info["error"],
                                    all_loss=value["error"], position_n=metrics["position"]["total"],
                                    position_missing=metrics["position"]["unsupported"],
                                    position_m=metrics["position"]["supported_rmse"],
                                    speed_n=metrics["speed"]["total"],
                                    speed_missing=metrics["speed"]["unsupported"],
                                    speed_m_s=metrics["speed"]["supported_rmse"]))
    table = pd.DataFrame(records)
    write_csv(root/"all-targets.csv", table)
    return table
