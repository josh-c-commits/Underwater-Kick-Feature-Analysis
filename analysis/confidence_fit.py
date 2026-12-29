"""Experimental confidence calibration and offline, variance-weighted joint smoothing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .analysis import camera_path
from .observations import clean_track, joint
from .reconstruction import bridge

# Near-side wrist, shoulder, hip, knee and foot tip. Only one foot position.
PARTS = ("nose", "wrist", "shoulder", "hip", "knee", "foot_index")
SEGMENTS = ((0, 2, .04), (1, 2, .05), (2, 3, .025), (3, 4, .025), (4, 5, .05))
ACCEL = np.array([(1.4, 2.2), (2., 3.), (1.4, 2.2), (1.4, 2.2), (2., 5.), (4., 9.)])
ANATOMY = .8


def features(data, raw, poses, *, distal="foot_index"):
    """One row per joint per frame, using only detector and track information."""
    clean = data.eligible & clean_track(data.boxes)
    length = np.nanmedian(data.boxes.box_w.to_numpy()[clean])
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Missing a reliable body scale")
    camera = np.column_stack(camera_path(data.boxes))
    origin, size = raw["crop"][:, :2], raw["crop"][:, 2:]
    frames = []
    if distal not in ("ankle", "foot_index"):
        raise ValueError("Choose one distal point")
    for part in (*PARTS[:-1], distal):
        key = part if part == "nose" else data.side+"_"+part
        x, y, visibility = joint(poses, key)
        pixel = np.column_stack([x, y])*data.size
        offset = pixel-origin
        edge = np.minimum(offset, size-offset).min(axis=1)/length
        pos = (pixel-camera)/length
        valid = (clean & np.isfinite(pixel).all(axis=1) & np.isfinite(visibility)
                 & np.isfinite(raw["presence"]) & (pixel >= 0).all(axis=1)
                 & (pixel <= data.size).all(axis=1) & (size[:, 0] > 0))
        trusted = valid & (raw["presence"] >= .6) & (visibility >= .5)
        # Compute local curvature only from successive valid samples.
        t = raw["time_s"]
        u = ((t[1:-1]-t[:-2])/(t[2:]-t[:-2]))[:, None]
        motion = np.linalg.norm(pos[1:-1] - (pos[:-2]*(1-u) + pos[2:]*u), axis=1)
        motion[~(valid[1:-1] & valid[:-2] & valid[2:])] = np.nan
        frames.append(pd.DataFrame(dict(frame=raw["frame"], part=part, key=key, scale=length,
                                        x=pos[:, 0], y=pos[:, 1], presence=raw["presence"],
                                        visibility=visibility, edge=edge, valid=valid, trusted=trusted,
                                        motion=np.r_[np.nan, motion, np.nan])))
    table = pd.concat(frames, ignore_index=True)
    table["segment_error"] = segment_errors(table)
    return table


def segment_errors(table):
    xy = table[["x","y"]].to_numpy().reshape(len(PARTS), -1, 2)
    good = table.trusted.to_numpy().reshape(len(PARTS), -1)
    valid = table.valid.to_numpy().reshape(len(PARTS), -1)
    err = np.full_like(good, np.nan, dtype=float)
    for i, j, _ in SEGMENTS:
        length = np.linalg.norm(xy[i]-xy[j], axis=1)
        support = good[i] & good[j]
        if support.sum() < 5:
            continue
        residual = np.where(valid[i] & valid[j], abs(length-np.median(length[support])), np.nan)
        for k in (i, j):
            err[k] = np.fmax(err[k], residual)
    return err.ravel()


def labeled_errors(data, table):
    """Hand labels enter calibration/evaluation only, never test-clip features."""
    targets = []
    cam = np.column_stack(camera_path(data.boxes))
    for key, rows in table.groupby("key", sort=False):
        target = np.column_stack(joint(data.labels, key)[:2])*data.size
        diff = (rows[["x", "y"]].to_numpy() * rows.scale.to_numpy()[:, None] + cam - target)
        targets.append(rows.assign(dx=diff[:, 0], dy=diff[:, 1]))
    targets = pd.concat(targets)
    return targets[targets.valid & targets.dx.notna() & targets.dy.notna()].copy()


def bins(features):
    return (3*np.digitize(features.presence, [.6, .9]) +
            np.digitize(features.visibility, [.5, .9]))


def design(features, power):
    # Separate effects for presence and visibility, not their product.
    p, v = np.clip(features[["presence", "visibility"]].fillna(0).to_numpy().T, 0, 1)
    return np.column_stack((np.ones(len(p)), (1-p)**power, (1-v)**power))


@dataclass
class Calibration:
    mode: str
    power: float
    models: dict

    @classmethod
    def fit(cls, train, mode, power=1.):
        if mode not in ("constant", "parametric", "empirical") or train.empty or power <= 0:
            raise ValueError("Need labeled errors, a known calibration model and positive power")
        models = {}
        for part, t in [("pooled", train), *train.groupby("part")]:
            if len(t) < 5 and part != "pooled":
                continue
            # Predict second moment per axis, including squared bias. Shrink sparse
            # empirical cells toward their training landmark mean with five pseudo-samples.
            sq = (t[["dx", "dy"]].to_numpy()/t.scale.to_numpy()[:, None])**2
            if mode == "parametric":
                a = design(t, power)
                fitted = np.column_stack([nnls(a, y)[0] for y in sq.T])
            elif mode == "empirical":
                ids = bins(t)
                fitted = np.stack([(sq[ids == k].sum(axis=0)+5*sq.mean(axis=0))/((ids == k).sum()+5)
                                   for k in range(9)])
            else:
                fitted = sq.mean(axis=0)
            models[part] = fitted
        return cls(mode, power, models)

    def predict(self, table):
        out = np.empty((len(table), 2))
        for part, ids in table.groupby("part").indices.items():
            model = self.models.get(part, self.models["pooled"])
            rows = table.iloc[ids]
            if self.mode == "parametric":
                out[ids] = design(rows, self.power) @ model
            elif self.mode == "empirical":
                out[ids] = model[bins(rows)]
            else:
                out[ids] = model
        return np.clip(out, .005**2, .5**2)


def smooth(table, times, clean, variance, *, soft=True, anatomy=0., limit=.25):
    """Batch Kalman smoother with optional soft constraints on projected segment lengths.

    States are [x,y,vx,vy] in camera-stabilized body lengths and seconds.
    The motion residuals whiten the integrated white acceleration covariance:
    velocity increment and position minus trapezoidal velocity integral are independent.
    """
    times = np.asarray(times, float)
    n = len(times)
    if (n == 0 or not np.isfinite(limit) or limit <= 0
            or np.shape(variance) != (len(table), 2) or not np.isfinite(variance).all()
            or np.any(variance <= 0) or np.shape(clean) != (n,) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or not np.isfinite(anatomy) or anatomy < 0
            or len(table) != n*len(PARTS) or not any(
                np.array_equal(table.part, np.repeat((*PARTS[:-1], last), n))
                for last in ("ankle", "foot_index"))):
        raise ValueError("Check timestamp, variance, joint order or anatomical weight")
    xy = table[["x", "y"]].to_numpy().reshape(-1, n, 2)
    trusted = table.trusted.to_numpy().reshape(-1, n) & clean
    available = table.valid.to_numpy().reshape(-1, n) & clean
    support = trusted.copy()
    # Weak detections may influence bounded interior estimates only. They
    # cannot create endpoints or change measured coverage.
    for j, z in enumerate(xy):
        bracketed = bridge(times, np.where(trusted[j,:,None], z, np.nan), clean, limit)
        support[j] = np.isfinite(bracketed).all(axis=1)
    output = np.full_like(xy, np.nan)
    count = int(support.sum())
    if not count:
        return output
    idx = np.full(support.shape, -1)
    idx[support] = 4*np.arange(count)
    links = support[:, 1:] & support[:, :-1] & (np.diff(times) <= limit)
    start = support.copy()
    start[:, 1:] &= ~links
    seq, t = np.where(links)
    dt = times[t+1] - times[t]
    i, j = idx[seq, t], idx[seq, t+1]
    use = support & (available if soft else trusted)
    terms = []

    def add(cols, factors, rhs, sd):
        offsets = np.column_stack(cols)
        matrix = np.broadcast_to(np.column_stack(np.broadcast_arrays(*factors)), offsets.shape)
        terms.append((offsets, matrix / np.asarray(sd).reshape(-1, 1), np.broadcast_to(rhs, len(offsets))/sd))

    def system():
        rr, cc, vv, bb = [], [], [], []
        start_row = 0
        for columns, weights, values in terms:
            rr.append(np.repeat(np.arange(start_row, start_row+len(values)), columns.shape[1]))
            cc.append(columns.ravel())
            vv.append(weights.ravel())
            bb.append(values)
            start_row += len(values)
        mat = coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                         shape=(start_row, 4*count)).tocsr()
        return mat.T @ mat, mat.T @ np.concatenate(bb)

    sd = np.sqrt(variance.reshape(-1, n, 2))
    for axis in (0, 1):
        q = ACCEL[seq, axis]
        add([idx[use]+axis], [1.], xy[use, axis], sd[use, axis])
        add([idx[start]+axis+2], [1.], 0., 2.)
        add([i+axis+2, j+axis+2], [-1., 1.], 0., q*np.sqrt(dt))
        add([i+axis, j+axis, i+axis+2, j+axis+2], [-1., 1., -dt/2, -dt/2],
            0., q*np.sqrt(dt**3/12))
    precision, rhs = system()
    state = spsolve(precision, rhs)
    for _ in range(4 if anatomy else 0):
        terms.clear()
        for a, b, floor in SEGMENTS:
            reliable = trusted[a] & trusted[b]
            if reliable.sum() < 5:
                continue
            lengths = np.linalg.norm(xy[a]-xy[b], axis=1)
            reference = pd.Series(np.where(reliable, lengths, np.nan), index=pd.to_timedelta(times, unit="s"))
            typical = reference.rolling("1s", center=True, min_periods=5).median().to_numpy()
            ok = support[a] & support[b] & np.isfinite(typical)
            if not ok.any():
                continue
            u, v = idx[a, ok], idx[b, ok]
            delta = np.column_stack([state[u]-state[v], state[u+1]-state[v+1]])
            direction = delta / np.maximum(1e-9, np.linalg.norm(delta, axis=1))[:, None]
            nx, ny = direction.T
            # Weight on the squared standardized residual, not on distance itself.
            add([u, u+1, v, v+1], [nx, ny, -nx, -ny], typical[ok], floor/np.sqrt(anatomy))
        if not terms:
            break
        extra, target = system()
        state = spsolve(precision+extra, rhs+target)
    if not np.isfinite(state).all():
        raise ValueError("Unstable trajectory model")
    output[support] = state.reshape(-1, 4)[:, :2]
    return output
