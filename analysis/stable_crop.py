"""Offline, label-free crop planning. All bounds and weights are in source pixels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .crop_guidance import guide
from .export import camera_track, swimmer_path, typical_width
from .landmarks import LANDMARK_NAMES
from .observations import clean_track, joint
from .pose_cache import project
from .tracking import fixed_box

CENTRE_SECONDS = 0.16
SIZE_SECONDS = 0.38
LOG_ZOOM_RATE = 0.65
MARGIN = 0.10


def smooth(values, time, sigma):
    """Apply a centred Gaussian in elapsed seconds, including irregular source times."""
    if len(time) < 2:
        return values.copy()
    uniform = np.linspace(time[0], time[-1], len(time))
    data = np.interp(uniform, time, values)
    filtered = gaussian_filter1d(data, sigma / (uniform[1] - uniform[0]), mode="nearest")
    return np.interp(time, uniform, filtered)


def envelope(need, times, rate=LOG_ZOOM_RATE):
    """Smallest log-Lipschitz upper bound. Start enlarging before a required expansion."""
    log_size = np.log(need)
    steps = rate * np.diff(times)
    for i, step in enumerate(steps):
        log_size[i + 1] = max(log_size[i + 1], log_size[i] - step)
    for i in range(len(steps) - 1, -1, -1):
        log_size[i] = max(log_size[i], log_size[i + 1] - steps[i])
    return np.exp(log_size)


def evidence(boxes, raw, size, turn, fps):
    """Freeze one pilot. Neither manual labels nor outputs of subsequent passes feed back."""
    pose = project(raw, turn, size)
    checks = guide(boxes, pose, raw, size, turn)
    t = raw["time_s"]
    path = swimmer_path(boxes, fps)
    cx, cy = camera_track(path, fps)
    scale = typical_width(path)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Need a reliable tracked size for the crop study.")
    sign = 1 if turn == "cw" else -1
    side = checks.side.iat[0]
    clean = clean_track(boxes)
    data = np.stack([np.column_stack(joint(pose, name)) for name in LANDMARK_NAMES], axis=1)
    xy = data[:, :, :2] * size
    valid = ((raw["presence"] >= .30)[:, None] & (data[:, :, 2] >= .5)
             & ((xy >= 0) & (xy < size)).all(axis=2))
    # Preserve all visible in-frame tips, including the far side. They can require
    # extra room without being allowed to pull the centre across the image.
    lo = np.where(valid[:, :, None], xy, np.inf).min(axis=1)
    hi = np.where(valid[:, :, None], xy, -np.inf).max(axis=1)
    def part(k):
        return LANDMARK_NAMES.index(side + "_" + k)

    def weight(k):
        use = checks.get(k + "_used", pd.Series(False, index=checks.index)).to_numpy()
        return np.where(use, data[:, part(k), 2] * raw["presence"], 0.)

    wrist, foot = part("wrist"), part("foot_index")
    shoulder, hip = part("shoulder"), part("hip")
    wrist_x = sign * xy[:, wrist, 0]
    toe_x = sign * xy[:, foot, 0]
    tips = [part(k) for k in ("index", "pinky", "thumb")]
    fingers = np.where(valid[:, tips], sign * xy[:, tips, 0], np.inf).min(axis=1)
    # Allow for a partially visible hand even when the finger estimate folds inward.
    local = checks.get("reach_px", pd.Series(np.nan, index=checks.index)).to_numpy()
    local = np.where(np.isfinite(local) & (local > 0), local, scale)
    tip_x = np.minimum(fingers, wrist_x - .055 * local)
    torso = .5 * (xy[:, shoulder] + xy[:, hip])
    hand_w, toe_w = weight("wrist"), weight("foot_index")
    torso_w = np.minimum(weight("shoulder"), weight("hip"))
    trusted = checks.reference.to_numpy() & (hand_w > 0) & (toe_w > 0)
    span = toe_x - tip_x
    # Use a robust local upper estimate of extension since flexion shortens the projection.
    obs = np.where(trusted, span, np.nan)
    series = pd.Series(obs, index=pd.to_timedelta(t, unit="s"))
    extended = series.rolling("1000ms", center=True, min_periods=3).quantile(.85).to_numpy()
    # Accept a size observation only at a supported frame. A held value is not evidence.
    measured = np.where(trusted & np.isfinite(extended), extended, np.nan)
    if trusted.any():
        offset = np.median((sign * torso[trusted, 0] - tip_x[trusted]) / span[trusted])
        offset = float(np.clip(offset, .30, .55))
    else:
        offset = .4
    df = pd.DataFrame(dict(
        frame=boxes.frame.to_numpy(), time_s=t, clean=clean, available=raw["crop"][:, 2] > 0,
        track_x=cx, track_y=cy, local=local, observed_length=measured,
        hand_x=sign * tip_x, foot_x=sign * toe_x, torso_x=torso[:, 0], torso_y=torso[:, 1],
        hand_weight=hand_w, toe_weight=toe_w, torso_weight=torso_w, offset=offset,
        left=lo[:, 0], top=lo[:, 1], right=hi[:, 0], bottom=hi[:, 1], sign=sign,
        nose_x=np.where(valid[:, 0], xy[:, 0, 0], np.nan),
    ))
    return df


def reference_length(df):
    t = df.time_s.to_numpy()
    z = df.observed_length.to_numpy()
    valid = np.isfinite(z) & (z > 0)
    # Retrospective estimate through gaps. During entry preserve local evidence of
    # larger scale at the edge of a wide-angle frame.
    if not valid.any():
        return df.local.to_numpy().copy()
    length = np.interp(t, t[valid], z[valid])
    before = t < t[valid][0]
    length[before] = np.maximum(length[before], df.local.to_numpy()[before])
    return length


def centre(df, length, seconds):
    """Blend independent votes for the centre, then interpolate unsupported offsets."""
    t = df.time_s.to_numpy()
    x, y = df.track_x.to_numpy(), df.track_y.to_numpy()
    half = df.sign.to_numpy() * length
    votes = np.column_stack([df.hand_x + .5 * half, df.foot_x - .5 * half,
                             df.torso_x + (.5 - df.offset) * half])
    weights = df[["hand_weight", "toe_weight", "torso_weight"]].to_numpy() * [1., 1., 2.]
    weights[~np.isfinite(votes)] = 0
    total = weights.sum(axis=1)
    dx = np.where(weights > 0, votes - x[:, None], 0.)
    # Low-confidence input has progressively less influence. An isolated bad
    # track cannot reset a recent reliable pose offset to zero.
    correction = (weights * np.clip(dx, -length[:, None] * .3, length[:, None] * .3)).sum(axis=1)
    correction /= total + .45
    dy = np.where(df.torso_weight > 0, df.torso_y - y, 0.) * df.torso_weight.to_numpy()
    for values, reliable in ((correction, total > 0), (dy, df.torso_weight.to_numpy() > 0)):
        if reliable.any():
            values[:] = np.interp(t, t[reliable], values[reliable])
    return smooth(x + correction, t, seconds), smooth(y + dy, t, seconds)


def plan(df, size, prior, mode="stable", *, length=None, padding=None, hand_guard=False, protect_loss=False,
         centre_s=CENTRE_SECONDS, size_s=SIZE_SECONDS, margin=MARGIN):
    """Plan centre and scale independently. The proposed square must cover both axes."""
    if mode not in ("centre", "size", "stable"):
        raise ValueError("Unknown crop mode")
    t = df.time_s.to_numpy()
    if np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
        raise ValueError("Need strictly increasing timestamps.")
    if length is None:
        length = reference_length(df)
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError("Invalid reach estimate.")
    length = smooth(length, t, size_s)
    x, y = centre(df, length, centre_s)
    # Smooth zoom independently. Outer points supply lower bounds only. A
    # rejected anchor never steers the centre and no final size can shrink
    # through a required point. A 2px guard covers rounding and exclusive edges.
    radius = np.maximum.reduce([x - df.left, df.right - x, y - df.top, df.bottom - y])
    # Protect the unseen end when one of the anchors drops out. Smooth the
    # reserve in time so a single rejection doesn't become a zoom instruction.
    incomplete = (df.hand_weight.eq(0) | df.toe_weight.eq(0)).to_numpy()
    reserve = smooth(incomplete.astype(float), t, centre_s) * .08
    required = np.maximum(length, 2 * radius) + 2 * (margin + reserve) * length + 2
    if hand_guard:
        # The wrist can fold back inside an already clipped pilot. Reserve space
        # beyond the head in the swim direction without steering toward it.
        tip = df.nose_x.to_numpy() - df.sign.to_numpy() * .34 * length
        hand = np.where(np.isfinite(tip), np.abs(x - tip), 0.)
        required = np.maximum(required, 2 * (hand + margin * length) + 2)
    if protect_loss:
        # The track can fail while the network still reports a plausible pose
        # from a different swimmer. Keep the last usable scale plus room for drift.
        unreliable = (~df.clean.to_numpy(dtype=bool)).astype(float)
        required += .20 * length * smooth(unreliable, t, centre_s)
    if padding is not None:
        required += 2 * padding
    width = prior[:, 2].copy()
    if mode == "size":
        width = np.rint(smooth(np.maximum(width, 1.), t, size_s))
    elif mode == "stable":
        width = np.ceil(envelope(np.maximum(required, smooth(required, t, size_s)), t))
    width = np.minimum(width, min(size)).astype(int)
    available = df.available.to_numpy()
    windows = np.array([fixed_box(a, b, int(w), int(w), *size) if keep else (0, 0, 0, 0)
                        for a, b, w, keep in zip(x, y, width, available)], dtype=np.int32)
    l, top, w, h = windows.T
    missed = ((df.left < l) | (df.right >= l + w) | (df.top < top) | (df.bottom >= top + h))
    track = df.assign(length_px=length, required_px=required, centre_x=l+w/2, centre_y=top+h/2,
                      crop_x=l, crop_y=top, width=w, missed_pilot=missed & available,
                      edge=available & ((l == 0) | (top == 0) | (l+w == size[0]) | (top+h == size[1])))
    return windows, track
