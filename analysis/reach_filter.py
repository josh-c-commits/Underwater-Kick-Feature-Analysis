"""Independent two-state filter for projected reach. Never updates the swimmer tracker."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rts import backward
from .stable_crop import reference_length, plan


def estimate(time, observed, fallback, *, noise=.04, acceleration=.14, damping=.6, rts=False):
    """Forward filter for reach in px and its change in px/s, on measured timestamps.

    A supplied scale prior is used only before the first accepted measurement.
    The pilot span already uses centred windows so the complete pipeline is offline.
    """
    t, z, prior = [np.asarray(v, dtype=float) for v in (time, observed, fallback)]
    if (not t.size or t.ndim != 1 or z.shape != t.shape or prior.shape != t.shape
            or not np.isfinite(t).all() or (np.diff(t) <= 0).any()
            or not np.isfinite(prior).all() or (prior <= 0).any()
            or min(noise, acceleration, damping) <= 0):
        raise ValueError("Expected increasing timestamps and a positive size prior.")
    rows, filtered, predicted = [], [], []
    state = None
    for i, (now, value) in enumerate(zip(t, z)):
        measured = np.isfinite(value) and value > 0
        if state is None:
            if not measured:
                rows.append((prior[i], 0., np.nan, np.nan, "prior", 0.))
                continue
            state = np.array([value, 0.])
            covariance = np.diag([(noise*value)**2, (.2*value)**2])
            accepted_at = now
            status = "initialized"
        else:
            dt = now - t[i-1]
            decay = np.exp(-dt/damping)
            # Decay the rate across long losses to avoid unbounded extrapolation.
            F = np.array([[1., damping*(1.-decay)], [0., decay]])
            scale = state[0]
            Q = (acceleration*scale)**2 * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
            state = F @ state
            covariance = F @ covariance @ F.T + Q
            if rts:
                predicted.append((F, state.copy(), covariance.copy()))
            R = (noise*scale)**2
            S = covariance[0, 0] + R
            status = "predicted"
            if measured and abs(value - state[0]) <= 4*np.sqrt(S):
                gain = covariance[:, 0]/S
                state = state + gain * (value - state[0])
                A = np.eye(2) - np.outer(gain, [1., 0.])
                covariance = A @ covariance @ A.T + R*np.outer(gain, gain)
                accepted_at, status = now, "updated"
            elif measured:
                status = "outlier"
            state[1] = np.clip(state[1], -.4*state[0], .4*state[0])
        if rts:
            filtered.append((state.copy(), covariance.copy()))
        sd = np.sqrt(max(0., covariance[0, 0]))
        age = now - accepted_at
        pad = min(.10*state[0], 1.5*sd) * (1.-np.exp(-age/.10))
        rows.append((*state, sd, age, status, pad))
    result = pd.DataFrame(rows, columns=["filter_length", "length_rate", "length_sd",
                                         "unobserved_s", "length_source", "pad_px"])
    if rts:
        # The fallback prefix has no Kalman covariance. Never run the recursion into it.
        columns = ["rts_length", "rts_rate", "rts_sd"]
        result[columns] = result[["filter_length", "length_rate", "length_sd"]].to_numpy()
        if filtered:
            means, covs = backward(filtered, predicted)
            sd = np.sqrt(np.maximum(covs[:, 0, 0], 0.))
            result.loc[len(rows)-len(filtered):, columns] = np.column_stack((means, sd))
    return result


def variants(evidence, size, prior, *, rts=False):
    obs = evidence.observed_length.where(evidence.clean)
    filtered = estimate(evidence.time_s, obs, reference_length(evidence), rts=rts)
    for name in (("rts", "rts_pad") if rts else ("kalman", "kalman_pad")):
        # Hold the forward uncertainty reserve fixed for the padded comparison.
        padding = filtered.pad_px.to_numpy() if name.endswith("_pad") else None
        length = filtered.rts_length if rts else filtered.filter_length
        windows, table = plan(evidence, size, prior, margin=.06,
                              length=length.to_numpy(), padding=padding)
        yield name, windows, pd.concat([table, filtered], axis=1)


def masking_check(evidence, eligible, durations=(.10, .25, .50), *, rts=False):
    """Mask original pilot spans before recomputing the local extension statistic.

    This is repeatability of a proxy on short interior gaps. It cannot measure
    the true projected length of a hidden swimmer. One block is hidden at a time.
    """
    t = evidence.time_s.to_numpy()
    reliable = evidence.observed_length.notna().to_numpy() & np.asarray(eligible, bool)
    span = ((evidence.foot_x - evidence.hand_x) * evidence.sign).to_numpy()
    index = pd.to_timedelta(t, unit="s")

    def profile(mask):
        series = pd.Series(np.where(mask, span, np.nan), index=index)
        q = series.rolling("1000ms", center=True, min_periods=3).quantile(.85).to_numpy()
        return np.where(mask, q, np.nan)

    full = profile(reliable)
    rows = []
    for duration in durations:
        i = 1
        while i < len(t) - 1:
            j = np.searchsorted(t, t[i]+duration)
            if j >= len(t):
                break
            if not np.isfinite(full[i-1:j+1]).all():
                i += 1
                continue
            masked = reliable.copy()
            masked[i:j] = False
            hidden = profile(masked)
            if not (np.isfinite(hidden[:i]).any() and np.isfinite(hidden[j:]).any()):
                i += 1
                continue
            base = reference_length(evidence.assign(observed_length=hidden))
            kf = estimate(t, hidden, base, rts=rts)
            traces = {"compact": base, "kalman": kf.filter_length.to_numpy()}
            if rts:
                traces["rts"] = kf.rts_length.to_numpy()
            for name, trace in traces.items():
                err = trace[i:j] - full[i:j]
                rows.append(dict(method=name, duration_s=duration, start_frame=i+1, end_frame=j,
                                 frames=j-i, sse_px=float(err @ err), mean_error_px=float(err.mean())))
            i = j+1
    return pd.DataFrame(rows, columns=["method", "duration_s", "start_frame", "end_frame",
                                       "frames", "sse_px", "mean_error_px"])
