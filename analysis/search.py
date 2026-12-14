"""Seeded finite-grid GP optimization. Minimize loss with integrated LogEI."""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr, logsumexp

from .pose_extraction import TRACKED_CROP_SCALE

SCALES = [n / 1000 for n in range(950, 1651, 25)]
SHIFTS = [n / 100 for n in range(-12, 13)]
GRID = [(s, d) for s in SCALES for d in SHIFTS]
INITIAL = [(TRACKED_CROP_SCALE, 0.0), (1.05, 0.0), (1.55, 0.0)]
INITIAL += [(s, d) for s in (1.05, 1.55) for d in (-0.08, 0.08)]
METHODS = ("ei_mcmc", "maximin")


def log_ei(gain, sd):
    """log E[max(gain + sd Z, 0)] for Z standard normal and positive sd."""
    z = np.asarray(gain, float) / np.asarray(sd, float)
    log_pdf = -z * z / 2 - math.log(2 * math.pi) / 2
    result = np.empty_like(z)
    pos = z >= 0
    with np.errstate(divide="ignore"):
        result[pos] = np.logaddexp(log_pdf[pos], np.log(z[pos]) + log_ndtr(z[pos]))
    # log(exp(a)-exp(b)) without subtracting two almost equal probabilities.
    neg = (z < 0) & (z >= -20)
    ratio = np.log(-z[neg]) + log_ndtr(z[neg]) - log_pdf[neg]
    result[neg] = log_pdf[neg] + np.log(-np.expm1(ratio))
    # Far tail: 1 + z Phi(z)/phi(z) ~ z^-2 (1 - 3/z^2 + 15/z^4 - ...).
    tail = z < -20
    u = 1 / z[tail] ** 2
    result[tail] = log_pdf[tail] + np.log(u) + np.log1p(u * (-3 + u * (15 + u * (-105 + 945 * u))))
    return result + np.log(sd)


def integrated_log_ei(log_values):
    return logsumexp(log_values, axis=0) - math.log(len(log_values))


def kernel(a, b, params):
    values = np.exp(params)
    lengths, amplitude = values[:-2], values[-2]
    r = math.sqrt(5) * cdist(a / lengths, b / lengths)
    return amplitude**2 * (1 + r + r * r / 3) * np.exp(-r)


def posterior(x, y, seed, burn=80, draws=32, thinning=3):
    """Random-walk Metropolis in log parameter space, Gaussian log-scale priors."""
    rng = np.random.default_rng(seed)
    centre = np.log([0.25] * x.shape[1] + [1.0, 0.08])
    prior_sd = np.array([1.0] * x.shape[1] + [0.7, 1.5])

    def density(p):
        cov = kernel(x, x, p) + (np.exp(2 * p[-1]) + 1e-10) * np.eye(len(x))
        chol = np.linalg.cholesky(cov)
        whitened = solve_triangular(chol, y, lower=True)
        logp = (
            -0.5 * np.sum(((p - centre) / prior_sd) ** 2)
            - np.log(chol.diagonal()).sum()
            - 0.5 * whitened @ whitened
        )
        return logp, chol, whitened

    p = centre
    state = density(p)
    for i in range(burn + draws * thinning):
        proposal = p + 0.32 * prior_sd * rng.standard_normal(len(p))
        trial = density(proposal)
        if np.log(rng.random()) < trial[0] - state[0]:
            p, state = proposal, trial
        if i >= burn and (i - burn) % thinning == 0:
            yield p, state[1], state[2]


def propose(history, method="ei_mcmc", seed=0):
    if method not in METHODS:
        raise ValueError("Unknown search method.")
    if len(history) < len(INITIAL):
        return INITIAL[len(history)]
    seen = [(t["scale"], t["shift"]) for t in history]
    return propose_point(seen, [t["loss"] for t in history], GRID, method, seed)


def propose_point(seen, losses, grid, method, seed):
    """One acquisition on a finite grid with a length scale per spatial axis."""
    if method not in METHODS:
        raise ValueError("Unknown search method.")
    sampled = set(seen)
    remaining = [p for p in grid if p not in sampled]
    if not remaining:
        raise ValueError("All candidate crops have been evaluated.")
    span = np.ptp(grid, axis=0)
    x, candidates = np.asarray(seen) / span, np.asarray(remaining) / span
    if method == "maximin":
        return remaining[int(np.argmax(cdist(candidates, x).min(axis=1)))]
    loss = np.asarray(losses, float)
    y = (loss - loss.mean()) / max(loss.std(), 1e-8)
    values = []
    for params, chol, whitened in posterior(x, y, seed + len(seen)):
        v = solve_triangular(chol, kernel(x, candidates, params), lower=True)
        mean = v.T @ whitened
        sd = np.sqrt(np.maximum(np.exp(2 * params[-2]) - (v * v).sum(axis=0), 1e-14))
        values.append(log_ei(y.min() - mean, sd))
    return remaining[int(np.argmax(integrated_log_ei(values)))]
