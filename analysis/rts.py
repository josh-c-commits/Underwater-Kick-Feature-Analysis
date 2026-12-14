"""Fixed-interval smoothing shared by the independent length and joint models."""

import numpy as np


def backward(filtered, predicted):
    """Fixed-interval RTS pass on initialized states, using the actual forward priors."""
    means = np.array([x for x, _ in filtered])
    covs = np.array([p for _, p in filtered])
    for i in reversed(range(len(predicted))):
        transition, prior, prior_cov = predicted[i]
        mean, cov = filtered[i]
        # J = P[i|i] F[i+1].T inv(P[i+1|i]). Solve instead of inverting.
        gain = np.linalg.solve(prior_cov.T, transition @ cov.T).T
        means[i] = mean + gain @ (means[i+1] - prior)
        p = cov + gain @ (covs[i+1] - prior_cov) @ gain.T
        covs[i] = (p + p.T) / 2
    return means, covs
