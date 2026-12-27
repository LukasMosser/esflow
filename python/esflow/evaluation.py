"""Training-only discrepancy calibration and independent forecast scoring."""

import numpy as np

from .calibration import rank_histogram


def error_model(measurement, discrepancies, groups, shrinkage=0.2):
    """Estimate additive prediction bias and R from paired reference minus model histories.

    Keep model covariance within co-located blocks and shrink towards its diagonal.
    Training pairs must be independent of the withheld truths.
    """
    r = np.asarray(measurement, float)
    z = np.asarray(discrepancies, float)
    if (
        z.ndim != 2
        or len(z) < 2
        or r.shape != (z.shape[1],) * 2
        or len(groups) != z.shape[1]
        or not 0 <= shrinkage <= 1
        or not np.isfinite(z).all()
        or not np.isfinite(r).all()
        or not np.allclose(r, r.T, atol=0, rtol=1e-12)
    ):
        raise ValueError("invalid error model")
    np.linalg.cholesky(r)
    same = np.array([[i == j for j in groups] for i in groups])
    if np.any(r[~same] != 0):
        raise ValueError("measurement covariance crosses localization blocks")
    bias = z.mean(0)
    c = (z - bias).T @ (z - bias) / (len(z) - 1)
    return bias, r + (1 - shrinkage) * np.where(same, c, 0.0) + shrinkage * np.diag(c.diagonal())


def forecast_scores(prediction, truth, *, seed=0):
    """Pooled descriptive scores. Resample independent cases, never report dates."""
    a, t = np.asarray(prediction, float), np.asarray(truth, float)
    ranks = rank_histogram(a, t, seed=seed)
    n = len(a)
    q = np.quantile(a, [0.1, 0.9], axis=0)
    x = np.sort(a, axis=0).reshape(n, -1)
    offset = (2.0 * np.arange(n) + 1 - n) @ (x - x[0]) / (n * n)
    return dict(
        crps=float(np.mean(np.abs(a - t)) - offset.mean()),
        rmse=float(np.mean((a.mean(0) - t) ** 2) ** 0.5),
        coverage=float(np.mean((q[0] <= t) & (t <= q[1]))),
        width=float((q[1] - q[0]).mean()),
        ranks=ranks.tolist(),
    )
