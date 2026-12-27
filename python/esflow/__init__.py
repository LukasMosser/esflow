"""Ensemble history matching. Matrices use one row per member."""

from math import fsum, isfinite, sqrt
from random import Random

from ._native import gaussian_grid, risk, taper, update, validate_covariance, validate_schedule

__all__ = ["assimilate", "gaussian_grid", "risk", "score", "taper", "update", "validate_schedule"]


def score(values, truth):
    """Empirical CRPS, central 80% coverage, median and unweighted forecast interval."""
    x = sorted(values)
    n = len(x)
    if not n or not isfinite(truth) or not all(map(isfinite, x)):
        raise ValueError("expected a nonempty finite sample and finite truth")

    def q(p):
        f = (n - 1) * p
        i = int(f)
        return x[i] + (x[min(n - 1, i + 1)] - x[i]) * (f - i)

    crps = fsum(abs(v - truth) for v in x) / n - fsum(
        (2 * i + 1 - n) * (v - x[0]) for i, v in enumerate(x)
    ) / (n * n)
    return dict(q10=q(0.1), median=q(0.5), q90=q(0.9), covered=q(0.1) <= truth <= q(0.9), crps=crps)


def assimilate(
    prior,
    forward,
    data,
    sigma=None,
    *,
    covariance=None,
    steps=4,
    alphas=None,
    seed=0,
    localization=None,
    noise=None,
    adaptive=False,
    chunk=None,
):
    """Run a batch forward callback on a fresh history for each pass and posterior.

    The callback returns N rows with exactly len(data) predictions. Fixed schedules
    take precedence over steps. Optional noise is [pass][member][observation].
    Adaptive mode chooses the next likelihood fraction from the current mean
    standardized squared discrepancy, consuming the remainder by the last pass.
    """
    x = [list(row) for row in prior]
    d = list(data)
    n, m = len(x), len(d)
    if n < 2 or not m or not x[0] or not all(map(isfinite, d)):
        raise ValueError("need finite observations, parameters and >=2 members")
    p = len(x[0])
    if any(len(row) != p or not all(map(isfinite, row)) for row in x):
        raise ValueError("invalid model matrix")
    if (sigma is None) == (covariance is None):
        raise ValueError("provide exactly one of sigma and covariance")
    if sigma is not None and (len(sigma) != m or any(not isfinite(s) or s <= 0 for s in sigma)):
        raise ValueError("invalid sigma")
    if covariance is not None:
        validate_covariance(m, covariance)
    if localization is not None and (
        len(localization) != p
        or any(len(row) != m or any(not 0 <= w <= 1 for w in row) for row in localization)
    ):
        raise ValueError("need a parameter by observation weight matrix in [0,1]")
    if chunk is None:
        chunk = p
    if not isinstance(chunk, int) or chunk <= 0:
        raise ValueError("invalid chunk size")
    if adaptive and (alphas is not None or sigma is None):
        raise ValueError("adaptive mode requires independent errors and no fixed alphas")
    if alphas is not None:
        steps = len(alphas)
    if not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be positive")
    if alphas is None:
        alphas = [float(steps)] * steps
    validate_schedule(alphas)
    if noise is not None and (
        len(noise) != steps
        or any(
            len(draw) != n or any(len(row) != m or not all(map(isfinite, row)) for row in draw)
            for draw in noise
        )
    ):
        raise ValueError("expected standard normal draws by pass, member and observation")
    rng = Random(seed)

    def predict(models):
        y = [list(v) for v in forward([row[:] for row in models])]
        if len(y) != n or any(len(v) != m or not all(map(isfinite, v)) for v in y):
            raise ValueError("forward returned missing or invalid predictions")
        return y

    y = predict(x)
    used = []
    history = []
    for step, alpha in enumerate(alphas):
        if sigma is not None:
            misfit = fsum(((v - o) / s) ** 2 for row in y for v, o, s in zip(row, d, sigma)) / (
                n * m
            )
            history.append(misfit)
        if adaptive:
            remaining = 1 - fsum(1 / a for a in used)
            fraction = (
                remaining if step + 1 == steps else min(remaining, 1 / sqrt(max(misfit, 1.0)))
            )
            alpha = 1 / fraction
        draws = noise[step] if noise is not None else [[rng.gauss(0, 1) for _ in d] for _ in x]
        candidate = [[] for _ in x]
        for start in range(0, p, chunk):
            sl = slice(start, start + chunk)
            block = update(
                [row[sl] for row in x],
                y,
                d,
                alpha,
                draws,
                sigma=sigma,
                covariance=covariance,
                localization=localization[sl] if localization is not None else None,
            )
            for row, part in zip(candidate, block, strict=True):
                row.extend(part)
        y = predict(candidate)
        x = candidate
        used.append(alpha)
        if adaptive and 1 - fsum(1 / a for a in used) < 1e-12:
            break
    validate_schedule(used)
    return dict(models=x, predictions=y, alphas=used, pre_update_mse=history)
