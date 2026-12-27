"""Optional NumPy/CuPy backends for localized analysis and calibration studies."""

from statistics import NormalDist

import numpy as np


def gaspari_cohn(r):
    """Compact 5th-order correlation at nonnegative scaled distances."""
    r = np.asarray(r, dtype=float)
    if not np.isfinite(r).all() or (r < 0).any():
        raise ValueError("expected finite nonnegative distances")
    t = np.minimum(r, 2.0)
    a = 1 + t**2 * (-5 / 3 + t * (5 / 8 + t * (0.5 - t / 4)))
    b = (
        4
        - 5 * t
        + t**2 * (5 / 3 + t * (5 / 8 + t * (-0.5 + t / 12)))
        - 2 / (3 * np.maximum(t, 1.0))
    )
    return np.where(t >= 2, 0, np.where(t <= 1, a, b)).clip(0, 1)


def normal_map(x):
    """Empirical anamorphosis learned solely from training values, using midranks."""
    a = np.asarray(x, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite training values")
    values, counts = np.unique(a, return_counts=True)
    if len(values) < 2:
        raise ValueError("constant training field")
    mid = (np.cumsum(counts) - 0.5 * counts) / a.size
    normal = NormalDist()
    return values, np.fromiter((normal.inv_cdf(p) for p in mid), float, count=len(mid))


class Geology:
    """Residual-preserving PCA, optionally in Gaussian space with nonlinear decoding."""

    def __init__(self, prior, mask, method, modes, xp=np):
        x = np.asarray(prior, dtype=float)
        mask = np.asarray(mask)
        if (
            x.ndim != 2
            or len(x) < 2
            or mask.shape != (x.shape[1],)
            or mask.dtype != bool
            or not mask.any()
            or not np.isfinite(x).all()
            or method not in ("logk", "pca", "latent")
        ):
            raise ValueError("invalid geology")
        self.method = method
        self.xp = xp
        self.mask = xp.asarray(mask)
        self.original = x.copy()
        a = x[:, mask].copy()
        self.lo, self.hi = a.min(), a.max()
        if method == "latent":
            self.knots, self.gaussian = normal_map(a)
            a = np.interp(a, self.knots, self.gaussian)
        self.initial = xp.asarray(a)
        self.mean = self.initial.mean(0)
        self.basis = None
        self.retained = 1.0
        if method != "logk":
            if not 0 < modes < len(a):
                raise ValueError("invalid mode count")
            # Small Gram system. The decoder leaves unresolved prior texture in place.
            anomalies = self.initial - self.mean
            eig, vec = xp.linalg.eigh(anomalies @ anomalies.T)
            if float(eig[-modes]) <= float(eig[-1]) * 1e-12:
                raise ValueError("degenerate training basis")
            self.retained = float(eig[-modes:].sum() / eig.sum())
            self.scale = xp.sqrt(eig[-modes:] / (len(x) - 1))
            self.basis = (vec[:, -modes:].T @ anomalies) / xp.sqrt(eig[-modes:, None])

    def project(self, state):
        if self.basis is None:
            return state.clip(self.lo, self.hi)
        return self.initial + ((state - self.initial) @ self.basis.T) @ self.basis

    def physical(self, state):
        x = np.asarray(state if self.xp is np else self.xp.asnumpy(state))
        if not np.isfinite(x).all():
            raise ValueError("invalid latent state")
        if self.method == "latent":
            x = np.interp(x, self.gaussian, self.knots)
        return x.clip(self.lo, self.hi)

    def decode(self, state):
        result = self.original.copy()
        result[:, np.asarray(self.mask if self.xp is np else self.mask.get())] = self.physical(
            state
        )
        return result

    def generate(self, normal_codes, texture_ids):
        """Decode independent Gaussian mode scores with resampled fine-scale residuals."""
        if self.basis is None:
            raise ValueError("a fitted basis is required")
        indices = np.asarray(texture_ids)
        z = self.xp.asarray(normal_codes)
        if (
            indices.shape != (len(z),)
            or indices.dtype.kind not in "iu"
            or (indices < 0).any()
            or (indices >= len(self.initial)).any()
            or z.shape != (len(indices), len(self.basis))
        ):
            raise ValueError("invalid texture IDs or latent codes")
        r = self.initial[self.xp.asarray(indices)] - self.mean
        state = self.mean + r + (z * self.scale - r @ self.basis.T) @ self.basis
        return self.physical(state)


def diagnostics(y, d, cov):
    """Whitened residual and effective rank of predicted observations."""
    a = np.linalg.cholesky(cov)
    v = np.linalg.solve(a, (y - d).T).T
    anomalies = v - v.mean(0)
    var = anomalies.T @ anomalies / (len(y) - 1)
    eigen = np.linalg.eigvalsh(var).clip(min=0)
    rank = float(eigen.sum() ** 2 / max(float(eigen @ eigen), 1e-30))
    bias = np.mean(v, axis=0)
    innovation = float(bias @ np.linalg.solve(var + np.eye(len(d)), bias) / len(d))
    return dict(
        rms=float(np.mean(bias**2) ** 0.5),
        spread=float(np.mean(np.diag(var)) ** 0.5),
        effective_rank=rank,
        innovation=innovation,
    )


def adapt(report, initial_rank, base=16.0):
    """Bounded heuristic. Narrow support when rank decays and inflate on excess innovation."""
    ratio = report["effective_rank"] / max(initial_rank, 1.0)
    radius = base * np.clip(ratio**0.25, 0.75, 1.125)
    factor = 1 + 0.08 * np.clip(np.sqrt(report["innovation"]) - 1.0, 0.0, 1.0)
    return float(radius), float(factor)


def localized(x, y, d, cov, noise, alpha, weights, *, inflation=1.0, xp=np):
    """Batched local ES-MDA. x is [zones,members,parameters], weights [zones,meters].

    Correlated observation blocks must be co-located so tapering commutes with whitening.
    For an excluded meter the effective contribution to every innovation is exactly zero.
    """
    n, m = y.shape
    if (
        x.ndim != 3
        or x.shape[1] != n
        or n < 2
        or d.shape != (m,)
        or noise.shape != y.shape
        or cov.shape != (m, m)
        or weights.shape != (len(x), m)
        or not np.isfinite([alpha, inflation]).all()
        or alpha < 1
        or inflation < 1
        or not all(np.isfinite(a).all() for a in [y, d, cov, noise, weights])
        or np.any((weights < 0) | (weights > 1))
        or not np.allclose(cov, cov.T, rtol=1e-12, atol=0)
    ):
        raise ValueError("invalid local analysis inputs")
    i, j = np.nonzero(np.triu(cov, 1))
    if len(i) and not np.array_equal(weights[:, i], weights[:, j]):
        raise ValueError("correlated errors require identical local weights")
    chol = np.linalg.cholesky(cov)
    residual = xp.asarray(np.linalg.solve(chol, (d - y).T))
    a = xp.asarray(np.linalg.solve(chol, (y - y.mean(0)).T).T)
    z = xp.asarray(noise.T)
    w = xp.asarray(np.sqrt(weights))
    eye = xp.eye(m)
    xc = x - x.mean(axis=1, keepdims=True)
    result = xp.empty_like(x)
    for k in range(0, len(x), 384):
        sl = slice(k, k + 384)
        q = w[sl, :, None]
        mat = (q * (a.T @ a)) * q.swapaxes(1, 2) + alpha * (n - 1) * eye
        rhs = q * residual + np.sqrt(alpha) * z
        coef = xp.linalg.solve(mat, rhs)
        gain = (xc[sl].swapaxes(1, 2) @ a) * q.swapaxes(1, 2)
        result[sl] = x[sl] + (gain @ coef).swapaxes(1, 2)
    result += (inflation - 1) * (result - result.mean(axis=1, keepdims=True))
    if not bool(xp.isfinite(result).all()):
        raise ValueError("nonfinite local result")
    return result


def rank_histogram(prediction, truth, *, bins=10, seed=0):
    """Randomize ties and positions within rank slots, including both tails."""
    p, t = np.asarray(prediction), np.asarray(truth)
    if (
        p.ndim < 2
        or p.shape[1:] != t.shape
        or len(p) < 2
        or bins < 2
        or not np.isfinite(p).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("invalid rank array")
    rng = np.random.default_rng(seed)
    rank = (p < t).sum(axis=0) + rng.random(t.shape) * ((p == t).sum(axis=0) + 1)
    return np.histogram(rank / (len(p) + 1), bins=bins, range=(0, 1))[0]
