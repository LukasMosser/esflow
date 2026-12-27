"""80/20 blind study. Only the noisy 40-vector crosses the truth/estimator boundary."""

import gzip
import io
import json
import time

import numpy as np
from egg_driver import ROOT, TEST, decode, sha, simulate

try:
    from calibration import Geology, adapt, diagnostics, gaspari_cohn, localized
except ImportError:
    from esflow.calibration import Geology, adapt, diagnostics, gaspari_cohn, localized

METHODS = ("logk", "pca", "latent")
ALPHAS = (4.0, 4.0, 4.0, 4.0)
MODES = 48
XY = np.array([(16, 43), (35, 40), (23, 16), (43, 18)])
INJ = np.array([(5, 57), (30, 53), (2, 35), (27, 29), (50, 35), (8, 9), (32, 2), (57, 6)])
LOC = np.vstack([np.tile(np.repeat(XY, 2, axis=0), (4, 1)), INJ])
SD = np.array([60.0, 35.0] * 16 + [10.0] * 8)
R = np.diag(SD**2)
R[:32, :32] = np.kron(
    0.35 ** np.abs(np.subtract.outer(np.arange(4), np.arange(4))), np.diag(SD[:8] ** 2)
)
CELLS = np.c_[np.tile(np.arange(1, 61), 60), np.repeat(np.arange(1, 61), 60)]
DIST = np.linalg.norm(CELLS[:, None] - LOC, axis=-1)


def history(y):
    if y.shape[1:] != (12, 20) or not np.isfinite(y).all():
        raise ValueError("only 12 historical reports admitted")
    return np.concatenate([y[:, 2::3, 12:].reshape(len(y), 32), y[:, -1, 4:12]], axis=1)


def reference(ids):
    records = json.loads(gzip.decompress((ROOT / "results/egg-life/prior.json.gz").read_bytes()))
    if len(records) != 100:
        raise ValueError("invalid CPU archive")
    out = []
    for j in ids:
        r = records[j - 1]
        out.append(
            decode(r["field"], "\n".join([*r["wells"], json.dumps(r["stats"])]), 120, 1)[0][0]
        )
    return np.array(out)


def measurements():
    clean = history(reference(TEST)[:, :12])
    return {
        i: v + np.linalg.cholesky(R) @ np.random.default_rng(90300 + i).normal(size=40)
        for i, v in zip(TEST, clean, strict=True)
    }


def structure(x, mask):
    """Fraction of high-K cells, horizontal neighbor persistence and semivariance."""
    h = mask.reshape(7, 60, 60)
    a = x.reshape(len(x), 7, 60, 60)
    hi = a >= np.log(2000.0)
    pairs = 0
    sq = agree = total = 0.0
    for axis in (2, 3):
        valid = h & np.roll(h, 1, axis - 1)
        if axis == 2:
            valid[:, 0, :] = False
        else:
            valid[:, :, 0] = False
        other = np.roll(hi, 1, axis)
        agree += np.count_nonzero((hi & other)[:, valid]) * 2
        total += np.count_nonzero(hi[:, valid]) + np.count_nonzero(other[:, valid])
        sq += np.sum(((a - np.roll(a, 1, axis))[:, valid]) ** 2)
        pairs += len(x) * int(valid.sum())
    return dict(
        high_fraction=float(hi[:, h].mean()),
        adjacency=float(agree / max(total, 1)),
        semivariance=float(sq / (2 * pairs)),
        spread=float(x[:, mask].std(0, ddof=1).mean()),
    )


def analyze(geo, state, y, data, noise, alpha, radius, factor):
    xp = geo.xp
    full = xp.zeros((len(y), 25200), dtype=xp.float64)
    full[:, geo.mask] = state
    groups = full.reshape(len(y), 7, 3600).transpose(2, 0, 1).copy()
    result = localized(
        groups, y, data, R, noise, alpha, gaspari_cohn(DIST / radius), inflation=factor, xp=xp
    )
    flat = result.transpose(1, 2, 0).reshape(len(y), -1)
    return geo.project(flat[:, geo.mask])


def experiment(x, r, mask, y, data, identity, method, xp, forward, *, adaptive=True):
    if identity not in TEST or x.shape != (80, 25200) or y.shape != (80, 40) or r.shape != x.shape:
        raise ValueError("incorrect split or batch")
    geo = Geology(x, mask, method, MODES, xp)
    state = geo.initial.copy()
    initial = diagnostics(y, data, R)
    rng = np.random.default_rng(30400 + identity)
    steps = []
    for j, alpha in enumerate(ALPHAS):
        report = diagnostics(y, data, R)
        radius, factor = adapt(report, initial["effective_rank"]) if adaptive else (16.0, 1.0)
        state = analyze(geo, state, y, data, rng.normal(size=y.shape), alpha, radius, factor)
        maps = geo.decode(state)
        stop = 120 if j == 3 else 12
        curves, stats, closure = forward(maps, r, stop)
        y = history(curves[:, :12])
        steps.append(
            dict(
                before=report,
                radius=radius,
                inflation=factor,
                stats=stats,
                closure=closure,
                active_logk_sha256=sha(maps[:, mask].astype("<f8").tobytes()),
            )
        )
        print(identity, method, "pass", j + 1, round(report["rms"], 4), flush=True)
    return dict(
        identity=identity,
        method=method,
        steps=steps,
        after=diagnostics(y, data, R),
        geology=structure(maps, mask),
        retained=geo.retained,
        measurements=data.tolist(),
        history_sha256=sha(y.astype("<f8").tobytes()),
    ), curves


def run_device(identity, method, data):
    import cupy as cp
    import cupyx

    begin = time.perf_counter()
    z = np.load("input.npz")
    prior = np.load("history.npy")

    def forward(maps, r, stop):
        return simulate("./egg-batch", "egg.DATA", maps, r, stop)

    with cupyx.errstate(linalg="raise"):
        out, curves = experiment(
            z["logk"], z["ratio"], z["mask"], prior, np.array(data), identity, method, cp, forward
        )
    stream = io.BytesIO()
    np.savez_compressed(stream, predictions=curves)
    out.update(
        elapsed=time.perf_counter() - begin,
        version=cp.__version__,
        predictions_sha256=sha(stream.getvalue()),
    )
    return out, stream.getvalue()
