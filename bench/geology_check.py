"""Check independent draws from the two frozen Egg decoders on the CPU."""

import numpy as np
from egg_driver import TEST, TRAIN, inputs
from egg_split import MODES, Geology, structure


def component_fraction(high):
    """Fraction of high-K cells in the largest 4-connected body, aggregated over layers."""
    sizes = []
    for h in high:
        if not h.any():
            continue
        remaining = set(np.flatnonzero(np.pad(h, 1)))
        stride = h.shape[1] + 2
        largest = 0
        while remaining:
            stack = [remaining.pop()]
            count = 0
            while stack:
                cell = stack.pop()
                count += 1
                for j in (cell - 1, cell + 1, cell - stride, cell + stride):
                    if j in remaining:
                        remaining.remove(j)
                        stack.append(j)
            largest = max(largest, count)
        sizes.append(largest)
    return float(sum(sizes) / max(1, int(high.sum())))


def check(darcy):
    _, all_fields, _, mask = inputs(darcy)
    train = all_fields[np.array(TRAIN) - 1]

    def measure(x):
        h = ((x >= np.log(2000.0)) & mask).reshape(len(x), 7, 60, 60)
        frac = np.array([component_fraction(row) for row in h])
        return dict(
            **structure(x, mask),
            largest_mean=float(frac.mean()),
            largest_quantiles=np.quantile(frac, [0.1, 0.5, 0.9]).tolist(),
        )

    report = dict(training=measure(train))
    rng = np.random.default_rng(528)
    codes = rng.normal(size=(80, MODES))
    textures = rng.permutation(80)
    for name in ("pca", "latent"):
        decoder = Geology(train, mask, name, MODES)
        maps = train.copy()
        maps[:, mask] = decoder.generate(codes, textures)
        report[name] = measure(maps)
    # Evaluation only. Neither fitted basis sees any of the following fields.
    report["held_out"] = measure(all_fields[np.array(TEST) - 1])
    return report
