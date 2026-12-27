"""Policy enumeration across whole posterior trajectories."""

from math import exp, fsum, isfinite

from ._native import risk


def optimize(
    policies, models, simulate, *, tail=0.1, aversion=0.25, max_violation=0.0, weights=None
):
    """simulate(policy, models) returns one (NPV, any_violation) per member.

    Never optimize using a surviving subset. Any solver failure raises.
    """
    if not 0 <= aversion <= 1 or not 0 <= max_violation <= 1 or not policies or not models:
        raise ValueError("invalid risk settings or empty study")
    if weights is None:
        weights = [1.0] * len(models)
    if len(weights) != len(models):
        raise ValueError("wrong weight count")
    rows = []
    for policy in policies:
        outcomes = list(simulate(policy, models))
        if len(outcomes) != len(models):
            raise ValueError("incomplete policy simulation")
        npv, failed = zip(*outcomes)
        mean, cvar, prob = risk(npv, failed, weights, tail)
        rows.append(
            dict(
                policy=policy,
                expected_npv=mean,
                lower_cvar=cvar,
                violation_probability=prob,
                feasible=prob <= max_violation,
                score=(1 - aversion) * mean + aversion * cvar,
            )
        )
    best = max(
        (i for i, r in enumerate(rows) if r["feasible"]),
        key=lambda i: rows[i]["score"],
        default=None,
    )
    return dict(best_index=best, candidates=rows)


def economics(states, start_s, netback, annual_discount=0.0, injection_cost=0.0, limits=None):
    """Discount incremental standard component exports after a report boundary.

    Time is in seconds, costs in currency per standard cubic metre.
    Limits are maximum exported standard component rates in Sm3/day.
    """
    fields = ("oil", "water", "gas")
    limits = limits or {}
    if (
        not set(limits) <= set(fields)
        or set(netback) != set(fields)
        or not all(
            isfinite(x)
            for x in [*netback.values(), *limits.values(), start_s, annual_discount, injection_cost]
        )
        or min(start_s, annual_discount, injection_cost, *limits.values()) < 0
    ):
        raise ValueError("invalid economics")
    before = {k: 0.0 for k in fields}
    injected = 0.0
    t0 = 0.0
    cash = []
    violation = False
    for s in states:
        t = s["time_s"]
        if not isfinite(t) or t <= t0 or t0 < start_s < t:
            raise ValueError("misaligned economic endpoint")
        volumes = {k: s["exported_sm3"][k] - before[k] for k in fields}
        inj = fsum(s["injected_sm3"][k] for k in fields)
        if any(not isfinite(v) or v < 0 for v in [*volumes.values(), inj - injected]):
            raise ValueError("invalid cumulative transfers")
        if t > start_s:
            violation |= any(volumes[k] * 86400 / (t - t0) > cap for k, cap in limits.items())
            value = fsum(netback[k] * v for k, v in volumes.items()) - injection_cost * (
                inj - injected
            )
            cash.append(value * exp(-annual_discount * (t - start_s) / (365.25 * 86400)))
        before = s["exported_sm3"]
        injected = inj
        t0 = t
    if not cash:
        raise ValueError("missing forecast")
    return fsum(cash), violation
