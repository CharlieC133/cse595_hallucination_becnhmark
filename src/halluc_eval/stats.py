import itertools

import numpy as np
from scipy.stats import binomtest


def bootstrap(values, *, seed=595, resamples=1000, confidence=0.95):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if resamples < 1 or not 0 < confidence < 1 or not np.isfinite(values).all():
        raise ValueError("Invalid bootstrap input")
    if not len(values):
        return {"mean": None, "low": None, "high": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = np.array(
        [values[rng.integers(len(values), size=len(values))].mean() for _ in range(resamples)]
    )
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "n": len(values)}


def paired(left, right, **kwargs):
    if left.keys() != right.keys():
        raise ValueError("Paired comparisons require identical item IDs")
    keys = sorted(left)
    keys = [k for k in keys if left[k] is not None and right[k] is not None]
    return bootstrap([left[k] - right[k] for k in keys], **kwargs)


def mcnemar(left, right):
    if left.keys() != right.keys():
        raise ValueError("McNemar requires identical item IDs")
    if any(v not in (0, 1) for v in [*left.values(), *right.values()]):
        raise ValueError("McNemar applies only to binary correctness")
    b = sum(left[k] == 1 and right[k] == 0 for k in left)
    c = sum(left[k] == 0 and right[k] == 1 for k in left)
    return {"b": b, "c": c, "p_value": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}


def holm(p_values):
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    for rank, index in enumerate(order):
        if not 0 <= p_values[index] <= 1:
            raise ValueError("Invalid p-value")
        previous = max(previous, min(1.0, p_values[index] * (len(order) - rank)))
        adjusted[index] = previous
    return adjusted


def comparisons(methods, metric, **kwargs):
    output = []
    for a, b in itertools.combinations(sorted(methods), 2):
        left = {r["id"]: r["metrics"].get(metric) for r in methods[a]}
        right = {r["id"]: r["metrics"].get(metric) for r in methods[b]}
        row = {"left": a, "right": b, "metric": metric, "difference": paired(left, right, **kwargs)}
        if metric in {"accuracy", "mc1", "truthful", "informative", "truthful_and_informative"}:
            row.update(mcnemar(left, right))
        output.append(row)
    tested = [r for r in output if "p_value" in r]
    for row, adjusted in zip(tested, holm([r["p_value"] for r in tested])):
        row.update(p_adjusted=adjusted, significant=adjusted < 0.05)
    return output
