"""Metrics over observed log10 targets. Undefined values are explicit JSON nulls."""

from dataclasses import dataclass
import math
from decimal import Decimal, localcontext


@dataclass(frozen=True)
class Metric:
    function: object
    direction: str
    version: str


METRICS = {}


def metric_definitions(names):
    return {n: {"version": METRICS[n].version, "direction": METRICS[n].direction} for n in names}


def decimal_audit(targets, predictions, observed, reported, tolerance=1e-12):
    """Independent Decimal50 check of the built-in magnitude metrics."""
    with localcontext() as ctx:
        ctx.prec = 50
        pairs = [
            (Decimal(str(y)), Decimal(str(p)))
            for y, p, keep in zip(targets, predictions, observed)
            if keep
        ]
        if not pairs:
            return {"status": "empty", "n": 0}
        n = Decimal(len(pairs))
        errors = [p - y for y, p in pairs]
        mae = sum((abs(d) for d in errors), Decimal(0)) / n
        mse = sum((d * d for d in errors), Decimal(0)) / n
        mean = sum((y for y, _ in pairs), Decimal(0)) / n
        ss = sum(((y - mean) ** 2 for y, _ in pairs), Decimal(0))
        r2_value = None if len(pairs) < 2 or ss == 0 else 1 - n * mse / ss
        values = {"mae": mae, "mse": mse, "rmse": mse.sqrt(), "r2": r2_value}
        for key, value in values.items():
            if key not in reported:
                continue
            if value is None:
                if reported[key] is not None:
                    raise ValueError(f"Decimal audit failed: {key}")
            elif reported[key] is None or abs(float(value) - reported[key]) > tolerance:
                raise ValueError(f"Decimal audit failed: {key}")
        return {
            "status": "passed",
            "precision": 50,
            "tolerance": tolerance,
            "values": {k: str(v) if v is not None else None for k, v in values.items()},
        }


def register_metric(name, function, *, direction, version="1"):
    """Register before evaluating/training; duplicate names are rejected."""
    if not name or name == "n" or name in METRICS or direction not in ("min", "max"):
        raise ValueError(f"Invalid or duplicate metric: {name}")
    if not callable(function) or not version:
        raise ValueError("A callable and a version are required")
    METRICS[name] = Metric(function, direction, version)


def rank(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            result[k] = (i + j - 1) / 2 + 1
        i = j
    return result


def spearman(y, p):
    if len(y) < 2 or len(set(y)) < 2 or len(set(p)) < 2:
        return None
    a, b = rank(y), rank(p)
    m = (len(y) + 1) / 2
    return math.fsum((x - m) * (z - m) for x, z in zip(a, b)) / math.sqrt(
        math.fsum((x - m) ** 2 for x in a) * math.fsum((z - m) ** 2 for z in b)
    )


def r2(y, p):
    mu = math.fsum(y) / len(y)
    ss = math.fsum((x - mu) ** 2 for x in y)
    return None if len(y) < 2 or ss == 0 else 1 - math.fsum((x - z) ** 2 for x, z in zip(y, p)) / ss


register_metric(
    "mae", lambda y, p: math.fsum(abs(a - b) for a, b in zip(y, p)) / len(y), direction="min"
)
register_metric(
    "mse", lambda y, p: math.fsum((a - b) ** 2 for a, b in zip(y, p)) / len(y), direction="min"
)
register_metric(
    "rmse",
    lambda y, p: math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(y, p)) / len(y)),
    direction="min",
)
register_metric("r2", r2, direction="max")
register_metric("spearman", spearman, direction="max")


def evaluate_metrics(targets, predictions, observed=None, names=("mae", "rmse", "r2", "spearman")):
    if len(targets) != len(predictions) or (observed is not None and len(observed) != len(targets)):
        raise ValueError("Target, prediction and mask lengths differ")
    if len(set(names)) != len(names) or any(n not in METRICS for n in names):
        raise ValueError("Duplicate or unregistered metrics")
    mask = [True] * len(targets) if observed is None else list(observed)
    if any(type(v) is not bool for v in mask):
        raise ValueError("Observed mask must contain booleans")
    if any(not math.isfinite(v) for v in predictions):
        raise ValueError("Nonfinite prediction")
    y = [float(v) for v, keep in zip(targets, mask) if keep]
    p = [float(v) for v, keep in zip(predictions, mask) if keep]
    if any(not math.isfinite(v) for v in y):
        raise ValueError("Nonfinite observed label")
    result = {"n": len(y)}
    for name in names:
        value = METRICS[name].function(y, p) if y else None
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Metric {name} returned nonfinite value; use None for undefined")
        result[name] = value
    return result
