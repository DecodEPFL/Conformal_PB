"""
Risk measures and the safety-constrained objective (Eq. (21)): the exact empirical CVaR, the Lagrangian of
constrained_cvar (mean performance and the CVaR of the safety metric) and constrained_mean (the baseline,
with the mean of the safety metric), both over the full design set; and the summaries and the training rule
that training, selection and evaluation share.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from src.safety_metrics import CATEGORIES

Array = jax.Array

# constrained_mean is the baseline: same primal-dual scheme, E[Psi_safe] <= threshold.
RISKS = {"constrained_cvar": "cvar", "constrained_mean": "mean"}
OBJECTIVES = tuple(RISKS)


def empirical_cvar_weights(costs: Array, alpha: float) -> Array:
    """Exact upper-tail weights; alpha is a static tail probability.

    Fractional boundary mass is shared uniformly across ties. The weights are a
    subgradient of min_tau [tau + mean(relu(costs - tau)) / alpha]. All samples
    must be real (unpadded); nonfinite samples invalidate the entire result.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("CVaR alpha must be finite and in (0, 1].")
    costs = jnp.asarray(costs)
    if costs.ndim != 1 or costs.size == 0:
        raise ValueError("CVaR costs must be a nonempty 1D array.")
    costs = costs.astype(jnp.result_type(costs.dtype, jnp.float32))
    mass = alpha * costs.size
    boundary = jnp.sort(costs)[costs.size - math.ceil(mass)]
    above = costs > boundary
    tied = costs == boundary
    tie_count = jnp.maximum(jnp.sum(tied), 1)
    if mass <= 1.0:
        # This is exactly the maximum, also for alpha below the dtype's range.
        weights = tied.astype(costs.dtype) / tie_count
    else:
        remaining = jnp.asarray(mass, costs.dtype) - jnp.sum(above)
        weights = (above.astype(costs.dtype) + tied * remaining / tie_count) / mass
    finite = jnp.all(jnp.isfinite(costs))
    return jax.lax.stop_gradient(jnp.where(finite, weights, jnp.nan))


def empirical_cvar_loss(costs: Array, alpha: float) -> Array:
    """Empirical CVaR with tau minimized out, including fractional tail mass."""
    weights = empirical_cvar_weights(costs, alpha)
    return jnp.sum(weights * jnp.asarray(costs))


def safety_risk(scores, alpha, risk):
    return empirical_cvar_loss(scores, alpha) if risk == "cvar" else jnp.mean(scores)


def _microbatches(a, microbatch):
    """``a`` padded with copies of its first entry to a multiple of microbatch, shape (chunks, microbatch, ...)."""
    chunks = -(-int(a.shape[0]) // microbatch)
    pad = chunks * microbatch - int(a.shape[0])
    padded = jnp.concatenate((a, jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])))
    return padded.reshape((chunks, microbatch) + a.shape[1:])


def chunked_metrics(metric_fn, params, x0s, dists, *, microbatch):
    """Full-design vector metrics, with padding removed before any reduction."""
    n = int(x0s.shape[0])
    if n < 1 or microbatch < 1:
        raise ValueError("sample count and microbatch must be positive")

    def forward(_, batch):
        return None, jax.vmap(lambda x, d: metric_fn(params, x, d))(*batch)

    _, values = jax.lax.scan(forward, None, (_microbatches(x0s, microbatch), _microbatches(dists, microbatch)))
    return values.reshape((-(-n // microbatch) * microbatch,) + values.shape[2:])[:n]


def constrained_value_and_grad(metric_fn, params, x0s, dists, *, alpha,
                               dual, performance_scale, threshold, microbatch, risk):
    """Exact full-design Lagrangian mean performance / performance_scale + dual * (safety risk - threshold).

    metric_fn returns at least [performance, safety]. Both passes evaluate the
    same fixed data and parameters. The safety risk is the exact CVaR (tail weights
    are exact CVaR subgradients) or, for risk="mean", the mean (uniform weights).
    Returns (Lagrangian, controller gradient, [mean performance, safety risk]).
    """
    values = jax.lax.stop_gradient(chunked_metrics(
        metric_fn, params, x0s, dists, microbatch=microbatch,
    ))
    n = int(x0s.shape[0])
    if risk == "cvar":
        weights = empirical_cvar_weights(values[:, 1], alpha)
    else:
        weights = jnp.full((n,), 1. / n, values.dtype)
    perf = jnp.mean(values[:, 0])
    risk_value = jnp.sum(weights * values[:, 1])
    value = perf / performance_scale + dual * (risk_value - threshold)
    chunks = -(-n // microbatch)
    pad = chunks * microbatch - n
    perf_weights = jnp.pad(jnp.full((n,), 1. / (n * performance_scale)), (0, pad))
    safe_weights = jnp.pad(dual * weights, (0, pad))

    def weighted(p, xs, ds, wp, ws):
        v = jax.vmap(lambda x, d: metric_fn(p, x, d))(xs, ds)
        return jnp.sum(wp * v[:, 0] + ws * v[:, 1])

    def backward(acc, batch):
        grad = jax.grad(weighted)(params, *batch)
        return jax.tree_util.tree_map(lambda a, b: a + b, acc, grad), None

    zero = jax.tree_util.tree_map(jnp.zeros_like, params)
    grads, _ = jax.lax.scan(backward, zero, (
        _microbatches(x0s, microbatch), _microbatches(dists, microbatch), perf_weights.reshape(chunks, microbatch),
        safe_weights.reshape(chunks, microbatch),
    ))
    return value, grads, jnp.stack((perf, risk_value))


def selection_key(performance, safety_risk_value, threshold):
    """Training rule: feasible checkpoints (safety risk <= threshold) by performance, then the others by
    their excess risk."""
    if not np.isfinite([performance, safety_risk_value]).all():
        return None
    if safety_risk_value <= threshold:
        return (0, performance, 0.)
    return (1, safety_risk_value - threshold, performance)


def metric_summary(values, alpha, risk="cvar"):
    values = np.asarray(values)
    if not np.isfinite(values[:, :2]).all() or np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("Nonfinite metrics; samples cannot be filtered")
    result = dict(mean_performance=float(values[:, 0].mean()),
                  performance_cvar=float(empirical_cvar_loss(values[:, 0], alpha)),
                  safety_cvar=float(empirical_cvar_loss(values[:, 1], alpha)),
                  violation_rate=float(np.mean(values[:, 1] > 0)),
                  worst_signed_violation=float(values[:, 1].max()))
    for index, category in enumerate(CATEGORIES):
        result[category + "_violation_rate"] = float(np.mean(values[:, index + 2] > 0))
    if risk == "mean":
        result["safety_mean"] = float(values[:, 1].mean())
    return result
