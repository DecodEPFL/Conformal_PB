"""
Training. Loads the MJCF and the system config, builds a REN controller, samples the design and validation
sets, and trains by primal-dual descent-ascent on the safety-constrained objective (src/robust_objectives.py):
constrained_cvar (the paper's risk-aware design, Eq. (21)) or constrained_mean (the same design with the
mean). Every validated checkpoint is kept for the selection on the validation set (src/select_checkpoint.py);
the best one under the training rule is also saved at --save_path. Each checkpoint has a .meta.json file.
The option defaults are the paper's recipe (scripts/train_nanodrone.sh).
Training needs a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import mujoco
import numpy as np
import optax
from mujoco import mjx

from src.jax_models import Controller
from src.jax_rollout import rollout_metrics
from src.robust_objectives import (OBJECTIVES, RISKS, chunked_metrics, constrained_value_and_grad, metric_summary,
                                   safety_risk, selection_key)
from src.safety_metrics import METRIC_VERSION, signed_components
from src.system_configs import SystemSpec
from src.workflow_utils import (build_controller, build_data_init, build_rollout_config, initial_sampling_name,
                                sample_initial_conditions, sample_qvel_disturbances)


def validate_config(config):
    if not 0 < config.cvar_alpha <= 1 or not np.isfinite(config.cvar_alpha):
        raise ValueError("CVaR alpha must be finite and in (0, 1]")
    if min(config.n_train, config.n_valid, config.epochs, config.batch_size, config.validation_period,
           config.dual_update_period) < 1:
        raise ValueError("Sample counts, updates, batch size and update periods must be positive")
    if not np.isfinite([config.safety_threshold, config.dual_init, config.learning_rate_dual]).all():
        raise ValueError("Threshold and dual settings must be finite")
    if config.dual_init < 0 or config.learning_rate_dual < 0:
        raise ValueError("Dual initialization and learning rate must be nonnegative")


def initial_safety_bound(x0s, system, alpha, threshold, *, split, risk="cvar"):
    """Monotonicity: CVaR(max_t S_t) >= CVaR(S_0) (and likewise for the mean), on this finite split."""
    scores = jax.vmap(lambda x: jnp.max(signed_components(x, system)))(x0s)
    value = float(safety_risk(scores, alpha, risk))
    if not np.isfinite(value):
        raise ValueError(f"Nonfinite initial-state safety scores in {split}")
    if value > threshold:
        raise ValueError(
            f"Empirically infeasible {split}: initial-state safety {'CVaR' if risk == 'cvar' else 'mean'}={value:.8g} "
            f"> threshold={threshold:.8g}, so no controller can satisfy the trajectory bound on this split. "
            "Change the threshold or the initial-state distribution."
        )
    return value


def build_metric_fn(static_controller, *, mjx_model, data_template, rollout_config, system, x_prediction0):
    def single(params, x, disturbances):
        controller = eqx.combine(params, static_controller)
        init = build_data_init(data_template, x, x_prediction0, system)
        return rollout_metrics(controller, mjx_model, init, system.t_end, rollout_config, system, disturbances)
    return single


def all_finite(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))


def atomic_update(optimizer, params, state, grads, value):
    """Reject a failed update atomically, including overflow in optimizer state."""
    updates, new_state = optimizer.update(grads, state, params)
    candidate = optax.apply_updates(params, updates)
    ok = all_finite((value, grads, candidate, new_state))
    params, state = jax.lax.cond(ok, lambda _: (candidate, new_state), lambda _: (params, state), None)
    return params, state, ok


def dual_ascent(dual, residual, learning_rate):
    return jnp.maximum(0., dual + learning_rate * residual)


def save_metadata(checkpoint_path, metadata):
    Path(str(checkpoint_path) + ".meta.json").write_text(json.dumps(metadata, indent=2))


def train_constrained(config, *, system, system_config, controller, mjx_model, data_template,
                      rollout_config, train_data, validation_data, save_path):
    """Primal-dual training (Eq. (21)); ``system_config`` is the JSON config of ``system``, stored with
    every checkpoint."""
    started_at = time.monotonic()
    name, risk = config.objective, RISKS[config.objective]
    risk_key = "safety_" + risk
    initial_bounds, initial_errors = {}, []
    for split, data in (("design", train_data), ("validation", validation_data)):
        try:
            initial_bounds[split] = initial_safety_bound(
                data[0], system, config.cvar_alpha, config.safety_threshold, split=split, risk=risk)
        except ValueError as exc:
            initial_errors.append(str(exc))
    if initial_errors:
        raise ValueError("\n".join(initial_errors))
    print(f"[{name}] exact full-design updates; batch_size controls memory.", flush=True)
    params, static = eqx.partition(controller, eqx.is_inexact_array)
    single = build_metric_fn(static, mjx_model=mjx_model, data_template=data_template,
        rollout_config=rollout_config, system=system,
        x_prediction0=rollout_config.xbar)
    evaluate = jax.jit(lambda p, x, d: chunked_metrics(single, p, x, d, microbatch=config.batch_size))
    initial = metric_summary(evaluate(params, *train_data), config.cvar_alpha, risk)
    scale = max(1., initial["mean_performance"])
    transforms = []
    if config.grad_clip_norm > 0:
        transforms.append(optax.clip_by_global_norm(config.grad_clip_norm))
    transforms.append(optax.adam(config.learning_rate))
    optimizer = optax.chain(*transforms)
    state = optimizer.init(params)
    dual = jnp.asarray(config.dual_init, dtype=train_data[0].dtype)

    @jax.jit
    def step(p, state, dual, design_x, design_d):
        value, grads, stats = constrained_value_and_grad(
            single, p, design_x, design_d, alpha=config.cvar_alpha, dual=dual,
            performance_scale=scale, threshold=config.safety_threshold, microbatch=config.batch_size,
            risk=risk,
        )
        p, state, ok = atomic_update(optimizer, p, state, grads, value)
        return p, state, ok, value, stats

    attempted = successful = dual_updates = 0
    best_key = best_params = best_metrics = None
    best_epoch = -1
    validation = None

    def metadata(metrics, epoch):
        return {
            "train_config": vars(config),
            "system_config": system_config,
            "constrained": {"metric": METRIC_VERSION,
                "xml_sha256": hashlib.sha256(Path(config.xml_path).read_bytes()).hexdigest(),
                "performance_scale": scale,
                "safety_threshold": config.safety_threshold, "alpha": config.cvar_alpha,
                "lambda_value": float(dual), "initial_safety_bounds": initial_bounds,
                "sampling": initial_sampling_name(system), "validation": metrics, "selected_epoch": epoch,
                "status": "feasible" if metrics[risk_key] <= config.safety_threshold else "no_feasible_checkpoint",
                "attempted_updates": attempted, "successful_updates": successful, "dual_updates": dual_updates},
        }

    kept = Path(save_path).with_suffix(".checkpoints")
    records = []

    def keep(epoch):
        """Every validated checkpoint, numbered by completed updates (0 = initial controller)."""
        path = kept / f"upd{epoch + 1:04d}.eqx"
        kept.mkdir(parents=True, exist_ok=True)
        eqx.tree_serialise_leaves(path, eqx.combine(params, static))
        save_metadata(path, metadata(validation, epoch))
        records.append(dict(update=epoch + 1, lambda_value=float(dual), **validation))
        (kept / "validation_records.json").write_text(json.dumps(records, indent=1))

    def validate_and_save(epoch):
        nonlocal best_key, best_params, best_metrics, best_epoch, validation
        try:
            validation = metric_summary(evaluate(params, *validation_data), config.cvar_alpha, risk)
        except ValueError:
            validation = None
            return
        keep(epoch)
        key = selection_key(validation["mean_performance"], validation[risk_key], config.safety_threshold)
        if best_key is None or key < best_key:
            best_key, best_params, best_metrics, best_epoch = key, params, validation, epoch
            eqx.tree_serialise_leaves(save_path, eqx.combine(params, static))
            save_metadata(save_path, metadata(validation, epoch))

    def log(epoch, status, train_stats=None):
        """One line of the learning curve (--learning_curve_path), after each update."""
        if config.learning_curve_path is None:
            return
        point = {"epoch": epoch, "status": status, "elapsed_training_seconds": time.monotonic() - started_at,
            "attempted_updates": attempted, "successful_updates": successful, "dual_updates": dual_updates,
            "lambda_value": float(dual), "performance_scale": scale,
            "train_mean_performance": None if train_stats is None else train_stats[0],
            "train_" + risk_key: None if train_stats is None else train_stats[1],
            "validation": validation, "selected_epoch": best_epoch,
            "best_val": None if best_metrics is None else best_metrics["mean_performance"],
            "feasibility_status": None if best_key is None else ("feasible" if best_key[0] == 0 else "no_feasible_checkpoint")}
        path = Path(config.learning_curve_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(point, allow_nan=False) + "\n")

    validate_and_save(-1)
    log(-1, "initialized")
    last_epoch = -1
    for epoch in range(config.epochs):
        params, state, ok, value, stats = step(params, state, dual, *train_data)
        ok = bool(ok)  # host sync: the dual schedule counts successful updates
        attempted += 1
        successful += int(ok)
        if ok and successful % config.dual_update_period == 0:
            candidate = dual_ascent(dual, stats[1] - config.safety_threshold, config.learning_rate_dual)
            if bool(jnp.isfinite(candidate)):
                dual = candidate
                dual_updates += 1
        last_epoch = epoch
        if (epoch + 1) % config.validation_period == 0 or epoch + 1 == config.epochs:
            validate_and_save(epoch)
            print(f"[{name}] epoch={epoch} updates={successful}/{attempted} "
                  f"lambda={float(dual):.6g} validation={validation}", flush=True)
        finite_stats = [float(v) if np.isfinite(float(v)) else None for v in stats]
        log(epoch, "training" if ok else "skipped_nonfinite", finite_stats)
    if successful == 0:
        raise RuntimeError(f"No update succeeded: the gradients of all {attempted} updates were not finite, so the "
                           "controller was not trained. Training needs a GPU (env/conda-gpu.yml).")
    if best_params is None:
        raise RuntimeError("No finite validation candidate; no checkpoint selected")
    log(last_epoch, "complete")
    return eqx.combine(best_params, static), best_metrics["mean_performance"]


def train(config: argparse.Namespace) -> tuple[Controller, float]:
    """Train one controller; return the best one under the training rule and its validation performance."""
    validate_config(config)
    system_config = json.loads(Path(config.system_config_path).read_text())
    spec = SystemSpec.from_dict(system_config)
    mj_model = mujoco.MjModel.from_xml_path(config.xml_path)
    spec.validate(mj_model)
    mjx_model = mjx.put_model(mj_model)
    rollout_config = build_rollout_config(spec, mj_model)

    save_path = Path(config.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Eight subkeys, five of them used, which fixes the data and the initialisation of each seed.
    key_model, key_train, key_valid, _, key_train_disturbance, key_valid_disturbance, _, _ = jr.split(
        jr.PRNGKey(config.seed), 8
    )

    initial_states = {
        "design": sample_initial_conditions(key_train, spec, config.n_train),
        "validation": sample_initial_conditions(key_valid, spec, config.n_valid),
    }
    train_qvel_disturbances = sample_qvel_disturbances(key_train_disturbance, spec, config.n_train)
    valid_qvel_disturbances = sample_qvel_disturbances(key_valid_disturbance, spec, config.n_valid)

    return train_constrained(
        config, system=spec, system_config=system_config, controller=build_controller(spec, key_model),
        mjx_model=mjx_model, data_template=mjx.make_data(mjx_model),
        rollout_config=rollout_config,
        train_data=(initial_states["design"], train_qvel_disturbances),
        validation_data=(initial_states["validation"], valid_qvel_disturbances),
        save_path=save_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--objective", choices=OBJECTIVES, required=True)
    parser.add_argument("--save_path", type=str, required=True,
                        help="Best checkpoint under the training rule; all validated checkpoints go to "
                             "<save_path stem>.checkpoints/.")
    parser.add_argument("--xml_path", type=str, default="assets/mjcf/nanodrones3_3d.xml")
    parser.add_argument("--system_config_path", type=str, default="assets/config/nanodrones3_3d.json")
    parser.add_argument("--seed", type=int, default=3,
                        help="Draws the controller initialization and the design and validation sets.")
    parser.add_argument("--n_train", type=int, default=1024, help="Design trajectories.")
    parser.add_argument("--n_valid", type=int, default=512, help="Validation trajectories.")
    parser.add_argument("--epochs", type=int, default=400, help="Full-design updates.")
    parser.add_argument("--validation_period", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Microbatch size; every update uses all n_train samples, the batch size only limits memory.")
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--grad_clip_norm", type=float, default=1.0, help="Global gradient-norm clip; 0 disables it.")
    parser.add_argument("--cvar_alpha", type=float, default=0.08, help="alpha_train of the safety CVaR.")
    parser.add_argument("--safety_threshold", type=float, default=0.0,
                        help="tau_safe of the safety constraint in Eq. (21).")
    parser.add_argument("--dual_init", type=float, default=1.0)
    parser.add_argument("--learning_rate_dual", type=float, default=1.0)
    parser.add_argument("--dual_update_period", type=int, default=5, help="Successful updates between dual steps.")
    parser.add_argument("--learning_curve_path", type=str, default=None, help="Optional JSONL: one line per update, plus an initial and a final line.")
    return parser.parse_args()


def main() -> None:
    config = parse_args()
    _, best_val = train(config)
    print(f"saved_best_model={config.save_path}")
    print(f"best_validation_mean_performance={best_val:.6f}")


if __name__ == "__main__":
    main()
