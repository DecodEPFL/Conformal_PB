"""
Setup shared by training (train.py) and evaluation (evaluate.py): the controller, the rollout
configuration, initial-state and disturbance sampling, and MJX data initialisation.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import mujoco
import numpy as np

from src.jax_models import Controller
from src.jax_rollout import RolloutConfig, data_with_state
from src.safety_metrics import signed_components
from src.system_configs import SystemSpec

Array = jax.Array


def build_controller(system: SystemSpec, key: Array) -> Controller:
    """The REN controller of the system; ``key`` draws its initial parameters."""
    return Controller(
        n=system.state_dim,
        m=system.control_dim,
        n_xi=system.n_xi,
        l=system.l,
        key=key,
        t_end=system.t_end,
        std_ini_param=system.std_ini_param,
        output_amplification=system.output_amplification,
        psi_u_inner_output_gain=system.psi_u_inner_output_gain,
    )


def build_rollout_config(system: SystemSpec, mj_model: mujoco.MjModel) -> RolloutConfig:
    """Rollout settings of the system, from its config and the MJCF."""
    xbar = system.xbar_array()
    ctrlrange = np.asarray(mj_model.actuator_ctrlrange, dtype=np.float32)
    return RolloutConfig(
        n_agents=system.n_agents,
        qpos_dim_per_entity=system.qpos_dim_per_entity,
        qvel_dim_per_entity=system.qvel_dim_per_entity,
        entity_state_dim=system.entity_state_dim,
        controls_per_entity=system.controls_per_entity,
        quaternion_indices_per_entity=system.quaternion_indices_per_entity,
        xbar=xbar,
        Q=system.Q(dtype=xbar.dtype),
        cost_terms=system.task.cost_terms,
        controller_inputs=system.task.controller_inputs,
        ctrl_low=jnp.asarray(system.policy_control_low, dtype=xbar.dtype),
        ctrl_high=jnp.asarray(system.policy_control_high, dtype=xbar.dtype),
        control_center=jnp.asarray(system.control_center, dtype=xbar.dtype),
        actuator_ctrl_low=jnp.asarray(ctrlrange[:, 0], dtype=xbar.dtype),
        actuator_ctrl_high=jnp.asarray(ctrlrange[:, 1], dtype=xbar.dtype),
        control_interface_params=system.control_interface.params,
    )


def initial_states_feasible(x0_batch: Array, system: SystemSpec) -> np.ndarray:
    """Whether each initial state is safe under the signed safety metric (clearances included)."""
    return np.asarray(jax.vmap(lambda x: jnp.max(signed_components(x, system)) <= 0)(x0_batch))


def initial_sampling_name(system: SystemSpec) -> str:
    return "conditioned_on_initial_safety" if system.feasible_initial_states else "original"


def sample_initial_conditions(key: Array, system: SystemSpec, n_samples: int) -> Array:
    """Gaussian initial states around x0. With feasible_initial_states, unsafe samples are redrawn in place
    and safe ones are kept: the distribution is conditioned on initial safety, with neither clipping nor a
    change of the noise scale.
    """
    samples = _gaussian_initial_conditions(key, system, n_samples)
    if not system.feasible_initial_states:
        return samples
    bad = np.flatnonzero(~initial_states_feasible(samples, system))
    for round_index in range(1, 1001):
        if not bad.size:
            return samples
        extra = _gaussian_initial_conditions(jr.fold_in(key, round_index), system, n_samples)
        good = np.flatnonzero(initial_states_feasible(extra, system))[:bad.size]
        samples = samples.at[bad[:good.size]].set(extra[good])
        bad = bad[good.size:]
    if bad.size:
        raise RuntimeError("Could not draw feasible initial states; check geometry and std_ini.")
    return samples


def _gaussian_initial_conditions(key: Array, system: SystemSpec, n_samples: int) -> Array:
    """Sample noisy initial states and renormalize quaternion blocks."""
    x0 = system.x0_array()
    init_noise_mask = system.init_noise_mask(dtype=x0.dtype)
    noise = jr.normal(key, (n_samples, x0.shape[0]), dtype=x0.dtype)
    samples = x0[None, :] + float(system.std_ini) * noise * init_noise_mask[None, :]
    for agent in range(system.n_agents):
        offset = agent * system.entity_state_dim
        for block in system.quaternion_indices_per_entity:
            idx = jnp.asarray([offset + int(i) for i in block], dtype=jnp.int32)
            quat = jnp.take(samples, idx, axis=1)
            quat = quat / jnp.maximum(
                jnp.linalg.norm(quat, axis=1, keepdims=True),
                jnp.asarray(1.0e-8, dtype=samples.dtype),
            )
            samples = samples.at[:, idx].set(quat)
    return samples


def sample_qvel_disturbances(key: Array, system: SystemSpec, n_samples: int) -> Array:
    """Draw per-step Gaussian qvel disturbances for each rollout, shape (n_samples, t_end, nv). The draw of
    step t is added to the velocities before the control of step t, so the t = 0 draw perturbs the initial
    velocities."""
    dtype = jnp.float32
    qvel_dim = system.n_agents * system.qvel_dim_per_entity
    disturbance = system.qvel_disturbance
    mask = jnp.tile(jnp.asarray(disturbance.mask_per_entity, dtype=dtype), system.n_agents)
    noise = jr.normal(key, (n_samples, system.t_end, qvel_dim), dtype=dtype)
    return float(disturbance.std) * noise * mask[None, None, :]


def build_data_init(data_template: Any, x_real0: Array, x_prediction0: Array, system: SystemSpec):
    """Create the initial scan carry for real and predicted MJX states."""
    dims = dict(qpos_dim=system.qpos_dim_per_entity, qvel_dim=system.qvel_dim_per_entity)
    u0 = jnp.zeros((system.control_dim,), dtype=x_real0.dtype)
    data_real0 = data_with_state(data_template, x_real0, u0, **dims)
    data_prediction0 = data_with_state(data_template, x_prediction0, u0, **dims)
    xi0 = jnp.zeros((system.n_xi,), dtype=x_real0.dtype)
    return (data_real0, data_prediction0, xi0)
