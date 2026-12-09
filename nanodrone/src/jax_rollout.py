"""
Differentiable rollout engine. Defines the JAX lax.scan loop that advances MJX
physics, applies the REN controller, maps policy controls to actuators, and
turns the configured cost terms into the performance cost.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from mujoco import mjx

from src.safety_metrics import signed_components

RolloutCarry = tuple[Any, Any, jax.Array]


# Fraction of the policy range, on each side of control_center, that the tanh squash leaves unreached.
CONTROL_MARGIN = 0.05


class RolloutConfig(eqx.Module):
    """Everything the rollout reads: agent layout, goal, cost, policy and actuator bounds, interface gains."""

    n_agents: int = eqx.field(static=True)
    qpos_dim_per_entity: int = eqx.field(static=True)
    qvel_dim_per_entity: int = eqx.field(static=True)
    entity_state_dim: int = eqx.field(static=True)
    controls_per_entity: int = eqx.field(static=True)
    quaternion_indices_per_entity: tuple[tuple[int, int, int, int], ...] = eqx.field(static=True)
    xbar: jax.Array
    Q: jax.Array
    cost_terms: tuple[Any, ...] = eqx.field(static=True)
    controller_inputs: tuple[Any, ...] = eqx.field(static=True)
    ctrl_low: jax.Array
    ctrl_high: jax.Array
    control_center: jax.Array
    actuator_ctrl_low: jax.Array
    actuator_ctrl_high: jax.Array
    control_interface_params: tuple[tuple[str, Any], ...] = eqx.field(static=True)


def state_to_qpos_qvel(x: jax.Array, *, qpos_dim: int, qvel_dim: int) -> tuple[jax.Array, jax.Array]:
    """Convert flat per-agent state to MuJoCo qpos/qvel."""
    x = jnp.asarray(x)
    entity_state_dim = qpos_dim + qvel_dim
    x_by_entity = jnp.reshape(x, (-1, entity_state_dim))
    qpos = jnp.reshape(x_by_entity[:, :qpos_dim], (-1,))
    qvel = jnp.reshape(x_by_entity[:, qpos_dim:], (-1,))
    return qpos, qvel


def extract_flat_state(data: Any, config: RolloutConfig) -> jax.Array:
    """Extract flat per-agent state from MuJoCo qpos/qvel."""
    qpos_by_entity = jnp.reshape(data.qpos, (-1, config.qpos_dim_per_entity))
    qvel_by_entity = jnp.reshape(data.qvel, (-1, config.qvel_dim_per_entity))
    x = jnp.concatenate((qpos_by_entity, qvel_by_entity), axis=-1)
    return jnp.reshape(x, (-1,))


def data_with_state(data: Any, x: jax.Array, ctrl: jax.Array, *, qpos_dim: int, qvel_dim: int) -> Any:
    """Return MJX data with qpos, qvel, and ctrl replaced from flat arrays."""
    qpos, qvel = state_to_qpos_qvel(x, qpos_dim=qpos_dim, qvel_dim=qvel_dim)
    ctrl = jnp.asarray(ctrl, dtype=data.ctrl.dtype)
    return data.replace(
        qpos=jnp.asarray(qpos, dtype=data.qpos.dtype),
        qvel=jnp.asarray(qvel, dtype=data.qvel.dtype),
        ctrl=ctrl,
    )


def _normalize_quat(q: jax.Array) -> jax.Array:
    return q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1.0e-8, dtype=q.dtype))


def _quat_conj(q: jax.Array) -> jax.Array:
    return jnp.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)


def _quat_mul(a: jax.Array, b: jax.Array) -> jax.Array:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return jnp.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=a.dtype,
    )


def quaternion_error(q: jax.Array, target: jax.Array) -> jax.Array:
    """Return a small-angle quaternion error vector in state coordinates."""
    q = _normalize_quat(q)
    target = _normalize_quat(target)
    rel = _quat_mul(q, _quat_conj(target))
    rel = jnp.where(rel[0] < 0.0, -rel, rel)
    return jnp.array([0.0, 2.0 * rel[1], 2.0 * rel[2], 2.0 * rel[3]], dtype=q.dtype)


def state_error_with_quaternions(x: jax.Array, target: jax.Array, config: RolloutConfig) -> jax.Array:
    """State error, with each agent's quaternion block replaced by its orientation error."""
    err = jnp.asarray(x) - jnp.asarray(target, dtype=jnp.asarray(x).dtype)
    for agent in range(config.n_agents):
        offset = agent * config.entity_state_dim
        for block in config.quaternion_indices_per_entity:
            idx = jnp.asarray([offset + int(i) for i in block], dtype=jnp.int32)
            q_err = quaternion_error(jnp.take(x, idx, axis=0), jnp.take(target, idx, axis=0))
            err = err.at[idx].set(q_err)
    return err


def _cost_term_value(spec: Any, x: jax.Array, u: jax.Array, config: RolloutConfig) -> jax.Array:
    """One cost term: state_l2 is the quaternion-aware (x - xbar)^T Q (x - xbar), control_l2 is |u|^2."""
    if spec.type == "state_l2":
        target = jnp.asarray(config.xbar, dtype=x.dtype)
        q = jnp.asarray(config.Q, dtype=x.dtype)
        dx = state_error_with_quaternions(x, target, config)
        return jnp.sum((q @ dx) * dx)
    return jnp.sum(u**2)


def _generic_loss(phase: str, x: jax.Array, u: jax.Array, config: RolloutConfig) -> jax.Array:
    """Weighted sum of the cost terms that apply in ``phase`` ("running" or "terminal")."""
    total = jnp.zeros((), dtype=x.dtype)
    for term in config.cost_terms:
        if term.where in (phase, "both"):
            total = total + term.weight * _cost_term_value(term, x, u, config)
    return total


def step_loss(x: jax.Array, u: jax.Array, config: RolloutConfig) -> jax.Array:
    return _generic_loss("running", x, u, config)


def terminal_loss(x_final: jax.Array, config: RolloutConfig) -> jax.Array:
    return _generic_loss("terminal", x_final, jnp.zeros_like(config.ctrl_low, dtype=x_final.dtype), config)


def pre_stabilizing_control(x: jax.Array, config: RolloutConfig) -> jax.Array:
    """Quadrotor position pre-stabilizer (pre_stab_mode "quadrotor_position"): a simple outer loop that
    writes small [collective_thrust, roll_cmd, pitch_cmd, yaw_rate_cmd] commands in the policy space.
    """
    params = dict(config.control_interface_params)
    xbar = jnp.asarray(config.xbar, dtype=x.dtype)
    x_by_entity = jnp.reshape(x, (config.n_agents, config.entity_state_dim))
    xbar_by_entity = jnp.reshape(xbar, (config.n_agents, config.entity_state_dim))

    pos = x_by_entity[:, 0:3]
    goal = xbar_by_entity[:, 0:3]
    quat = x_by_entity[:, 3:7]
    vel = x_by_entity[:, 7:10]

    e = goal - pos

    kp_xy = jnp.asarray(float(params["pre_stab_kp_xy"]), dtype=x.dtype)
    kd_xy = jnp.asarray(float(params["pre_stab_kd_xy"]), dtype=x.dtype)
    kp_z = jnp.asarray(float(params["pre_stab_kp_z"]), dtype=x.dtype)
    kd_z = jnp.asarray(float(params["pre_stab_kd_z"]), dtype=x.dtype)
    kp_yaw = jnp.asarray(float(params["pre_stab_kp_yaw"]), dtype=x.dtype)

    max_tilt = jnp.asarray(float(params["pre_stab_max_tilt"]), dtype=x.dtype)
    max_thrust_delta = jnp.asarray(float(params["pre_stab_max_thrust_delta"]), dtype=x.dtype)
    max_yaw_rate = jnp.asarray(float(params["pre_stab_max_yaw_rate"]), dtype=x.dtype)

    collective_delta = kp_z * e[:, 2] - kd_z * vel[:, 2]
    collective_delta = jnp.clip(collective_delta, -max_thrust_delta, max_thrust_delta)

    ax = kp_xy * e[:, 0] - kd_xy * vel[:, 0]
    ay = kp_xy * e[:, 1] - kd_xy * vel[:, 1]
    psi = jax.vmap(_quat_to_yaw)(quat)
    cpsi = jnp.cos(psi)
    spsi = jnp.sin(psi)
    pitch_cmd = cpsi * ax + spsi * ay
    roll_cmd = -(-spsi * ax + cpsi * ay)

    roll_cmd = jnp.clip(roll_cmd, -max_tilt, max_tilt)
    pitch_cmd = jnp.clip(pitch_cmd, -max_tilt, max_tilt)

    psi_ref = jax.vmap(_quat_to_yaw)(xbar_by_entity[:, 3:7])
    yaw_err = jnp.arctan2(jnp.sin(psi_ref - psi), jnp.cos(psi_ref - psi))
    yaw_rate_cmd = jnp.clip(kp_yaw * yaw_err, -max_yaw_rate, max_yaw_rate)

    u_by_entity = jnp.stack(
        [collective_delta, roll_cmd, pitch_cmd, yaw_rate_cmd],
        axis=-1,
    )
    return jnp.reshape(u_by_entity, (-1,))


def controller_feedback_signal(x_real: jax.Array, x_prediction: jax.Array, config: RolloutConfig) -> jax.Array:
    """REN input: the IMC residual x - x_hat, the disturbance reconstructed by the nominal model, scaled and
    clipped as configured by the single imc_residual block of task.controller_inputs."""
    block = config.controller_inputs[0]
    clip = jnp.asarray(block.clip, dtype=x_real.dtype)
    return jnp.clip(jnp.asarray(block.scale, dtype=x_real.dtype) * (x_real - x_prediction), -clip, clip)


def squash_control(u_raw: jax.Array, config: RolloutConfig) -> jax.Array:
    """Map the raw policy output into the policy range with a tanh on each side of control_center, which
    keeps a nonzero gradient everywhere."""
    low = jnp.asarray(config.ctrl_low, dtype=u_raw.dtype)
    high = jnp.asarray(config.ctrl_high, dtype=u_raw.dtype)
    margin = jnp.asarray(CONTROL_MARGIN, dtype=u_raw.dtype)
    center = jnp.asarray(config.control_center, dtype=u_raw.dtype)

    up = (high - center) * (1.0 - margin)
    dn = (center - low) * (1.0 - margin)
    d = u_raw - center
    return center + jnp.where(d >= 0.0, up * jnp.tanh(d / up), dn * jnp.tanh(d / dn))


def _quat_to_roll_pitch(q: jax.Array) -> tuple[jax.Array, jax.Array]:
    q = q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1.0e-8, dtype=q.dtype))
    qw, qx, qy, qz = q
    roll = jnp.arctan2(
        2.0 * (qw * qx + qy * qz),
        1.0 - 2.0 * (qx * qx + qy * qy),
    )
    pitch_sin = jnp.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    pitch = jnp.arcsin(pitch_sin)
    return roll, pitch


def _quat_to_yaw(q: jax.Array) -> jax.Array:
    """Yaw (rotation about world z) from a quaternion, same ZYX family as _quat_to_roll_pitch."""
    q = q / jnp.maximum(jnp.linalg.norm(q), jnp.asarray(1.0e-8, dtype=q.dtype))
    qw, qx, qy, qz = q
    return jnp.arctan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )


def policy_to_actuator_control(x: jax.Array, u_policy: jax.Array, config: RolloutConfig) -> jax.Array:
    """Attitude mixer (control_interface "quadrotor_attitude_mixer"): map the policy commands
    [collective_thrust, roll_cmd, pitch_cmd, yaw_rate_cmd] of each drone to its four rotor thrusts, clipped
    to the actuator bounds."""
    params = dict(config.control_interface_params)
    x_by_entity = jnp.reshape(x, (config.n_agents, config.entity_state_dim))
    u_by_entity = jnp.reshape(u_policy, (config.n_agents, config.controls_per_entity))

    quat_indices = tuple(params["quaternion_indices"])
    omega_indices = tuple(params["omega_indices"])
    arm = jnp.asarray(float(params["arm_length"]), dtype=x.dtype)
    yaw_coeff = jnp.asarray(float(params["yaw_reaction_coeff"]), dtype=x.dtype)
    roll_kp = jnp.asarray(float(params["roll_kp"]), dtype=x.dtype)
    roll_kd = jnp.asarray(float(params["roll_kd"]), dtype=x.dtype)
    pitch_kp = jnp.asarray(float(params["pitch_kp"]), dtype=x.dtype)
    pitch_kd = jnp.asarray(float(params["pitch_kd"]), dtype=x.dtype)
    yaw_rate_kp = jnp.asarray(float(params["yaw_rate_kp"]), dtype=x.dtype)

    q_idx = jnp.asarray(quat_indices, dtype=jnp.int32)
    w_idx = jnp.asarray(omega_indices, dtype=jnp.int32)
    quat = jnp.take(x_by_entity, q_idx, axis=-1)
    omega = jnp.take(x_by_entity, w_idx, axis=-1)
    roll, pitch = jax.vmap(_quat_to_roll_pitch)(quat)

    collective = u_by_entity[:, 0]
    roll_cmd = u_by_entity[:, 1]
    pitch_cmd = u_by_entity[:, 2]
    yaw_rate_cmd = u_by_entity[:, 3]

    tau_x = roll_kp * (roll_cmd - roll) - roll_kd * omega[:, 0]
    tau_y = pitch_kp * (pitch_cmd - pitch) - pitch_kd * omega[:, 1]
    tau_z = yaw_rate_kp * (yaw_rate_cmd - omega[:, 2])

    fl = 0.25 * collective + tau_x / (4.0 * arm) + tau_y / (4.0 * arm) + tau_z / (4.0 * yaw_coeff)
    fr = 0.25 * collective + tau_x / (4.0 * arm) - tau_y / (4.0 * arm) - tau_z / (4.0 * yaw_coeff)
    rr = 0.25 * collective - tau_x / (4.0 * arm) - tau_y / (4.0 * arm) + tau_z / (4.0 * yaw_coeff)
    rl = 0.25 * collective - tau_x / (4.0 * arm) + tau_y / (4.0 * arm) - tau_z / (4.0 * yaw_coeff)
    u_actuator = jnp.reshape(jnp.stack([fl, fr, rr, rl], axis=-1), (-1,))
    return jnp.clip(
        u_actuator,
        jnp.asarray(config.actuator_ctrl_low, dtype=u_actuator.dtype),
        jnp.asarray(config.actuator_ctrl_high, dtype=u_actuator.dtype),
    )


def _apply_qvel_disturbance(data: Any, t: jax.Array, qvel_disturbances: jax.Array) -> Any:
    """Add the sampled qvel disturbance of step t."""
    disturbance_t = jnp.asarray(qvel_disturbances[t], dtype=data.qvel.dtype)
    return data.replace(qvel=data.qvel + disturbance_t)


def _scan_step(
    controller_params: Any,
    mjx_model: mjx.Model,
    config: RolloutConfig,
    carry: RolloutCarry,
    t: jax.Array,
    qvel_disturbances: jax.Array,
) -> tuple[RolloutCarry, dict[str, jax.Array]]:
    """Advance one MJX step and collect rollout diagnostics."""
    data_real, data_prediction, xi = carry

    data_real = _apply_qvel_disturbance(data_real, t, qvel_disturbances)

    x_real = extract_flat_state(data_real, config)
    x_prediction = extract_flat_state(data_prediction, config)

    w_hat = controller_feedback_signal(x_real, x_prediction, config)
    u_boost, xi_next = controller_params.step_from_signal(t, w_hat, xi)
    u_stab = pre_stabilizing_control(x_real, config)
    u_center = jnp.asarray(config.control_center, dtype=u_boost.dtype)
    u_policy_raw = u_center + u_boost + u_stab
    u_policy = squash_control(u_policy_raw, config)
    u_actuator = policy_to_actuator_control(x_real, u_policy, config)

    loss_t = step_loss(x_real, u_policy, config)

    ctrl_real = jnp.asarray(u_actuator, dtype=data_real.ctrl.dtype)
    ctrl_prediction = jnp.asarray(u_actuator, dtype=data_prediction.ctrl.dtype)

    data_real_next = mjx.step(mjx_model, data_real.replace(ctrl=ctrl_real))
    data_prediction_next = mjx.step(mjx_model, data_real.replace(ctrl=ctrl_prediction))

    carry_next = (data_real_next, data_prediction_next, xi_next)
    outputs = {
        "loss": loss_t,
        "x": x_real,
        "v": u_boost,
    }
    return carry_next, outputs


def rollout_metrics(
    controller_params, mjx_model, data_init, t_end, config, system, qvel_disturbances, *, return_trajectory=False,
):
    """Performance and worst signed safety over t_end steps, using the same physics and t_end + 1 states.

    Returns [performance, safety, pair, workspace, box, ellipsoid]; with return_trajectory, also the t_end + 1
    states and the t_end boosting inputs v_t.
    """

    def body(carry, t):
        next_carry, out = _scan_step(
            controller_params, mjx_model, config, carry, t, qvel_disturbances,
        )
        out["safety_components"] = signed_components(out["x"], system)
        return next_carry, out

    final_carry, outputs = jax.lax.scan(body, data_init, jnp.arange(t_end))
    final_x = extract_flat_state(final_carry[0], config)
    performance = jnp.mean(outputs["loss"]) + terminal_loss(final_x, config)
    components = jnp.maximum(jnp.max(outputs["safety_components"], axis=0), signed_components(final_x, system))
    metrics = jnp.concatenate((jnp.stack((performance, jnp.max(components))), components))
    if return_trajectory:
        states = jnp.concatenate((outputs["x"], final_x[None]), axis=0)
        return metrics, states, outputs["v"]
    return metrics

