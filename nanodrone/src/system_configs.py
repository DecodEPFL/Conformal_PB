"""
The system: the JSON config (assets/config/nanodrones3_3d.json) parsed into frozen dataclasses. Parsing is
strict, every key is required and no other key is accepted; SystemSpec.validate checks the values against
each other and against the MJCF.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import jax
import jax.numpy as jnp

Array = jax.Array

COST_TERMS = ("state_l2", "control_l2")
COST_WHERE = ("running", "terminal", "both")

CONTROL_INTERFACE = "quadrotor_attitude_mixer"
PRE_STAB_MODE = "quadrotor_position"
INPUT_BLOCK = "imc_residual"
COST_PARAMS = {"state_l2": {"target": "xbar", "use_Q": True}, "control_l2": {}}
# Gains of the attitude mixer and of the pre-stabilizer, in control_interface.params.
INTERFACE_PARAMS = (
    "arm_length", "yaw_reaction_coeff", "roll_kp", "roll_kd", "pitch_kp", "pitch_kd", "yaw_rate_kp",
    "rotor_min", "rotor_max", "quaternion_indices", "omega_indices",
    "pre_stab_kp_xy", "pre_stab_kd_xy", "pre_stab_kp_z", "pre_stab_kd_z", "pre_stab_max_tilt",
    "pre_stab_max_thrust_delta", "pre_stab_kp_yaw", "pre_stab_max_yaw_rate",
)


def _floats(values) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


def _ints(values) -> tuple[int, ...]:
    return tuple(int(v) for v in values)


def _freeze_json(value: Any) -> Any:
    """Hashable form of a JSON value (dicts become sorted key-value pairs), for static rollout fields."""
    if isinstance(value, dict):
        return tuple((str(k), _freeze_json(v)) for k, v in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_freeze_json(v) for v in value)
    return value


def _build(cls, raw: dict[str, Any], **converted: Any):
    """``cls`` from the JSON object ``raw``, which must have exactly the fields of ``cls``."""
    expected = {f.name for f in fields(cls)}
    if set(raw) != expected:
        raise ValueError(f"{cls.__name__}: missing keys {sorted(expected - set(raw))}, "
                         f"unknown keys {sorted(set(raw) - expected)}")
    return cls(**{**raw, **converted})


@dataclass(frozen=True)
class ObstacleSpec:
    """Ellipsoid obstacle (floating hazard) of the safety metric: centre and semi-axes."""

    center: tuple[float, ...]
    radii: tuple[float, ...]


@dataclass(frozen=True)
class BoxObstacleSpec:
    """Axis-aligned box obstacle (ground barrier) of the safety metric: centre and half extents."""

    center: tuple[float, ...]
    half_extents: tuple[float, ...]


@dataclass(frozen=True)
class BodySpec:
    """Bounding cylinder of each agent, along its body z axis, for the safety metric.

    The pair, box and ellipsoid safety scores use the distance between this body and the other agents'
    bodies or the obstacle surfaces, with a single ``clearance``. The workspace score uses the agent centre.
    """

    radius: float
    half_height: float
    clearance: float


@dataclass(frozen=True)
class QVelDisturbanceSpec:
    """Per-step Gaussian kick on the agents' velocities: standard deviation and per-component mask."""

    std: float
    mask_per_entity: tuple[float, ...]


@dataclass(frozen=True)
class ControlInterfaceSpec:
    """Map from policy controls to actuator commands, and its gains (also those of the pre-stabilizer)."""

    type: str
    params: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class CostTermSpec:
    """One term of the performance cost."""

    type: str
    weight: float
    where: str
    params: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class ControllerInputSpec:
    """One block of the REN input signal."""

    type: str
    scale: float
    clip: float


@dataclass(frozen=True)
class TaskSpec:
    """Performance cost and REN input of the task."""

    cost_terms: tuple[CostTermSpec, ...]
    controller_inputs: tuple[ControllerInputSpec, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TaskSpec":
        return _build(
            cls, raw,
            cost_terms=tuple(
                _build(CostTermSpec, t, weight=float(t["weight"]), params=_freeze_json(t["params"]))
                for t in raw["cost_terms"]
            ),
            controller_inputs=tuple(
                _build(ControllerInputSpec, b, scale=float(b["scale"]), clip=float(b["clip"]))
                for b in raw["controller_inputs"]
            ),
        )


@dataclass(frozen=True)
class SystemSpec:
    """Everything task-specific that rollout, training, evaluation and the safety metric need.

    For every agent, the flat state is [qpos entries..., qvel entries...] with qpos_dim_per_entity and
    qvel_dim_per_entity entries.
    """

    name: str
    description: str

    n_agents: int
    qpos_dim_per_entity: int
    qvel_dim_per_entity: int
    controls_per_entity: int
    position_indices: tuple[int, ...]
    quaternion_indices_per_entity: tuple[tuple[int, ...], ...]
    state_labels_per_entity: tuple[str, ...]
    control_labels_per_entity: tuple[str, ...]
    policy_control_low: tuple[float, ...]
    policy_control_high: tuple[float, ...]
    control_interface: ControlInterfaceSpec

    x0: tuple[float, ...]
    xbar: tuple[float, ...]
    q_diag_per_entity: tuple[float, ...]
    init_noise_mask_per_entity: tuple[float, ...]

    t_end: int
    n_xi: int
    l: int
    std_ini: float

    workspace_margin: tuple[float, ...]
    bounds: tuple[float, ...]
    obstacles: tuple[ObstacleSpec, ...]
    box_obstacles: tuple[BoxObstacleSpec, ...]

    pre_stab_mode: str
    output_amplification: float
    psi_u_inner_output_gain: float
    std_ini_param: float
    use_sp: bool

    qvel_disturbance: QVelDisturbanceSpec
    control_center: tuple[float, ...]
    feasible_initial_states: bool
    task: TaskSpec
    body: BodySpec

    @property
    def entity_state_dim(self) -> int:
        return self.qpos_dim_per_entity + self.qvel_dim_per_entity

    @property
    def state_dim(self) -> int:
        return self.n_agents * self.entity_state_dim

    @property
    def control_dim(self) -> int:
        return self.n_agents * self.controls_per_entity

    def x0_array(self) -> Array:
        return jnp.asarray(self.x0, dtype=jnp.float32)

    def xbar_array(self) -> Array:
        return jnp.asarray(self.xbar, dtype=jnp.float32)

    def init_noise_mask(self, *, dtype=jnp.float32) -> Array:
        return jnp.tile(jnp.asarray(self.init_noise_mask_per_entity, dtype=dtype), self.n_agents)

    def Q(self, *, dtype=jnp.float32) -> Array:
        per_entity = jnp.diag(jnp.asarray(self.q_diag_per_entity, dtype=dtype))
        return jnp.kron(jnp.eye(self.n_agents, dtype=dtype), per_entity)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SystemSpec":
        return _build(
            cls, raw,
            position_indices=_ints(raw["position_indices"]),
            quaternion_indices_per_entity=tuple(_ints(b) for b in raw["quaternion_indices_per_entity"]),
            state_labels_per_entity=tuple(raw["state_labels_per_entity"]),
            control_labels_per_entity=tuple(raw["control_labels_per_entity"]),
            policy_control_low=_floats(raw["policy_control_low"]),
            policy_control_high=_floats(raw["policy_control_high"]),
            control_interface=_build(ControlInterfaceSpec, raw["control_interface"],
                                     params=_freeze_json(raw["control_interface"]["params"])),
            x0=_floats(raw["x0"]),
            xbar=_floats(raw["xbar"]),
            q_diag_per_entity=_floats(raw["q_diag_per_entity"]),
            init_noise_mask_per_entity=_floats(raw["init_noise_mask_per_entity"]),
            workspace_margin=_floats(raw["workspace_margin"]),
            bounds=_floats(raw["bounds"]),
            obstacles=tuple(_build(ObstacleSpec, o, center=_floats(o["center"]), radii=_floats(o["radii"]))
                            for o in raw["obstacles"]),
            box_obstacles=tuple(
                _build(BoxObstacleSpec, o, center=_floats(o["center"]), half_extents=_floats(o["half_extents"]))
                for o in raw["box_obstacles"]
            ),
            qvel_disturbance=_build(QVelDisturbanceSpec, raw["qvel_disturbance"],
                                    std=float(raw["qvel_disturbance"]["std"]),
                                    mask_per_entity=_floats(raw["qvel_disturbance"]["mask_per_entity"])),
            control_center=_floats(raw["control_center"]),
            task=TaskSpec.from_dict(raw["task"]),
            body=_build(BodySpec, raw["body"], **{k: float(v) for k, v in raw["body"].items()}),
        )

    def validate(self, mj_model: Any) -> None:
        """Check the values against each other and against the MJCF; raise ValueError on the first problem."""
        def require(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(f"System '{self.name}': {message}")

        d, finite = self.entity_state_dim, lambda values: all(math.isfinite(v) for v in values)
        params = dict(self.control_interface.params)
        require(mj_model.nq == self.n_agents * self.qpos_dim_per_entity
                and mj_model.nv == self.n_agents * self.qvel_dim_per_entity,
                f"the MJCF has nq={mj_model.nq}, nv={mj_model.nv}; the config expects n_agents times "
                "qpos_dim_per_entity and qvel_dim_per_entity")
        require(mj_model.nu == self.control_dim, f"the MJCF has nu={mj_model.nu}, the config {self.control_dim} controls")
        require(self.control_interface.type == CONTROL_INTERFACE, f"control_interface.type must be {CONTROL_INTERFACE!r}")
        require(self.pre_stab_mode == PRE_STAB_MODE, f"pre_stab_mode must be {PRE_STAB_MODE!r}")
        require(self.controls_per_entity == 4,
                "controls_per_entity must be 4: collective thrust, roll, pitch and yaw-rate commands")
        require(self.use_sp, "use_sp must be true: the controller always has its input schedule")
        require(len(self.x0) == len(self.xbar) == self.state_dim, f"x0 and xbar need {self.state_dim} entries")
        require(len(self.q_diag_per_entity) == len(self.init_noise_mask_per_entity)
                == len(self.state_labels_per_entity) == d,
                f"q_diag_per_entity, init_noise_mask_per_entity and state_labels_per_entity need {d} entries")
        require(len(self.control_labels_per_entity) == self.controls_per_entity,
                f"control_labels_per_entity needs {self.controls_per_entity} entries")
        require(len(self.policy_control_low) == len(self.policy_control_high) == len(self.control_center)
                == self.control_dim, f"policy bounds and control_center need {self.control_dim} entries")
        require(all(lo < c < hi for lo, c, hi in zip(self.policy_control_low, self.control_center,
                                                     self.policy_control_high)),
                "control_center must lie strictly inside the policy bounds")
        require(len(self.position_indices) == 3 and all(0 <= i < d for i in self.position_indices),
                "position_indices must be three indices of the agent state")
        require(len(self.quaternion_indices_per_entity) == 1 and len(self.quaternion_indices_per_entity[0]) == 4
                and all(0 <= i < d for i in self.quaternion_indices_per_entity[0]),
                "quaternion_indices_per_entity must be one block of four indices of the agent state")
        require(set(params) == set(INTERFACE_PARAMS),
                f"control_interface.params needs exactly the keys {sorted(INTERFACE_PARAMS)}")
        require(params["arm_length"] > 0 and params["yaw_reaction_coeff"] > 0,
                "arm_length and yaw_reaction_coeff must be positive")
        require(tuple(params["quaternion_indices"]) == self.quaternion_indices_per_entity[0]
                and len(params["omega_indices"]) == 3 and all(0 <= i < d for i in params["omega_indices"]),
                "control_interface quaternion_indices must equal quaternion_indices_per_entity, and "
                "omega_indices must be three indices of the agent state")
        require(bool(mj_model.actuator_ctrllimited.all())
                and (mj_model.actuator_ctrlrange[:, 0] == params["rotor_min"]).all()
                and (mj_model.actuator_ctrlrange[:, 1] == params["rotor_max"]).all(),
                "every MJCF actuator must be ctrl-limited to [rotor_min, rotor_max]")
        require(self.qvel_disturbance.std >= 0
                and len(self.qvel_disturbance.mask_per_entity) == self.qvel_dim_per_entity,
                f"qvel_disturbance needs std >= 0 and {self.qvel_dim_per_entity} mask entries")
        require(self.t_end >= 1, "t_end must be positive")
        require(len(self.task.cost_terms) > 0 and all(
            t.type in COST_TERMS and t.where in COST_WHERE and dict(t.params) == COST_PARAMS[t.type]
            for t in self.task.cost_terms),
            f"task.cost_terms need types in {COST_TERMS}, where in {COST_WHERE} and the params {COST_PARAMS}")
        require(len(self.task.controller_inputs) == 1 and self.task.controller_inputs[0].type == INPUT_BLOCK
                and self.task.controller_inputs[0].scale >= 0 and self.task.controller_inputs[0].clip > 0,
                f"task.controller_inputs needs one {INPUT_BLOCK!r} block with scale >= 0 and clip > 0")
        body = self.body
        require(finite((body.radius, body.half_height, body.clearance)) and body.radius > 0
                and body.half_height > 0 and body.clearance >= 0,
                "body needs a positive radius and half_height and a nonnegative clearance")
        require(len(self.workspace_margin) == 3 and finite(self.workspace_margin) and min(self.workspace_margin) >= 0,
                "workspace_margin needs three nonnegative values, one per axis")
        require(len(self.bounds) == 6 and finite(self.bounds)
                and all(hi - lo > 2 * r for lo, hi, r in zip(self.bounds[::2], self.bounds[1::2], self.workspace_margin)),
                "bounds need six finite values with an interior wider than 2 workspace_margin on every axis")
        for ob in (*self.obstacles, *self.box_obstacles):
            size = ob.radii if isinstance(ob, ObstacleSpec) else ob.half_extents
            require(len(ob.center) == len(size) == 3 and finite((*ob.center, *size)) and min(size) > 0,
                    "obstacles need a finite 3D centre and positive dimensions")
