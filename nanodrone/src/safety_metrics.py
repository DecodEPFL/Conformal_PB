"""Signed, dimensionless safety scores of the drones in a state.

Each drone is a cylinder along its body axis that must keep a clearance to the rendered hazards
(ellipsoids), the ground barriers (boxes) and the other drones; the drone centre must stay inside the
workspace bounds shrunk by workspace_margin on each axis. Positive means violation; nonpositive means safe.
"""
import jax
import jax.numpy as jnp
import numpy as np

METRIC_VERSION = "body_cylinder_support_distance_v1"
CATEGORIES = ("pair", "workspace", "box", "ellipsoid")


def positions_from_state(x, system):
    """Centre of each agent, shape (n_agents, 3), from the flat state."""
    x = jnp.asarray(x)
    pos_idx = jnp.asarray(tuple(int(i) for i in system.position_indices), dtype=jnp.int32)
    x_by_entity = jnp.reshape(x, (-1, system.entity_state_dim))
    return jnp.take(x_by_entity, pos_idx, axis=-1)


@jax.custom_jvp
def finite_norm(x):
    """Euclidean norm with the zero subgradient at coincidence."""
    return jnp.sqrt(jnp.sum(x * x, axis=-1))


@finite_norm.defjvp
def _finite_norm_jvp(primals, tangents):
    x, = primals
    dx, = tangents
    norm = finite_norm(x)
    return norm, jnp.sum(x * dx, axis=-1) / jnp.where(norm > 0, norm, 1.)


def _unit_directions(n):
    """Fibonacci sphere: n near-uniform unit directions."""
    k = np.arange(n) + 0.5
    z = 1. - 2. * k / n
    phi = np.pi * (1. + 5. ** 0.5) * k
    r = np.sqrt(1. - z * z)
    return np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=-1)


# Separating directions of the body distance. Fewer directions only underestimate distances.
DIRECTIONS = _unit_directions(1024)


def _body_axes(x, system):
    """World z axis of each agent's body frame, from its (w, x, y, z) quaternion."""
    entity = jnp.reshape(x, (system.n_agents, system.entity_state_dim))
    quat = entity[:, jnp.asarray(system.quaternion_indices_per_entity[0])]
    qw, qx, qy, qz = (quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)).T
    return jnp.stack((2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)), axis=-1)


def _body_support(u, axis, body):
    """Support function of the cylinder (radius, half_height) along `axis`, in directions u."""
    along = u @ axis
    return body.radius * finite_norm(u - along[..., None] * axis) + body.half_height * jnp.abs(along)


def _body_gap(offset, support, body_axes):
    """Distance between two convex sets whose centres differ by `offset`, given the sum of
    their support functions (negative when they overlap): the largest separation over
    DIRECTIONS plus the directions where the optimum often lies exactly, i.e. the coordinate
    axes (box faces), the body axes (cylinder caps, where the support function has a kink)
    and the offset itself. Any set of directions gives a lower bound on the distance.

    The gradient is taken with the maximizing direction held fixed.
    """
    eye = jnp.eye(3, dtype=offset.dtype)
    length = finite_norm(offset)
    along = jnp.where(length > 0, offset / jnp.where(length > 0, length, 1.), eye[2])
    special = jnp.concatenate((eye, jnp.stack(body_axes), along[None]))
    u = jax.lax.stop_gradient(jnp.concatenate((jnp.asarray(DIRECTIONS, offset.dtype), special, -special)))
    best = u[jnp.argmax(jax.lax.stop_gradient(u @ offset - support(u)))]
    return best @ offset - support(best)


def agent_components(x, system):
    """Scores attributed to each agent, shape (n_agents, len(CATEGORIES)): its own workspace, box and
    ellipsoid scores, and the largest score of the pairs it belongs to. Pairs, boxes and ellipsoids use the
    body cylinder; the workspace category uses the drone centre.
    """
    body, n = system.body, system.n_agents
    q, axes = positions_from_state(x, system), _body_axes(x, system)
    absent = jnp.full((n,), -jnp.inf, x.dtype)
    pair = box = ellipsoid = absent

    def score(a, offset, support, body_axes):
        gap = _body_gap(offset, lambda u: _body_support(u, axes[a], body) + support(u), body_axes)
        return (body.clearance - gap) / body.radius

    def obstacle_scores(obstacles, support):
        return jnp.stack([jnp.max(jnp.stack([score(a, q[a] - jnp.asarray(ob.center, x.dtype), support(ob), [axes[a]])
                                             for ob in obstacles])) for a in range(n)])

    margin = jnp.asarray(system.workspace_margin, x.dtype)
    b = jnp.asarray(system.bounds, x.dtype).reshape(-1, 2)
    scale = (b[:, 1] - b[:, 0]) / 2 - margin
    workspace = jnp.max(jnp.maximum(b[:, 0] + margin - q, q - b[:, 1] + margin) / scale, axis=-1)
    if n > 1:
        pairs = {(a, c): score(a, q[a] - q[c], lambda u, c=c: _body_support(u, axes[c], body), [axes[a], axes[c]])
                 for a, c in zip(*np.triu_indices(n, 1))}
        pair = jnp.stack([jnp.max(jnp.stack([s for key, s in pairs.items() if a in key])) for a in range(n)])
    if system.box_obstacles:
        box = obstacle_scores(system.box_obstacles,
                              lambda ob: lambda u: jnp.abs(u) @ jnp.asarray(ob.half_extents, x.dtype))
    if system.obstacles:
        ellipsoid = obstacle_scores(system.obstacles,
                                    lambda ob: lambda u: finite_norm(u * jnp.asarray(ob.radii, x.dtype)))
    return jnp.stack((pair, workspace, box, ellipsoid), axis=-1)


def signed_components(x, system):
    """One maximum per category, over the agents of agent_components. An absent category is -inf, never
    active."""
    return jnp.max(agent_components(x, system), axis=0)
