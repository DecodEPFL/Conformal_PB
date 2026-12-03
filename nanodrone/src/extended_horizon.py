"""
Extended-horizon simulation (paper, Appendix B): the held-out rollouts of a frozen checkpoint continued to
factor * T steps, with the process disturbance and the learned input schedule zero for t >= T. Writes, for every
rollout, the norm of the boosting input v_t and the largest distance of a drone from its target, at every step,
to extended.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from src.evaluate import evaluation_keys, load_checkpoint
from src.jax_rollout import rollout_metrics
from src.safety_metrics import positions_from_state
from src.workflow_utils import build_data_init, sample_initial_conditions, sample_qvel_disturbances


def extended_rollouts(*, xml_path, checkpoint_path, seed, n_rollouts, factor, microbatch):
    """||v_t|| (n_rollouts, factor * T) and the worst-drone position error (n_rollouts, factor * T + 1)."""
    _, system, mx, template, rc, controller = load_checkpoint(xml_path, checkpoint_path)
    steps = factor * system.t_end
    kx, kd = evaluation_keys(seed, "heldout")
    x0s = sample_initial_conditions(kx, system, n_rollouts)
    disturbances = sample_qvel_disturbances(kd, system, n_rollouts)
    disturbances = jnp.concatenate(
        (disturbances, jnp.zeros((n_rollouts, steps - system.t_end, disturbances.shape[-1]), disturbances.dtype)), 1)
    goal = positions_from_state(rc.xbar, system)

    def single(x, d):
        init = build_data_init(template, x, rc.xbar, system)
        _, states, v = rollout_metrics(controller, mx, init, steps, rc, system, d, return_trajectory=True)
        error = jax.vmap(lambda s: jnp.max(jnp.linalg.norm(positions_from_state(s, system) - goal, axis=-1)))(states)
        return jnp.linalg.norm(v, axis=-1), error

    run = jax.jit(jax.vmap(single))
    batches = [tuple(np.asarray(a) for a in run(x0s[i:i + microbatch], disturbances[i:i + microbatch]))
               for i in range(0, n_rollouts, microbatch)]
    return tuple(np.concatenate([batch[k] for batch in batches]) for k in range(2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xml_path", type=str, default="assets/mjcf/nanodrones3_3d.xml")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--n_rollouts", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1001, help="Held-out seed, as in src/evaluate.py.")
    parser.add_argument("--factor", type=int, default=4, help="Simulated horizon in multiples of T.")
    parser.add_argument("--eval_batch_size", type=int, default=32, help="Rollouts per chunk; bounds peak memory.")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    if args.factor < 1:
        parser.error("--factor must be at least 1")
    output = args.output_dir / "extended.npz"
    if output.exists():
        raise FileExistsError(f"{output} exists")
    v_norm, position_error = extended_rollouts(xml_path=args.xml_path, checkpoint_path=args.checkpoint_path,
        seed=args.seed, n_rollouts=args.n_rollouts, factor=args.factor, microbatch=args.eval_batch_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, v_norm=v_norm, position_error=position_error)
    print(f"[written] {output}", flush=True)


if __name__ == "__main__":
    main()
