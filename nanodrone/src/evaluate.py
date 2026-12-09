"""
Held-out evaluation of a trained checkpoint: performance and signed safety over fresh rollouts, written to disk
as metrics, trajectories and a JSON summary. The system is rebuilt from the checkpoint metadata. The
same rollouts, on the calibration key domain, give the certificate (src/certify.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import equinox as eqx
import jax
import mujoco
import numpy as np
from mujoco import mjx

from src.jax_rollout import rollout_metrics
from src.robust_objectives import metric_summary
from src.safety_metrics import CATEGORIES, METRIC_VERSION, positions_from_state
from src.system_configs import SystemSpec
from src.workflow_utils import (build_controller, build_data_init, build_rollout_config, initial_sampling_name,
                                sample_initial_conditions, sample_qvel_disturbances)


def read_metadata(checkpoint_path):
    return json.loads(Path(str(checkpoint_path) + ".meta.json").read_text())


def evaluation_keys(seed, split):
    if split not in ("heldout", "calibration"):
        raise ValueError("Unknown evaluation split")
    tag = 0xCA11B if split == "calibration" else 0x7E57
    return jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), tag))


def load_checkpoint(xml_path, checkpoint_path):
    """Metadata, system, MJX model, data template, rollout config and frozen controller of a checkpoint, after
    checking that it was trained with this safety metric and this MJCF."""
    raw = read_metadata(checkpoint_path)
    saved = raw["constrained"]
    if saved["metric"] != METRIC_VERSION:
        raise ValueError(f"Checkpoint safety metric {saved['metric']!r} differs from {METRIC_VERSION!r}")
    if saved["xml_sha256"] != hashlib.sha256(Path(xml_path).read_bytes()).hexdigest():
        raise ValueError("MJCF differs from constrained training metadata")
    system = SystemSpec.from_dict(raw["system_config"])
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    system.validate(model)
    mx = mjx.put_model(model)
    rc = build_rollout_config(system, model)
    controller = eqx.tree_deserialise_leaves(str(checkpoint_path), build_controller(system, jax.random.PRNGKey(0)))
    return raw, system, mx, mjx.make_data(mx), rc, controller


def evaluate_checkpoint(*, xml_path, checkpoint_path, seed, n_rollouts, microbatch=32,
                        alpha=None, split="heldout"):
    """Rollouts of a frozen checkpoint from fresh initial states and disturbances of the given split."""
    raw, system, mx, template, rc, controller = load_checkpoint(xml_path, checkpoint_path)
    if n_rollouts < 1 or microbatch < 1:
        raise ValueError("Evaluation sample count and microbatch must be positive")
    alpha = float(raw["train_config"]["cvar_alpha"] if alpha is None else alpha)
    if not np.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("Evaluation alpha must be in (0, 1]")
    kx, kd = evaluation_keys(seed, split)
    x0s = sample_initial_conditions(kx, system, n_rollouts)
    disturbances = sample_qvel_disturbances(kd, system, n_rollouts)

    def single(x, d):
        init = build_data_init(template, x, rc.xbar, system)
        return rollout_metrics(controller, mx, init, system.t_end, rc, system, d, return_trajectory=True)[:2]

    run = jax.jit(jax.vmap(single))
    batches = []
    for start in range(0, n_rollouts, microbatch):
        batches.append(tuple(np.asarray(a) for a in run(x0s[start:start+microbatch], disturbances[start:start+microbatch])))
    values, trajectories = (np.concatenate([batch[k] for batch in batches]) for k in range(2))
    if not np.isfinite(trajectories).all():
        raise ValueError("Nonfinite evaluation; samples cannot be filtered")
    summary = metric_summary(values, alpha)
    final_q = np.asarray(jax.vmap(lambda x: positions_from_state(x, system))(trajectories[:, -1]))
    goal_q = np.asarray(positions_from_state(rc.xbar, system))
    goal_error = np.linalg.norm(final_q - goal_q, axis=-1)
    summary.update(system=system.name, n_rollouts=n_rollouts, seed=seed, split=split,
        metric=METRIC_VERSION, cvar_alpha=alpha, sampling=initial_sampling_name(system),
        mean_final_goal_distance=float(goal_error.mean()), max_final_goal_distance=float(goal_error.max()),
        checkpoint_sha256=hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest(),
        metric_columns=["performance", "safety", *CATEGORIES], backend=jax.default_backend())
    return dict(summary=summary, metrics=values, trajectories=trajectories)


def save_evaluation(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "eval_summary.json").exists():
        raise FileExistsError("Use a fresh evaluation output directory")
    for name, value in result.items():
        if name != "summary":
            np.save(output_dir / (name + ".npy"), value)
    (output_dir / "eval_summary.json").write_text(json.dumps(result["summary"], indent=2, allow_nan=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml_path", type=str, default="assets/mjcf/nanodrones3_3d.xml")
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--n_rollouts", type=int, default=1024)
    parser.add_argument("--eval_batch_size", type=int, default=32, help="Rollouts per chunk; bounds peak memory.")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--safety_alpha", type=float, default=None, help="Defaults to the checkpoint's CVaR alpha.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_checkpoint(xml_path=args.xml_path, checkpoint_path=args.checkpoint_path,
        seed=args.seed, n_rollouts=args.n_rollouts, microbatch=args.eval_batch_size, alpha=args.safety_alpha)
    save_evaluation(result, args.output_dir)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
