"""
Safety certificate of a frozen controller (paper, Sec. III-B): m fresh calibration rollouts, the exact
two-sided bounds on P(Psi_safe <= tau_safe), the verdict and, for comparison, the DKWM interval at the same
total delta. The interval numerics are in src/conformal.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src import conformal
from src.evaluate import evaluate_checkpoint, save_evaluation


def safety_certificate(scores, *, threshold, alpha, delta_l, delta_u):
    """Exact two-sided certificate of P(Psi_safe <= threshold), its verdict and the DKWM interval."""
    if not np.isfinite(threshold):
        raise ValueError("Safety threshold must be finite")
    scores = np.asarray(scores)
    if scores.ndim != 1 or scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError("Expected one finite safety score per calibration trajectory")
    m, n_safe = int(scores.size), int(np.sum(scores <= threshold))
    p_lb, p_ub = conformal.exact_interval(n_safe, m, delta_l, delta_u)
    dkwm_lb, dkwm_ub = conformal.dkwm_interval(n_safe, m, delta_l + delta_u)
    return dict(alpha=alpha, delta_l=delta_l, delta_u=delta_u, safety_threshold=threshold,
        m=m, n_safe=n_safe, p_hat=n_safe / m, k_star=conformal.k_star(m, alpha, delta_l),
        p_lb=p_lb, p_ub=p_ub, verdict=conformal.verdict(p_lb, p_ub, alpha),
        dkwm=dict(delta=delta_l + delta_u, p_lb=dkwm_lb, p_ub=dkwm_ub,
                  verdict=conformal.verdict(dkwm_lb, dkwm_ub, alpha)))


def certify_checkpoint(args):
    output = Path(args.output_dir) / (args.run_name or "safety_calibration")
    if output.exists():
        raise FileExistsError(f"{output} exists: every calibration needs a fresh output (and a fresh seed)")
    result = evaluate_checkpoint(xml_path=args.xml_path, checkpoint_path=args.checkpoint_path,
        seed=args.seed, n_rollouts=args.m_cert, microbatch=args.eval_batch_size, alpha=args.alpha,
        split="calibration")
    certificate = safety_certificate(result["metrics"][:, 1], threshold=args.tau_safe, alpha=args.alpha,
                                     delta_l=args.delta_l, delta_u=args.delta_u)
    certificate.update(checkpoint=str(args.checkpoint_path), checkpoint_sha256=result["summary"]["checkpoint_sha256"],
        metric=result["summary"]["metric"], sampling=result["summary"]["sampling"], calibration_seed=args.seed)
    save_evaluation(result, output)
    (output / "certificate.json").write_text(json.dumps(certificate, indent=2, allow_nan=False))
    print(json.dumps(certificate, indent=2), flush=True)
    return certificate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint_path", type=Path, required=True,
                        help="Frozen constrained_cvar or constrained_mean checkpoint.")
    parser.add_argument("--tau_safe", type=float, default=0.0, help="Safety threshold.")
    parser.add_argument("--alpha", type=float, default=0.12)
    parser.add_argument("--delta_l", type=float, default=0.025, help="Significance level of the lower bound.")
    parser.add_argument("--delta_u", type=float, default=0.025, help="Significance level of the upper bound.")
    parser.add_argument("--m_cert", type=int, default=1200)
    parser.add_argument("--seed", type=int, required=True, help="Calibration seed; never reuse one.")
    parser.add_argument("--xml_path", type=Path, default=Path("assets/mjcf/nanodrones3_3d.xml"))
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, default=Path("artifacts/certification"))
    parser.add_argument("--run_name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    certify_checkpoint(parse_args())


if __name__ == "__main__":
    main()
