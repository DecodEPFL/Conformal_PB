#!/usr/bin/env bash
# Trains one of the paper's two controllers from scratch, selects it on the validation set and evaluates it
# on held-out rollouts.
# Training needs a GPU (env/conda-gpu.yml).
#   risk_aware  constrained_cvar: E[Psi_perf]/s + lambda (CVaR_alpha_train(Psi_safe) - tau_safe), Eq. (21), with
#               s = max(1, mean performance of the initial controller on the design set)
#   baseline    constrained_mean: the same design with E[Psi_safe] in place of the CVaR
# Shared settings: seed 3 by default, 1024 design and 512 validation trajectories, 400 full-design updates,
# Adam lr 1e-3, gradient clip 1, validation every 5 updates, dual ascent (init 1, lr 1, every 5 updates),
# alpha_train = 0.08 <= alpha_des = 0.0876 (Theorem 2: alpha = 0.12, m = 1200, delta_L = 0.025, 1 - eta = 0.95).
# Usage: scripts/train_nanodrone.sh risk_aware|baseline [seed]
set -euo pipefail

case "${1:-}" in
  risk_aware) OBJECTIVE=constrained_cvar ;;
  baseline) OBJECTIVE=constrained_mean ;;
  *) echo "usage: $0 risk_aware|baseline [seed]" >&2; exit 2 ;;
esac
SEED="${2:-3}"
if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then echo "seed must be a nonnegative integer" >&2; exit 2; fi
NAME="$1"
if [ "$SEED" != 3 ]; then NAME="${NAME}_seed${SEED}"; fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-python}"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_deterministic_ops=true"
CONFIG=assets/config/nanodrones3_3d.json
SIZES=(--n_train 1024 --n_valid 512 --epochs 400 --validation_period 5)
N_EVAL=1024
if [ "${SMOKE:-0}" = "1" ]; then
  NAME="${NAME}_smoke"
  SIZES=(--n_train 8 --n_valid 8 --epochs 2 --validation_period 1)
  N_EVAL=8
  mkdir -p artifacts
  "$PY" -c "import json, sys; c = json.load(open(sys.argv[1])); c['t_end'] = 8; json.dump(c, open(sys.argv[2], 'w'))" \
    "$CONFIG" "artifacts/${NAME}.json"
  CONFIG="artifacts/${NAME}.json"
fi
MODEL="artifacts/trained_models/${NAME}.eqx"
for path in "$MODEL" "artifacts/trained_models/${NAME}.checkpoints" "artifacts/trained_models/${NAME}_selected.eqx" \
    "artifacts/training/${NAME}.curve.jsonl" "artifacts/eval_results/${NAME}"; do
  if [ -e "$path" ]; then echo "exists: $path" >&2; exit 1; fi
done
mkdir -p artifacts/trained_models artifacts/training

"$PY" -m src.train \
  --xml_path assets/mjcf/nanodrones3_3d.xml --system_config_path "$CONFIG" \
  --objective "$OBJECTIVE" --cvar_alpha 0.08 --seed "$SEED" "${SIZES[@]}" --batch_size 32 \
  --learning_rate 1e-3 --grad_clip_norm 1.0 \
  --safety_threshold 0 --dual_init 1 --learning_rate_dual 1.0 --dual_update_period 5 \
  --save_path "$MODEL" --learning_curve_path "artifacts/training/${NAME}.curve.jsonl"
"$PY" -m src.select_checkpoint --checkpoints_dir "artifacts/trained_models/${NAME}.checkpoints" \
  --alpha 0.12 --delta_l 0.025 --m 1200 --eta 0.05 --output "artifacts/trained_models/${NAME}_selected.eqx"
"$PY" -m src.evaluate --xml_path assets/mjcf/nanodrones3_3d.xml \
  --checkpoint_path "artifacts/trained_models/${NAME}_selected.eqx" \
  --safety_alpha 0.12 --n_rollouts "$N_EVAL" --eval_batch_size 32 --seed 1001 \
  --output_dir "artifacts/eval_results/${NAME}"
