# Nanodrone navigation study

Code and results of the multi-nano-drone study (Sec. V-B and Appendix B) of the paper. Three Crazyflie 2.0
quadrotors, simulated in MJX, are steered by a performance-boosting controller (an acyclic REN + a PD
pre-stabilizer). The risk-aware controller is trained with a CVaR safety constraint and the baseline with a mean
safety constraint (risk neutral).

## Environment

```bash
conda env create -f env/conda-gpu.yml   # jaxmjx_gpu: everything, training and --rerun need a CUDA 12 GPU
conda env create -f env/conda-cpu.yml   # jaxmjx: reproduction from the results, evaluation, videos
```

Run every command from this folder. mujoco-mjx prints `Failed to import warp` when imported; the message is
harmless.

## Reproducing the paper's results

```bash
python reproduce_nanodrone.py           # from the shipped results
python reproduce_nanodrone.py --rerun   # reruns every rollout on a GPU
```

The default run recomputes, from the results in `controllers/`, the values of Theorem 2 (k\* and alpha_des),
Table II (held-out cost and violation rate, certificates), the numbers of Sec. V-B and Fig. 6
(`figures/nanodrone_trajectories_3d.pdf`). With `--rerun`, the held-out and calibration rollouts of all six
controllers and the extended-horizon simulation of Appendix B are run again. The tables are written to
`artifacts/reproduce/tables.txt`.

## Contents

```text
nanodrone/
├── README.md
├── reproduce_nanodrone.py          # Reproduce tables, certificates and trajectory figures
├── env/
│   ├── conda-gpu.yml              # CUDA 12 environment: training and full reproduction
│   └── conda-cpu.yml              # CPU environment: saved results, evaluation and videos
├── scripts/
│   └── train_nanodrone.sh         # Train, select a checkpoint and evaluate one controller
├── controllers/                   # Six trained controllers and saved results for Table II
│   ├── baseline/                  # Mean safety constraint, seed 3
│   ├── baseline_seed4/
│   ├── baseline_seed5/
│   ├── risk_aware/                # CVaR safety constraint, seed 3
│   ├── risk_aware_seed4/
│   └── risk_aware_seed5/
├── assets/
│   ├── config/nanodrones3_3d.json # Task configuration
│   └── mjcf/nanodrones3_3d.xml    # MuJoCo scene
├── external/
│   └── mujoco_menagerie/
│       └── bitcraze_crazyflie_2/  # Crazyflie meshes, MIT licence and provenance
├── artifacts/                     # Generated training, evaluation and reproduction outputs
├── figures/                       # Generated trajectory figures
└── src/
    ├── __init__.py
    ├── train.py                   # controller training (Eq. (21))
    ├── select_checkpoint.py       # checkpoint selection on the validation set
    ├── evaluate.py                # held-out rollouts and performance/safety metrics
    ├── certify.py                 # calibration rollouts and certificate generation
    ├── conformal.py               # statistical certificate and DKWM comparison
    ├── extended_horizon.py        # extended-horizon experiment
    ├── visualize.py               # MP4 videos of saved rollouts
    ├── jax_models.py              # REN controller and PD pre-stabilizer
    ├── jax_rollout.py             # differentiable MJX rollouts
    ├── safety_metrics.py          # safety scores
    ├── robust_objectives.py       # performance and safety objectives
    ├── system_configs.py          # system configuration
    └── workflow_utils.py          # shared experiment setup
```

Each controller folder contains its checkpoint (`model.eqx`), metadata (`model.eqx.meta.json`),
certification settings (`protocol.json`), certificate (`certificate.json`), held-out results (`heldout.npz`)
and calibration results (`calibration.npz`). The seed-3 folders also include `figure_rollouts.npz` for the
trajectory figure. The Crazyflie mesh licence and source information are in `LICENSE` and `PROVENANCE.md`
under `external/mujoco_menagerie/bitcraze_crazyflie_2/`.

## Training a controller

```bash
scripts/train_nanodrone.sh risk_aware 4   # or baseline, default seed is 3
```

```bash
python -m src.certify --checkpoint_path artifacts/trained_models/risk_aware_seed4_selected.eqx --seed 4104
```

## Videos

```bash
python -m src.visualize --trajectories artifacts/reproduce/heldout/risk_aware/trajectories.npy --show_traces
```

The trajectories are written by `python reproduce_nanodrone.py --rerun`. On a machine without a display, set
`MUJOCO_GL=egl` (or `osmesa`).
