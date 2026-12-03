"""Checkpoint selection on the validation set (paper, Sec. V-B), from the checkpoints kept by src/train.py.

Each validated checkpoint gets the exact lower limit p_LB^val of its validation safe frequency and the calibration
budget forecast at that value (smallest m <= --m whose certification probability is >= 1 - eta). The selected
checkpoint is:
  1. budget rule:   among those forecast to certify within m, the lowest mean performance;
  2. otherwise the training rule (least excess of the trained safety risk, CVaR or mean, then performance).
Only validation records are read; calibration data never enter this choice. Nothing is written into
--checkpoints_dir; the choice is recorded in the output's metadata ("selection").

  python -m src.select_checkpoint --checkpoints_dir artifacts/trained_models/run.checkpoints \\
      --alpha 0.12 --delta_l 0.025 --m 1200 --eta 0.05 --output artifacts/trained_models/run_selected.eqx
"""
import argparse
import json
import shutil
from pathlib import Path

from src import conformal
from src.robust_objectives import RISKS, selection_key


def score_records(records, *, n_valid, alpha, delta_l, m, eta):
    for record in records:
        n_safe = round((1. - record["violation_rate"]) * n_valid)
        record["p_lb_val"] = conformal.exact_interval(n_safe, n_valid, delta_l, delta_l)[0]
        record["budget_m"] = conformal.forecast_budget(record["p_lb_val"], alpha, delta_l, eta, m)
    return records


def select(records, *, threshold, risk_key):
    by_performance = lambda record: (record["mean_performance"], record["violation_rate"])
    budget = [r for r in records if r["budget_m"] is not None]
    if budget:
        return min(budget, key=by_performance), "budget"
    key = lambda record: selection_key(record["mean_performance"], record[risk_key], threshold)
    finite = [r for r in records if key(r) is not None]
    return min(finite, key=key), "training"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints_dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True, help="Risk level targeted by the selection")
    parser.add_argument("--delta_l", type=float, required=True, help="Lower-bound significance level")
    parser.add_argument("--m", type=int, required=True, help="Calibration size")
    parser.add_argument("--eta", type=float, required=True, help="1 - eta: forecast certification probability")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists")

    records = json.loads((args.checkpoints_dir / "validation_records.json").read_text())
    any_meta = json.loads(Path(str(args.checkpoints_dir / f"upd{records[0]['update']:04d}.eqx") + ".meta.json").read_text())
    n_valid, threshold = int(any_meta["train_config"]["n_valid"]), float(any_meta["constrained"]["safety_threshold"])
    score_records(records, n_valid=n_valid, alpha=args.alpha, delta_l=args.delta_l, m=args.m, eta=args.eta)
    risk_key = "safety_" + RISKS[any_meta["train_config"]["objective"]]
    best, rule = select(records, threshold=threshold, risk_key=risk_key)

    source = args.checkpoints_dir / f"upd{best['update']:04d}.eqx"
    meta = json.loads(Path(str(source) + ".meta.json").read_text())
    meta["selection"] = dict(
        rule=rule, alpha=args.alpha, delta_l=args.delta_l, m=args.m, eta=args.eta,
        selected_update=best["update"], p_lb_val=best["p_lb_val"], forecast_budget_m=best["budget_m"],
        n_candidates=len(records), n_meeting_budget=sum(r["budget_m"] is not None for r in records),
        validation=best)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, args.output)
    Path(str(args.output) + ".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["selection"], indent=1))


if __name__ == "__main__":
    main()
