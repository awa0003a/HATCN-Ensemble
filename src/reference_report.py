#!/usr/bin/env python3
"""
reference_report.py -- step 3 of 3 for the library comparison: align the NeuralForecast forecasts to the test windows
of the main run and test them against HATCN-Ensemble (paired block bootstrap, Diebold-Mariano, Holm over the family).

  python reference_report.py <same data/fold flags> --existing-dir <main output> --reference-dir ref_out --output-dir out
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
import recent_forecasters as R  # noqa: E402
import revcommon as C  # noqa: E402

KEYS = {"PatchTST": "ref_patchtst", "Informer": "ref_informer", "TimesNet": "ref_timesnet"}
NAMES = {"ref_patchtst": "PatchTST (NeuralForecast, tuned)", "ref_informer": "Informer (NeuralForecast, tuned)",
         "ref_timesnet": "TimesNet (NeuralForecast, tuned)"}


def main():
    p = H.build_parser()
    p.set_defaults(output_dir="out_reference", seeds="42,43,44")
    p.add_argument("--existing-dir", required=True)
    p.add_argument("--reference-dir", required=True)
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    store = out / "predictions"
    store.mkdir(parents=True, exist_ok=True)
    fc = pd.read_csv(Path(args.reference_dir) / "reference_forecasts.csv", parse_dates=["cutoff", "target_date"])
    runs = C.load_runs(args.existing_dir)
    delay = int(args.reporting_delay_weeks)
    cover = []
    for model, key in KEYS.items():
        sub = fc[fc.model == model]
        if sub.empty:
            continue
        for r in runs:
            s = sub[(sub.fold == r["fold"]) & (sub.seed == r["seed"])]
            if s.empty:
                raise SystemExit(f"no {model} forecasts for fold {r['fold']} seed {r['seed']}")
            look = {(str(a), pd.Timestamp(b), pd.Timestamp(c)): v
                    for a, b, c, v in zip(s.region, s.cutoff, s.target_date, s.yhat)}
            truth = {(str(a), pd.Timestamp(b), pd.Timestamp(c)): v
                     for a, b, c, v in zip(s.region, s.cutoff, s.target_date, s.y_true)}
            pred = np.full(r["test_y"].shape, np.nan, np.float32)
            diff = []
            for i, (o, reg) in enumerate(zip(r["test_origin"], r["test_region"])):
                cutoff = pd.Timestamp(o) - pd.Timedelta(weeks=delay)
                for k in range(pred.shape[1]):
                    v = look.get((str(reg), cutoff, pd.Timestamp(r["test_target"][i, k])))
                    if v is not None:
                        pred[i, k] = max(float(v), 0.0)
                        diff.append(abs(truth[(str(reg), cutoff, pd.Timestamp(r["test_target"][i, k]))]
                                        - float(r["test_y"][i, k])))
            np.save(store / f"{key}__{r['fold']}__{r['seed']}.npy", pred)
            cover.append({"model": model, "fold": r["fold"], "seed": r["seed"],
                          "share_of_test_values_forecast": float(np.isfinite(pred).mean()),
                          "max_abs_target_mismatch": float(np.max(diff)) if diff else float("nan")})
            if diff and np.max(diff) > 1e-3:
                raise SystemExit(f"{model} fold {r['fold']}: library targets differ from the main run's targets "
                                 f"(max {np.max(diff):.4f}); the two runs do not use the same data.")
    pd.DataFrame(cover).to_csv(out / "reference_alignment_coverage.csv", index=False)
    wanted = [k for k in KEYS.values() if all((store / f"{k}__{r['fold']}__{r['seed']}.npy").exists() for r in runs)]
    if not wanted:
        raise SystemExit("no reference model could be aligned to the main run")
    R.report(args, runs, store, wanted, NAMES, out)
    res = pd.read_csv(out / "recent_vs_ensemble.csv")
    res.to_csv(out / "reference_vs_ensemble.csv", index=False)
    tuning = Path(args.reference_dir) / "reference_tuning.csv"
    if tuning.exists():
        t = pd.read_csv(tuning)
        t[t.selected].to_csv(out / "reference_selected_configuration.csv", index=False)


if __name__ == "__main__":
    main()
