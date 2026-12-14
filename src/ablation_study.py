#!/usr/bin/env python3
"""
ablation_study.py -- component ablation of HATCN-AF over all folds and seeds with paired tests (Reviewer 3, comment 3).

  full | no attention | no dilation | single scale | no feature gate | no linear highway | refit on full training

For each variant the script reports pooled RMSE (mean, SD over seeds) and the paired difference full - variant
(block bootstrap CI, Diebold-Mariano, Holm over the family). A component "contributes" only if removing it makes the
error significantly larger; otherwise the paper must not claim that it does.

  python ablation_study.py --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 \
         --seeds 42,43,44 --output-dir out_ablation
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
import revcommon as C  # noqa: E402
from extra_analyses import build_plan, prepare_fold  # noqa: E402

VARIANTS = {
    "full": ("proposed", False, "HATCN-AF (full)"),
    "no_attention": ("af_no_attention", False, "without attention"),
    "no_dilation": ("af_no_dilation", False, "without dilation (all d = 1)"),
    "single_scale": ("af_single_scale", False, "single convolution branch"),
    "no_gate": ("af_no_gate", False, "without feature gate"),
    "no_highway": ("af_no_highway", False, "without linear highway"),
    "refit": ("proposed", True, "full, re-trained on all training weeks"),
}


def main():
    p = H.build_parser()
    p.set_defaults(output_dir="out_ablation", seeds="42,43,44")
    p.add_argument("--variants", default=",".join(VARIANTS))
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    df, features, all_columns, plan = build_plan(args)
    wanted = args.variants.split(",")
    meta, info = {}, []
    for item in plan:
        D = prepare_fold(args, all_columns, item)
        meta[D["label"]] = (D["test"].y, D["test"].origin_dates)
        for seed in args.seeds_list:
            for key in wanted:
                variant, refit, _ = VARIANTS[key]
                f = out / "predictions" / f"{key}__{D['label']}__{seed}.npy"
                if f.exists():
                    continue
                t0 = time.time()
                H.NeuralForecastModel.refit_full_train = refit
                H.set_seed(seed)
                m = H.NeuralForecastModel(variant, D["anchor"], args.nn_restarts).fit(
                    D["tr"].X, D["train"].y, args.epochs, args.batch_size, seed, D["train"].origin_dates)
                pred = m.predict(D["te"].X)
                np.save(f, pred)
                H.tf.keras.backend.clear_session()
                info.append({"variant": key, "fold": D["label"], "seed": seed, "parameters": m.model.count_params(),
                             "rmse": H.rmse_fast(D["test"].y, pred), "fit_seconds": time.time() - t0})
                print(f"{key:14s} {D['label']} seed {seed}: RMSE {info[-1]['rmse']:.4f} "
                      f"({info[-1]['fit_seconds']:.0f}s)", flush=True)
    H.NeuralForecastModel.refit_full_train = False
    if info:
        pd.DataFrame(info).to_csv(out / "ablation_by_run.csv", index=False)

    order = sorted(meta, key=lambda k: str(meta[k][1][0]))
    losses = {}
    for key in wanted:
        per_seed = {}
        for seed in args.seeds_list:
            y = np.concatenate([meta[k][0] for k in order])
            pr = np.concatenate([np.load(out / "predictions" / f"{key}__{k}__{seed}.npy") for k in order])
            per_seed[seed] = (y, pr, np.concatenate([meta[k][1] for k in order]))
        losses[key] = C.seed_mean_loss(per_seed)
    rows = []
    for key, (loss, origin, rmse, sd) in losses.items():
        row = {"variant": VARIANTS[key][2], "rmse_mean": rmse, "rmse_sd": sd}
        if key != "full":
            t = C.paired_from_losses(losses["full"][0], loss, origin, args.horizon, args.bootstrap, args.block_weeks)
            row.update({"full_minus_variant": t["rmse_difference"], "ci_lower": t["ci_lower"],
                        "ci_upper": t["ci_upper"], "p_boot": t["p_boot"], "p_dm": t["p_dm"]})
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_boot_holm"], res["p_dm_holm"] = H.holm_adjust(res.p_boot), H.holm_adjust(res.p_dm)
    res.to_csv(out / "ablation_summary.csv", index=False)
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
