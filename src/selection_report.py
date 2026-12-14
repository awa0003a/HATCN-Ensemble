#!/usr/bin/env python3
"""
selection_report.py -- the two tables Reviewer 2 (comment 5) asks to see. No retraining.

  1. How often each nested feature set was selected (per fold), with its validation RMSE.
  2. Sensitivity of the result to k and to the clustering algorithm (from extra_analyses.py --tasks cluster).

  python selection_report.py --existing-dir flu_output_full --cluster-dir out_cluster --output-dir out_selection
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ORDER = ["lags_only", "lags_rolling", "lags_rolling_seasonal", "lags_rolling_seasonal_env", "full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing-dir", required=True)
    ap.add_argument("--cluster-dir", default=None)
    ap.add_argument("--output-dir", default="out_selection")
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    parts = []
    for f in sorted(Path(args.existing_dir).glob("**/seed_*/tables/feature_group_selection.csv")):
        d = pd.read_csv(f)
        d["seed"] = int(f.parts[-3].split("_")[1])
        d["fold"] = f.parts[-4].replace("fold_", "") if f.parts[-4].startswith("fold_") else "single"
        parts.append(d)
    if not parts:
        raise SystemExit("no feature_group_selection.csv found")
    fg = pd.concat(parts)
    # selection uses Ridge only, so seeds repeat the same decision: count FOLDS, not fold x seed
    one = fg[fg.seed == fg.seed.min()]
    folds = sorted(one.fold.unique())
    rows = []
    for g in [x for x in ORDER if x in set(one.feature_group)]:
        d = one[one.feature_group == g].set_index("fold")
        dup = d.duplicate_of.dropna()
        row = {"feature_set": g, "n_features": int(d.n_features.iloc[0]),
               "identical_to": dup.iloc[0] if len(dup) == len(d) else "",
               "folds_selected": int(d.selected.sum()), "n_folds": len(folds),
               "selection_frequency": float(d.selected.mean()),
               "mean_validation_rmse": float(d.validation_rmse.mean()) if d.validation_rmse.notna().any() else None,
               "mean_test_rmse_diagnostic": float(d.test_rmse.mean()) if d.test_rmse.notna().any() else None}
        for k in folds:
            row[f"val_rmse_{k}"] = d.validation_rmse.get(k)
        rows.append(row)
    sel = pd.DataFrame(rows)
    sel.to_csv(out / "feature_selection_frequency.csv", index=False)
    print(sel.round(4).to_string(index=False))

    if args.cluster_dir:
        c = pd.read_csv(Path(args.cluster_dir) / "cluster_sweep_summary.csv")
        t = c.groupby(["algo", "k", "model"])[["delta_vs_no_clusters", "test_rmse", "silhouette",
                                              "stability_ari"]].mean().reset_index()
        t.to_csv(out / "cluster_sensitivity_by_algo_k.csv", index=False)
        s = c.groupby("model").delta_vs_no_clusters.agg(["min", "median", "max"]).reset_index()
        base = c.assign(base=c.test_rmse - c.delta_vs_no_clusters).groupby("model").base.mean()
        s["rmse_no_clusters"] = s.model.map(base)
        s["n_settings"] = s.model.map(c.groupby("model").size())
        s.to_csv(out / "cluster_sensitivity_range.csv", index=False)
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
