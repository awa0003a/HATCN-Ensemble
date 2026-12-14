#!/usr/bin/env python3
"""
fusion_theory.py -- what the shrinkage fusion (Eqs. 17-18) is, and whether the neural experts matter
(Reviewer 3 comments 2 and 3). Post hoc on predictions.npz; no retraining.

IDENTITY (exact, squared loss). With f_w the stacked forecast, f_a the anchor expert and
f_l = (1 - l) f_w + l f_a,
        R(f_l) = (1 - l) R(f_w) + l R(f_a) - l (1 - l) E[(f_w - f_a)^2],
so R(f_l) is convex in l and minimised at
        l* = clip( E[(f_w - y)(f_w - f_a)] / E[(f_w - f_a)^2] , 0, 1 ).
This is classical shrinkage of a forecast combination (Bates & Granger 1969; Diebold & Pauly 1990; Breiman 1996).
It is NOT a new fusion rule and the paper should not claim that it is.

On the data that fitted the stacking weights, f_w is optimal on the simplex, so the in-sample l* is about 0 by
construction; the shrinkage weight can only be chosen out of fold (blocked cross-validation, as in the pipeline).

The script also reports (i) the selected l against the test-optimal l (transfer of the shrinkage weight), (ii) how many
candidates are selected from how few independent validation weeks, and (iii) the expert-set ablation: the same
selection procedure with the neural experts removed, with only neural experts, equal weights and best single expert.

  python fusion_theory.py --existing-dir flu_output_full --output-dir out_fusion
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
import revcommon as C  # noqa: E402

NEURAL = ("HATCN-AF", "HATCN-R", "LSTM")
NON_NEURAL_POOL = ["Ridge", "ElasticNet", H.RIDGE_LAGS, "Random Forest", "Gradient Boosting",
                   "Random Forest (tuned)", "Extra Trees (tuned)"]


def select_ensemble(r, configs, lams, args):
    """The paper's selection procedure restricted to a given dictionary of expert sets."""
    mask_all = {n: r["val"][n] for n in set(sum(configs.values(), [])) if n in r["val"]}
    objs = {}
    for name, experts in configs.items():
        if not all(e in mask_all for e in experts):
            continue
        for lam in lams:
            objs[f"{name}|lam={lam:g}"] = H.StackingFusion(args.horizon, args.fusion_folds, lam=lam).fit(
                {e: mask_all[e] for e in experts}, r["val_y"], r["val_origin"])
    choice = H.choose_configs(objs, "per_horizon", args.fusion_tie_tol, args.horizon)
    cf = H.ComposedFusion(objs, choice)
    return cf.predict({e: r["test"][e] for e in cf.members}), cf, len(objs)


def lambda_star(y, fw, fa):
    d = fw - fa
    den = np.mean(d * d, axis=0)
    return np.where(den > 1e-12, np.clip(np.mean((fw - y) * d, axis=0) / np.maximum(den, 1e-12), 0, 1), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing-dir", required=True)
    ap.add_argument("--output-dir", default="out_fusion")
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--fusion-folds", type=int, default=4)
    ap.add_argument("--fusion-tie-tol", type=float, default=0.01)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--block-weeks", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = C.load_runs(args.existing_dir)
    lams = [0.0, 0.25, 0.5, 0.75]
    variants: dict = {}
    lam_rows, weight_rows, count_rows, anchor_rows = [], [], [], []
    identity_err = 0.0
    for r in runs:
        have = set(r["test"])
        full = {k: v for k, v in H.FUSION_CONFIGS.items() if set(v) <= have}
        # non-neural dictionary: every configuration with its neural members removed, plus all non-neural experts
        nn_free = {}
        for k, v in full.items():
            kept = [e for e in v if e not in NEURAL]
            if len(kept) >= 2:
                nn_free[k + "_noNN"] = kept
        nn_free["all_non_neural"] = [e for e in NON_NEURAL_POOL if e in have]
        neural_only = {"neural_only": [e for e in NEURAL if e in have]}

        pred_full, cf, n_cand = select_ensemble(r, full, lams, args)
        assert np.allclose(pred_full, r["test"]["HATCN-Ensemble"], atol=1e-4), "could not reproduce the ensemble"
        preds = {"HATCN-Ensemble (as submitted)": pred_full,
                 "same procedure, no neural experts": select_ensemble(r, nn_free, lams, args)[0],
                 "neural experts only": select_ensemble(r, neural_only, lams, args)[0],
                 "stacking without shrinkage (lambda = 0)": select_ensemble(r, full, [0.0], args)[0]}
        pool = [e for e in NON_NEURAL_POOL + list(NEURAL) if e in have]
        preds["equal weights, all experts"] = np.mean([r["test"][e] for e in pool], axis=0)
        best = min(pool, key=lambda e: H.rmse_fast(r["val_y"], r["val"][e]))
        preds["best single expert on validation"] = r["test"][best]
        for k, v in preds.items():
            variants.setdefault(k, {})[(r["fold"], r["seed"])] = v

        w = cf.weights_table()
        w["neural"] = w.expert.isin(NEURAL)
        for h, g in w.groupby("horizon"):
            weight_rows.append({"fold": r["fold"], "seed": r["seed"], "horizon": h,
                                "neural_weight": g[g.neural].weight.sum()})

        # shrinkage path on the largest configuration that was selected for each horizon
        weeks = len(np.unique(r["val_origin"]))
        count_rows.append({"fold": r["fold"], "seed": r["seed"], "candidates_per_horizon": n_cand,
                           "validation_weeks": weeks})
        for h in range(args.horizon):
            f = cf.fusions[cf.choice[h]]
            anchor_rows.append({"fold": r["fold"], "seed": r["seed"], "horizon": h + 1, "lambda": f.lam,
                                "anchor": f.names[f.anchor_idx] if f.lam > 0 else "(no shrinkage selected)"})
            base = H.StackingFusion(args.horizon, args.fusion_folds).fit(
                {e: r["val"][e] for e in f.names}, r["val_y"], r["val_origin"])
            Ev = np.stack([r["val"][e][:, h] for e in f.names], 1).astype(np.float64)
            Et = np.stack([r["test"][e][:, h] for e in f.names], 1).astype(np.float64)
            a = base.anchor_idx
            for split, E, y in (("validation (in-sample)", Ev, r["val_y"][:, h].astype(np.float64)),
                                ("test", Et, r["test_y"][:, h].astype(np.float64))):
                fw, fa = E @ base.W[h], E[:, a]
                ls = lambda_star(y, fw, fa)
                for lam in lams:
                    direct = np.mean(((1 - lam) * fw + lam * fa - y) ** 2)
                    formula = ((1 - lam) * np.mean((fw - y) ** 2) + lam * np.mean((fa - y) ** 2)
                               - lam * (1 - lam) * np.mean((fw - fa) ** 2))
                    identity_err = max(identity_err, abs(direct - formula))
                lam_rows.append({"fold": r["fold"], "seed": r["seed"], "horizon": h + 1, "split": split,
                                 "lambda_star": float(ls), "lambda_selected": f.lam,
                                 "disagreement_E_fw_minus_fa_sq": float(np.mean((fw - fa) ** 2))})

    rows = []
    losses = {}
    for name, d in variants.items():
        by = C.pooled_by_seed(runs, lambda r, d=d: d[(r["fold"], r["seed"])])
        losses[name] = C.seed_mean_loss(by)
    ref_loss = losses["HATCN-Ensemble (as submitted)"][0]
    for name, (loss, origin, rmse, sd) in losses.items():
        row = {"variant": name, "rmse_mean": rmse, "rmse_sd": sd}
        if name != "HATCN-Ensemble (as submitted)":
            t = C.paired_from_losses(ref_loss, loss, origin, args.horizon, args.bootstrap, args.block_weeks)
            row.update({"ensemble_minus_variant": t["rmse_difference"], "ci_lower": t["ci_lower"],
                        "ci_upper": t["ci_upper"], "p_boot": t["p_boot"], "p_dm": t["p_dm"]})
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_boot_holm"], res["p_dm_holm"] = H.holm_adjust(res.p_boot), H.holm_adjust(res.p_dm)
    res.to_csv(out / "fusion_expert_set_ablation.csv", index=False)
    lam = pd.DataFrame(lam_rows)
    lam.to_csv(out / "fusion_lambda_path.csv", index=False)
    lam.groupby(["horizon", "split"])[["lambda_star", "lambda_selected"]].mean().reset_index().to_csv(
        out / "fusion_lambda_summary.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(out / "fusion_neural_weight_by_run.csv", index=False)
    pd.DataFrame(weight_rows).groupby("horizon").neural_weight.mean().reset_index().to_csv(
        out / "fusion_neural_weight.csv", index=False)
    anchors = pd.DataFrame(anchor_rows)
    anchors.anchor.value_counts().rename_axis("anchor").reset_index(name="run_horizons").to_csv(
        out / "fusion_anchor_identity.csv", index=False)
    print(anchors.anchor.value_counts().to_string())
    pd.DataFrame(count_rows).to_csv(out / "fusion_selection_burden.csv", index=False)
    (out / "fusion_identity_check.txt").write_text(f"largest |direct - formula| MSE difference: {identity_err:.2e}\n")
    assert identity_err < 1e-8
    print(res.round(4).to_string(index=False))
    print(pd.DataFrame(weight_rows).groupby("horizon").neural_weight.mean().round(3).to_string())
    print(lam.groupby(["horizon", "split"])[["lambda_star", "lambda_selected"]].mean().round(3).to_string())
    print(pd.DataFrame(count_rows)[["candidates_per_horizon", "validation_weeks"]].mean().to_string())


if __name__ == "__main__":
    main()
