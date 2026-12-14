#!/usr/bin/env python3
"""
build_response_tables.py -- turn the revision result files into the LaTeX tables used by the response letter.
Nothing is typed by hand: every number in a table comes from a CSV written by one of the analysis scripts.

  python build_response_tables.py --results out_revision --tag us --letter-dir ../letter

`--results` must contain the sub-folders written by scripts/run_revision.sh:
  main audit recent conformal fusion ablation nowcast selection
Missing folders are skipped (the letter then shows a "results pending" box for that table).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def esc(s) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def f3(x):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def fp(p):
    if not np.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def ci(r, d):
    if not np.isfinite(r.get(d, np.nan)):
        return "--"
    return f"${r[d]:+.3f}$ $[{r['ci_lower']:+.3f},\\,{r['ci_upper']:+.3f}]$"


def tabular(path: Path, header, rows, spec):
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines))
    print("wrote", path)


def paired_table(csv: Path, out: Path, name_col: str, diff_col: str, label: str, diff_label: str):
    d = pd.read_csv(csv)
    if "coverage_of_test_windows" in d:             # flag models scored on a subset of the test windows
        part = d.coverage_of_test_windows < 0.999
        d.loc[part, name_col] = [f"{n} ({100 * c:.1f}% of windows)" for n, c in
                                 zip(d.loc[part, name_col], d.loc[part, "coverage_of_test_windows"])]
    rows = [[esc(r[name_col]), f3(r.rmse_mean) + (f" $\\pm$ {r.rmse_sd:.3f}" if r.rmse_sd > 0 else ""),
             ci(r, diff_col), fp(r.get("p_boot_holm", np.nan)), fp(r.get("p_dm_holm", np.nan))]
            for _, r in d.iterrows()]
    tabular(out, [label, "Pooled RMSE", diff_label, r"$p_{\mathrm{boot}}$", r"$p_{\mathrm{DM}}$"], rows, "lcccc")


def main_table(main_dir: Path, out: Path):
    import hatcn_ensemble as H
    import revcommon as C
    runs = C.load_runs(main_dir)
    names = [n for n in runs[0]["test"] if all(n in r["test"] for r in runs)]
    loss = {n: C.seed_mean_loss(C.pooled_by_seed(runs, lambda r, n=n: r["test"][n])) for n in names}
    ref = loss["HATCN-Ensemble"]
    rows = []
    for n in names:
        l, origin, m, sd = loss[n]
        row = {"model": n, "rmse_mean": m, "rmse_sd": sd}
        if n != "HATCN-Ensemble":
            t = C.paired_from_losses(ref[0], l, origin, 4, 1000, 8)
            row.update(diff=t["rmse_difference"], ci_lower=t["ci_lower"], ci_upper=t["ci_upper"],
                       p_boot=t["p_boot"], p_dm=t["p_dm"])
        rows.append(row)
    d = pd.DataFrame(rows)
    d["p_boot_holm"], d["p_dm_holm"] = H.holm_adjust(d.p_boot), H.holm_adjust(d.p_dm)
    d = d.sort_values("rmse_mean")
    csv = out.with_suffix(".csv")
    d.to_csv(csv, index=False)
    paired_table(csv, out, "model", "diff", "Model", r"Ensemble $-$ model [95\% CI]")


def stress_table(main_dir: Path, out: Path):
    """Reporting-delay stress test of the full ensemble and experts, pooled over folds, mean over seeds."""
    files = list(main_dir.glob("**/seed_*/tables/missingness_reporting_delay_stress.csv"))
    d = pd.concat([pd.read_csv(f).assign(run=str(f.parent.parent)) for f in files])
    d = d[d.scenario.str.fullmatch(r"clean|extra_reporting_delay_\d_weeks(\+nowcast)?")].copy()
    if d.empty:
        return
    d["seed"] = d.run.str.extract(r"seed_(\d+)")[0]
    d["sse"] = d.rmse ** 2 * d.n_windows
    g = d.groupby(["model", "scenario", "seed"])[["sse", "n_windows"]].sum()
    t = ((g.sse / g.n_windows) ** 0.5).groupby(["scenario", "model"]).mean().unstack("model")
    models = [m for m in ["HATCN-Ensemble", "HATCN-AF", "LSTM", "Random Forest", "Gradient Boosting", "Ridge"]
              if m in t.columns]
    delays = sorted({int(s.split("_")[3]) for s in t.index if s != "clean"})
    rows = [["0 (clean)", "--"] + [f3(t.loc["clean", m]) for m in models]]
    for k in delays:
        for suffix, label in (("", "stale"), ("+nowcast", "nowcast")):
            key = f"extra_reporting_delay_{k}_weeks{suffix}"
            if key in t.index:
                rows.append([str(k), label] + [f"{t.loc[key, m]:.3f} ({100 * (t.loc[key, m] / t.loc['clean', m] - 1):+.0f}\\%)"
                                               for m in models])
    tabular(out, ["Extra weeks", "inputs"] + [esc(m) for m in models], rows, "ll" + "c" * len(models))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--tag", required=True, help="e.g. us or ecdc")
    ap.add_argument("--letter-dir", required=True)
    args = ap.parse_args()
    R = Path(args.results)
    out = Path(args.letter_dir) / "tables" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    if list(R.glob("main/**/predictions.npz")):
        main_table(R / "main", out / "main.tex")
        stress_table(R / "main", out / "stress.tex")

    if (f := R / "recent/recent_vs_ensemble.csv").exists():
        paired_table(f, out / "recent.tex", "model", "ensemble_minus_model", "Model", r"Ensemble $-$ model [95\% CI]")
    if (f := R / "ablation/ablation_summary.csv").exists():
        paired_table(f, out / "ablation.tex", "variant", "full_minus_variant", "HATCN-AF variant",
                     r"Full $-$ variant [95\% CI]")
    if (f := R / "fusion/fusion_expert_set_ablation.csv").exists():
        paired_table(f, out / "fusion.tex", "variant", "ensemble_minus_variant", "Fusion variant",
                     r"Ensemble $-$ variant [95\% CI]")

    if (f := R / "conformal/conformal_summary.csv").exists():
        d = pd.read_csv(f)
        rows = [[esc(r.method), f3(r.PICP), f"{r.PICP_min_horizon:.2f}--{r.PICP_max_horizon:.2f}",
                 f3(r.PICP_worst_region), f3(r.mean_width), f3(r.interval_score)] for _, r in d.iterrows()]
        tabular(out / "conformal.tex", ["Method (nominal 0.95)", "PICP", "range over $h$", "worst region",
                                        "width", "interval score"], rows, "lccccc")
    if (f := R / "conformal/exchangeability_diagnostics.csv").exists():
        d = pd.read_csv(f).groupby("fold")[["median_score_test_over_val", "ks_statistic", "ks_block_permutation_p",
                                            "lag1_autocorr_weekly_score", "mean_cross_region_corr",
                                            "effective_weeks", "n_weeks"]].mean()
        rows = [[esc(i), f"{r.median_score_test_over_val:.2f}", f3(r.ks_statistic), f3(r.ks_block_permutation_p),
                 f"{r.lag1_autocorr_weekly_score:.2f}", f"{r.mean_cross_region_corr:.2f}",
                 f"{r.effective_weeks:.0f} / {r.n_weeks:.0f}"] for i, r in d.iterrows()]
        tabular(out / "exchange.tex", ["Test season", "score ratio", "KS", "block-perm.\\ $p$", "lag-1 ac.",
                                       "cross-region $r$", "eff.\\ weeks"], rows, "lcccccc")

    if (f := R / "nowcast/nowcast_summary.csv").exists():
        d = pd.read_csv(f)
        order = ["clean", "stale inputs (as submitted)", "delay-matched retraining", "nowcast + original model"]
        piv = d.pivot_table(index=["model", "extra_delay"], columns="strategy", values="rmse")
        clean = d[d.strategy == "clean"].set_index("model").rmse
        rows = [[esc(m), str(int(k))] + [f"{piv.loc[(m, k), s]:.3f} ({100 * (piv.loc[(m, k), s] / clean[m] - 1):+.1f}\\%)"
                                         for s in order[1:]] for m, k in piv.index if k > 0]
        tabular(out / "nowcast.tex", ["Model", "extra weeks", "stale inputs", "delay-matched", "nowcast"],
                rows, "lcccc")

    if (f := R / "selection/feature_selection_frequency.csv").exists():
        d = pd.read_csv(f)
        rows = [[esc(r.feature_set), str(r.n_features), f"{int(r.folds_selected)} / {int(r.n_folds)}",
                 f3(r.mean_validation_rmse) if pd.notna(r.mean_validation_rmse)
                 else "same as " + esc(r.identical_to)] for _, r in d.iterrows()]
        tabular(out / "selection.tex", ["Nested feature set", "features", "folds selected", "mean validation RMSE"],
                rows, "lccc")
    if (f := R / "selection/cluster_sensitivity_by_algo_k.csv").exists():
        d = pd.read_csv(f)
        piv = d.pivot_table(index=["model", "algo"], columns="k", values="delta_vs_no_clusters")
        rows = [[esc(m), esc(a)] + [f"${v:+.3f}$" for v in piv.loc[(m, a)]] for m, a in piv.index]
        tabular(out / "cluster.tex", ["Model", "algorithm"] + [f"$k={k}$" for k in piv.columns], rows,
                "ll" + "c" * len(piv.columns))

    if (f := R / "audit/causality_audit_summary.csv").exists():
        d = pd.read_csv(f)
        rows = [[esc(r.fold), str(r.windows_checked), f"{r.A_truncation_max_diff:g}",
                 f"{r.B_future_corruption_max_diff:g}", f"{r.C_train_fit_max_diff:g}",
                 f"{r.D_v132_unpublished_val_targets} / {r.D_v14_unpublished_val_targets}",
                 f"{r.E_leaky_control_max_diff:.2f}"] for _, r in d.iterrows()]
        tabular(out / "audit.tex", ["Fold", "windows", "A truncate", "B corrupt", "C fit", "D old / new",
                                    "E control"], rows, "lcccccc")
    if (f := R / "audit/causality_audit_appendix_one_origin.csv").exists():
        d = pd.read_csv(f)
        keep = [c for c in d.feature if str(c).startswith(("ili_current", "ili_lag_1", "ili_lag_8", "rolling_",
                                                           "trend_", "diff_1", "ili_zscore_past"))][:14]
        d = d[d.feature.isin(keep)]
        rows = [[r"\texttt{" + esc(r.feature) + "}", f"{r.pipeline:.6f}", f"{r.recomputed_truncated:.6f}",
                 f"{r.abs_difference:g}"] for _, r in d.iterrows()]
        tabular(out / "audit_origin.tex", ["Feature", "pipeline", "recomputed from truncated series",
                                           "$|$difference$|$"], rows, "lccc")
        info = R / "audit/causality_audit_appendix_info.txt"
        if info.exists():
            (out / "audit_origin_info.tex").write_text(esc(info.read_text().strip()) + "%\n")


if __name__ == "__main__":
    main()
