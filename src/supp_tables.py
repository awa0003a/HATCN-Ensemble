#!/usr/bin/env python3
"""
supp_tables.py -- collates the per-seed, per-fold, per-region and per-horizon tables, the ensemble candidate sets and
variants, and the seed-variability tests into ONE bundle for the Supplementary Information.

Reads only files written by the other stages (nothing is recomputed except Welch / Shapiro-Wilk across seed-fold RMSEs).
Writes <out>/supplement/: one CSV per table, Supplementary_tables.xlsx (if openpyxl is installed) and
Supplementary_tables.tex (plain tabulars, rounded to 3 decimals).

  python supp_tables.py --results-dir <results folder> --tags us,ecdc,tw,ko
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LABEL = {"us": "US CDC ILINet (HHS regions)", "ecdc": "ECDC ERVISS (10 countries)", "tw": "Taiwan NIDSS (6 regions)",
         "ko": "Korea KCDC (national series)", "uslong": "US CDC ILINet, 11 test seasons",
         "states": "US ILINet by state"}


def read(p):
    return pd.read_csv(p) if Path(p).exists() else None


def tables_for(tag, root: Path):
    main = root / tag / "main"
    roll, agg = main / "aggregate_rolling", main / "aggregate"
    out = {}
    s = read(roll / "rolling_pooled_metrics_by_seed.csv")
    if s is None:                                                      # single-split runs
        s = read(main / "multi_seed_metrics.csv")
    if s is not None:
        out["per_seed"] = s
    f = read(roll / "rolling_fold_rmse_by_seed.csv")
    if f is not None:
        g = f.groupby(["fold", "model"]).rmse.agg(["mean", "std", "count"]).reset_index()
        out["per_fold"] = g.pivot(index="model", columns="fold", values="mean").assign(
            **{"mean_over_folds": lambda d: d.mean(axis=1)}).sort_values("mean_over_folds").reset_index()
        out["per_fold_sd_over_seeds"] = g.pivot(index="model", columns="fold", values="std").reset_index()
        out["per_fold_by_seed_long"] = f
        ens = f[f.model == "HATCN-Ensemble"]
        rows = []
        for m, gm in f.groupby("model"):
            if m == "HATCN-Ensemble":
                continue
            a = ens.set_index(["fold", "seed"]).rmse
            b = gm.set_index(["fold", "seed"]).rmse
            ix = a.index.intersection(b.index)
            if len(ix) < 3:
                continue
            t = stats.ttest_ind(a.loc[ix], b.loc[ix], equal_var=False)
            d = (a.loc[ix] - b.loc[ix]).to_numpy()
            sw = stats.shapiro(d).pvalue if len(d) >= 3 and np.ptp(d) > 0 else np.nan
            rows.append({"model": m, "n_fold_seed_pairs": len(ix), "ensemble_minus_model_rmse": float(d.mean()),
                         "welch_t": float(t.statistic), "welch_p": float(t.pvalue), "shapiro_p_of_differences": sw})
        if rows:
            out["seed_variability_tests"] = pd.DataFrame(rows).sort_values("welch_p")
    r = read(agg / "per_region_summary.csv")
    if r is not None:
        out["per_region"] = r[["region", "model", "n_windows_mean", "rmse_mean", "rmse_sd", "mae_mean", "r2_mean"]]
    h = read(agg / "horizon_summary.csv")
    if h is not None:
        out["per_horizon"] = h[["model", "horizon", "rmse_mean", "rmse_sd", "mae_mean", "r2_mean"]]
    p = read(roll / "rolling_pooled_summary.csv")
    if p is not None:
        out["pooled_all_models"] = p
        out["ensemble_variants"] = p[p.model.str.contains("HATCN-Ensemble|Ridge|lags", regex=True)]
    d = read(agg / "fusion_configuration_test_diagnostics_summary.csv")
    sel = read(agg / "fusion_selection_frequency.csv")
    if d is not None:
        d = d.assign(candidate_set=d.configuration.str.split("|").str[0],
                     lam=d.configuration.str.extract(r"lam=([0-9.]+)")[0].astype(float))
        sets = d.groupby("candidate_set").agg(rmse_mean_over_lambda=("rmse_mean", "mean"),
                                              rmse_best_lambda=("rmse_mean", "min")).reset_index()
        sets["experts_in_set"] = sets.candidate_set.str.replace(r"^E\d+b?_", "", regex=True).str.replace("_", " + ")
        out["candidate_sets"] = sets.sort_values("rmse_best_lambda")
        out["candidate_sets_by_lambda"] = d.pivot_table(index="candidate_set", columns="lam", values="rmse_mean")\
            .reset_index()
    if sel is not None:
        out["selection_frequency"] = sel
    for name, path in {"fusion_lambda_path": root / tag / "fusion" / "fusion_lambda_path.csv",
                       "conformal_summary": root / tag / "conformal" / "conformal_summary.csv",
                       "ablation_summary": root / tag / "ablation" / "ablation_summary.csv",
                       "reference_vs_ensemble": root / tag / "reference" / "reference_vs_ensemble.csv",
                       "reference_selected_configuration": root / tag / "reference" /
                       "reference_selected_configuration.csv"}.items():
        x = read(path)
        if x is not None:
            out[name] = x
    return out


def to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    esc = lambda s: re.sub(r"([&%$#_{}])", r"\\\1", str(s))
    head = " & ".join(esc(c) for c in cols)
    body = []
    for _, r in df.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else
                 ("" if isinstance(v, (float, np.floating)) else esc(v)) for v in r.tolist()]
        body.append(" & ".join(cells) + r" \\")
    return ("\\begin{longtable}{" + "l" * len(cols) + "}\n\\caption{" + esc(caption) + "}\\label{" + label + "}\\\\\n"
            "\\hline\n" + head + " \\\\\\hline\n\\endhead\n" + "\n".join(body) + "\n\\hline\n\\end{longtable}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--tags", default="us,ecdc,tw,ko,uslong,states")
    ap.add_argument("--max-latex-rows", type=int, default=80)
    a = ap.parse_args()
    root = Path(a.results_dir)
    out = root / "supplement"
    out.mkdir(exist_ok=True)
    sheets, tex, index = {}, [], []
    n = 0
    for tag in a.tags.split(","):
        if not (root / tag / "main").is_dir():
            continue
        for name, df in tables_for(tag, root).items():
            if df is None or df.empty:
                continue
            n += 1
            sid = f"S{n:02d}"
            fname = f"{sid}_{tag}_{name}.csv"
            df.to_csv(out / fname, index=False)
            sheets[f"{sid}_{tag}_{name}"[:31]] = df
            index.append({"table": sid, "benchmark": LABEL.get(tag, tag), "content": name.replace("_", " "),
                          "rows": len(df), "file": fname})
            if name != "per_fold_by_seed_long":
                tex.append(to_latex(df.head(a.max_latex_rows), f"{LABEL.get(tag, tag)}: {name.replace('_', ' ')}",
                                    f"tab:{sid}"))
    pd.DataFrame(index).to_csv(out / "INDEX.csv", index=False)
    try:
        with pd.ExcelWriter(out / "Supplementary_tables.xlsx") as xw:
            pd.DataFrame(index).to_excel(xw, "INDEX", index=False)
            for k, v in sheets.items():
                v.to_excel(xw, k, index=False)
    except Exception as exc:
        print(f"(xlsx not written: {exc}; install openpyxl for it)")
    (out / "Supplementary_tables.tex").write_text(
        "% requires \\usepackage{longtable}\n" + "\n".join(tex), encoding="utf-8")
    print(f"{n} supplementary tables -> {out}")
    print(pd.DataFrame(index).to_string(index=False))


if __name__ == "__main__":
    main()
