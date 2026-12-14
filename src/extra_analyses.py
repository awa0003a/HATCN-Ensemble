#!/usr/bin/env python
"""
extra_analyses.py  --  companion to hatcn_ensemble.py (v13.x): the analyses that were still pending after the first revision.

  cluster    R1.5 / R3.4  Training-only PCA + clustering, sensitivity over k, algorithm (k-means / GMM / Ward) and
                          input view; stability (ARI), validity indices, and the effect of cluster meta-features on
                          Ridge / Random-Forest forecast RMSE (paired against 'no clusters').
  baselines  R2.6         ARIMA (per region, AIC order chosen on training data), GRU, optional Prophet, evaluated on
                          exactly the same rolling folds / windows / delay as hatcn_ensemble.py; optional paired comparison with
                          HATCN-Ensemble (moving-block bootstrap, Diebold-Mariano, Holm) when --existing-dir is given.
  conformal   R2.5        Post-hoc rolling and adaptive (ACI) conformal recalibration of the HATCN-Ensemble intervals
                          produced by hatcn_ensemble.py (needs --existing-dir with test_predictions_long.csv; no retraining).

It reuses hatcn_ensemble.py for data loading, causal features, windowing, rolling folds, scaling, anchoring and statistics, so
all numbers are directly comparable with the main tables.  Place it next to hatcn_ensemble.py.

Typical runs (HPC):
  python extra_analyses.py --tasks cluster,baselines --data-mode real_cdc --cache-csv cdc_snapshot.csv \
         --drop-last-weeks 2 --seeds 42,43,44 --existing-dir flu_output_v15 --output-dir flu_output_pending
  python extra_analyses.py --tasks conformal --data-mode real_cdc --cache-csv cdc_snapshot.csv \
         --existing-dir flu_output_v15 --output-dir flu_output_pending
Quick software check:  add --data-mode synthetic --eval-mode single --epochs 5 --rf-trees 30 --seeds 42
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

import importlib, os, sys

def _load_main_module():
    """Import the main forecasting script (default: hatcn_ensemble.py). Override: --main-module NAME or env HATCN_MAIN."""
    name = os.environ.get("HATCN_MAIN")
    for i, a in enumerate(sys.argv):
        if a == "--main-module" and i + 1 < len(sys.argv):
            name = sys.argv[i + 1]
        elif a.startswith("--main-module="):
            name = a.split("=", 1)[1]
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    cands = [name.replace(".py", "")] if name else ["hatcn_ensemble", "final", "has9"]
    for c in cands:
        try:
            return importlib.import_module(c)
        except ModuleNotFoundError as e:
            if e.name != c:
                raise
    raise SystemExit("Main script not found (tried %s). Put hatcn_ensemble.py next to this file or pass --main-module NAME." % cands)

H = _load_main_module()
_need = ["load_dataset", "build_features", "rolling_fold_cuts", "make_temporal_samples", "select_feature_group",
         "InputPreprocessor", "make_anchor", "NeuralForecastModel", "compute_metrics", "rmse_fast",
         "moving_block_indices", "paired_block_bootstrap_diff", "diebold_mariano_by_date", "holm_adjust",
         "build_parser", "build_hybrid_model", "select_feature_columns_train_only", "select_group_columns"]
_missing = [n for n in _need if not hasattr(H, n)]
if _missing:
    raise SystemExit("Main script %s lacks: %s (it must be the hatcn_ensemble v13.x lineage)." % (H.__name__, _missing))

warnings.filterwarnings("ignore")


# =============================================================================
# Shared: plan, per-fold preparation (identical to hatcn_ensemble.run_one_seed up to the scaled windows)
# =============================================================================
def build_plan(args):
    if args.data_mode in {"vintage_csv", "cdc_archive"}:
        raise SystemExit("extra_analyses.py supports snapshot data (real_cdc / csv / synthetic) only.")
    df = H.load_dataset(args)
    features, all_columns = H.build_features(df)
    region_delays = H.read_region_delays(args.region_delay_csv)
    plan = []
    if args.eval_mode == "single":
        cuts = H.fraction_cuts(features, args.train_fraction, args.validation_fraction, args.seq_len, args.horizon)
        sp, _, _ = H.make_temporal_samples(features, all_columns, args.seq_len, args.horizon, cuts,
                                           args.reporting_delay_weeks, region_delays, verbose=False,
                                           boundary_embargo=args.boundary_embargo)
        plan.append({"label": "single", "cuts": cuts, "splits": sp})
    else:
        for f in H.rolling_fold_cuts(features, args.rolling_starts, args.rolling_val_years, args.seq_len, args.horizon,
                                     args.min_train_weeks, args.min_test_weeks):
            sp, _, _ = H.make_temporal_samples(features, all_columns, args.seq_len, args.horizon, f["cuts"],
                                               args.reporting_delay_weeks, region_delays, verbose=False,
                                               boundary_embargo=args.boundary_embargo)
            plan.append({"label": f["label"], "cuts": f["cuts"], "splits": sp})
    return df, features, all_columns, plan


def prepare_fold(args, all_columns, item) -> Dict[str, Any]:
    """Training-only screening, validation-based feature group, training-only scaling (as in hatcn_ensemble.run_one_seed)."""
    splits = {k: v.copy() for k, v in item["splits"].items()}
    keep = H.select_feature_columns_train_only(splits["train"].X, all_columns, args.min_feature_nonmissing)
    ix = [all_columns.index(c) for c in keep]
    for s in splits.values():
        s.X = s.X[:, :, ix]
    p0 = H.InputPreprocessor()
    p0.fit(splits["train"].X)
    sc0 = {k: s.with_X(p0.transform(s.X)) for k, s in splits.items()}
    a0 = H.make_anchor(args.target_mode, p0, keep)
    chosen, _ = H.select_feature_group(sc0["train"], sc0["validation"], sc0["test"], keep, a0, args.feature_set)
    keep_f = H.select_group_columns(keep, chosen)
    ix_sel = [keep.index(c) for c in keep_f]
    for s in splits.values():
        s.X = s.X[:, :, ix_sel]
    train, val, test = splits["train"], splits["validation"], splits["test"]
    prep = H.InputPreprocessor()
    prep.fit(train.X)
    anchor = H.make_anchor(args.target_mode, prep, keep_f)
    tr, va, te = (s.with_X(prep.transform(s.X)) for s in (train, val, test))
    return dict(label=item["label"], cuts=item["cuts"], train=train, val=val, test=test, tr=tr, va=va, te=te,
                keep_f=keep_f, anchor=anchor, prep=prep, chosen=chosen)


def pooled_rmse(parts: List[tuple]) -> float:
    y = np.concatenate([p[0] for p in parts])
    q = np.concatenate([p[1] for p in parts])
    return H.rmse_fast(y, q)


# =============================================================================
# A. CLUSTER SENSITIVITY (training-only)
# =============================================================================
VIEW_PREFIXES = {
    "temporal": ("ili_current", "ili_lag_", "rolling_", "diff_", "trend_", "ili_zscore_past"),
    "temporal_seasonal": ("ili_current", "ili_lag_", "rolling_", "diff_", "trend_", "ili_zscore_past",
                          "sin_year_", "cos_year_"),
    "temporal_seasonal_env": ("ili_current", "ili_lag_", "rolling_", "diff_", "trend_", "ili_zscore_past",
                              "sin_year_", "cos_year_") + tuple(H.ENV_COLUMNS),
}


def view_indices(keep_f: List[str], view: str) -> List[int]:
    pref = VIEW_PREFIXES[view]
    return [i for i, c in enumerate(keep_f) if any(c == p or c.startswith(p) for p in pref)]


class WardClusterer:
    """Ward linkage on a subsample (memory), new points assigned to the nearest centroid."""

    def __init__(self, k, seed, max_n=3000):
        self.k, self.seed, self.max_n = k, seed, max_n

    def fit(self, Z):
        rng = np.random.default_rng(self.seed)
        sub = Z if len(Z) <= self.max_n else Z[rng.choice(len(Z), self.max_n, replace=False)]
        lab = AgglomerativeClustering(n_clusters=self.k, linkage="ward").fit_predict(sub)
        self.centers = np.stack([sub[lab == c].mean(0) for c in range(self.k)])
        return self

    def predict(self, Z):
        d = ((Z[:, None, :] - self.centers[None]) ** 2).sum(-1)
        return d.argmin(1)


class GMMClusterer:
    def __init__(self, k, seed):
        self.m = GaussianMixture(k, covariance_type="diag", random_state=seed, n_init=2)

    def fit(self, Z):
        self.m.fit(Z)
        return self

    def predict(self, Z):
        return self.m.predict(Z)


class KMeansClusterer:
    def __init__(self, k, seed):
        self.m = KMeans(k, n_init=10, random_state=seed)

    def fit(self, Z):
        self.m.fit(Z)
        return self

    def predict(self, Z):
        return self.m.predict(Z)


def make_clusterer(algo, k, seed):
    return {"kmeans": KMeansClusterer, "gmm": GMMClusterer, "ward": WardClusterer}[algo](k, seed)


def onehot(lab, k):
    out = np.zeros((len(lab), k), dtype=np.float32)
    out[np.arange(len(lab)), lab] = 1.0
    return out


def fit_eval_models(D, seed, extra: Optional[Dict[str, np.ndarray]], models, rf_trees, jobs) -> Dict[str, Dict[str, float]]:
    """Ridge / RF on flattened scaled windows (+ optional one-hot cluster columns); delta targets as hatcn_ensemble."""
    tr, va, te, anchor = D["tr"], D["va"], D["te"], D["anchor"]
    ytr = tr.y - anchor(tr.X)
    xs = {k: H.flatten(s.X) for k, s in (("tr", tr), ("va", va), ("te", te))}
    out = {}
    for m in models:
        if m == "ridge":
            sc = RobustScaler().fit(xs["tr"])
            mats = {k: sc.transform(v) for k, v in xs.items()}
        else:
            mats = dict(xs)
        if extra is not None:
            mats = {k: np.hstack([mats[k], extra[k]]) for k in mats}
        model = (Ridge(alpha=10.0) if m == "ridge" else
                 RandomForestRegressor(n_estimators=rf_trees, max_depth=10, min_samples_leaf=3, max_features=.5,
                                       random_state=seed, n_jobs=jobs))
        model.fit(mats["tr"], ytr)
        pv = np.clip(model.predict(mats["va"]) + anchor(va.X), 0, None)
        pt = np.clip(model.predict(mats["te"]) + anchor(te.X), 0, None)
        out[m] = {"val_rmse": H.rmse_fast(va.y, pv), "test_rmse": H.rmse_fast(te.y, pt)}
    return out


def stability_ari(Ztr, algo, k, seed, reps):
    rng = np.random.default_rng(seed)
    aris = []
    for r in range(reps):
        a = rng.choice(len(Ztr), int(.8 * len(Ztr)), replace=False)
        b = rng.choice(len(Ztr), int(.8 * len(Ztr)), replace=False)
        la = make_clusterer(algo, k, seed + r).fit(Ztr[a]).predict(Ztr)
        lb = make_clusterer(algo, k, seed + 100 + r).fit(Ztr[b]).predict(Ztr)
        aris.append(adjusted_rand_score(la, lb))
    return float(np.mean(aris))


def run_cluster(args, folds: List[Dict[str, Any]], out: Path):
    ks = [int(x) for x in args.cluster_k.split(",")]
    algos = [x.strip() for x in args.cluster_algos.split(",")]
    views = [x.strip() for x in args.cluster_views.split(",")]
    models = [x.strip() for x in args.cluster_models.split(",")]
    rows, prof = [], []
    for D in folds:
        for seed in args.seeds_list:
            H.set_seed(seed)
            base = fit_eval_models(D, seed, None, models, args.cluster_rf_trees, args.cpu_jobs)
            for m in models:
                rows.append({"fold": D["label"], "seed": seed, "view": "none", "algo": "none", "k": 1, "model": m,
                             "val_rmse": base[m]["val_rmse"], "test_rmse": base[m]["test_rmse"],
                             "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan,
                             "stability_ari": np.nan, "min_cluster_frac": np.nan})
            for view in views:
                cols = view_indices(D["keep_f"], view)
                if not cols or (view == "temporal_seasonal_env" and not any(
                        c in D["keep_f"] for c in H.ENV_COLUMNS)):
                    continue
                Xl = {k: D[k].X[:, -1, cols] for k in ("tr", "va", "te")}       # last input week, scaled, no targets
                pca = PCA(n_components=min(args.pca_components, len(cols)), random_state=seed).fit(Xl["tr"])
                Z = {k: pca.transform(v) for k, v in Xl.items()}                # PCA fitted on TRAINING windows only
                rng = np.random.default_rng(seed)
                sub = rng.choice(len(Z["tr"]), min(3000, len(Z["tr"])), replace=False)
                for algo in algos:
                    for k in ks:
                        try:
                            cl = make_clusterer(algo, k, seed).fit(Z["tr"])
                            lab = {s: cl.predict(Z[s]) for s in Z}
                            if len(np.unique(lab["tr"])) < 2:
                                continue
                            sil = float(silhouette_score(Z["tr"][sub], lab["tr"][sub]))
                            dbi = float(davies_bouldin_score(Z["tr"], lab["tr"]))
                            chi = float(calinski_harabasz_score(Z["tr"], lab["tr"]))
                            stab = stability_ari(Z["tr"], algo, k, seed, args.cluster_stability_reps)
                            frac = float(np.bincount(lab["tr"], minlength=k).min() / len(lab["tr"]))
                            res = fit_eval_models(D, seed, {s: onehot(lab[s], k) for s in lab}, models,
                                                  args.cluster_rf_trees, args.cpu_jobs)
                        except Exception as e:  # keep the sweep going
                            print(f"  [cluster] {D['label']} seed {seed} {view}/{algo}/k={k} failed: {e}")
                            continue
                        for m in models:
                            rows.append({"fold": D["label"], "seed": seed, "view": view, "algo": algo, "k": k,
                                         "model": m, "val_rmse": res[m]["val_rmse"],
                                         "test_rmse": res[m]["test_rmse"], "silhouette": sil,
                                         "davies_bouldin": dbi, "calinski_harabasz": chi, "stability_ari": stab,
                                         "min_cluster_frac": frac})
                        if algo == "kmeans" and k == 3 and view == "temporal_seasonal" and seed == args.seeds_list[0]:
                            j = D["keep_f"].index("ili_current") if "ili_current" in D["keep_f"] else 0
                            raw_ili = D["train"].X[:, -1, j]
                            months = pd.to_datetime(D["train"].origin_dates).month.values
                            for c in range(k):
                                msk = lab["tr"] == c
                                prof.append({"fold": D["label"], "cluster": c, "n_train_windows": int(msk.sum()),
                                             "share": float(msk.mean()), "mean_ili_current": float(raw_ili[msk].mean()),
                                             "share_oct_to_mar": float(np.isin(months[msk], [10, 11, 12, 1, 2, 3]).mean()),
                                             "n_test_windows": int((lab["te"] == c).sum())})
            print(f"[cluster] fold {D['label']} seed {seed}: {len(rows)} rows")
    res = pd.DataFrame(rows)
    res.to_csv(out / "cluster_sweep_by_run.csv", index=False)
    if prof:
        pd.DataFrame(prof).to_csv(out / "cluster_profile_kmeans_k3.csv", index=False)
    base = res[res.view == "none"].set_index(["fold", "seed", "model"])[["test_rmse", "val_rmse"]]
    cl = res[res.view != "none"].copy()
    cl["base_test"] = [base.loc[(f, s, m), "test_rmse"] for f, s, m in zip(cl.fold, cl.seed, cl.model)]
    cl["delta_test_rmse"] = cl.test_rmse - cl.base_test
    cl["improved"] = cl.delta_test_rmse < 0
    summ = (cl.groupby(["view", "algo", "k", "model"]).agg(
        silhouette=("silhouette", "mean"), davies_bouldin=("davies_bouldin", "mean"),
        stability_ari=("stability_ari", "mean"), min_cluster_frac=("min_cluster_frac", "mean"),
        test_rmse=("test_rmse", "mean"), delta_vs_no_clusters=("delta_test_rmse", "mean"),
        delta_sd=("delta_test_rmse", "std"), frac_runs_improved=("improved", "mean"), n_runs=("fold", "size"))
        .reset_index())
    summ.to_csv(out / "cluster_sweep_summary.csv", index=False)
    # validation-selected k: what a practitioner would do (no test peeking)
    sel_rows = []
    for (fold, seed, view, algo, m), g in cl.groupby(["fold", "seed", "view", "algo", "model"]):
        b = base.loc[(fold, seed, m)]
        cand = pd.concat([g[["k", "val_rmse", "test_rmse"]],
                          pd.DataFrame([{"k": 1, "val_rmse": b.val_rmse, "test_rmse": b.test_rmse}])])
        best = cand.sort_values("val_rmse").iloc[0]
        sel_rows.append({"fold": fold, "seed": seed, "view": view, "algo": algo, "model": m,
                         "k_selected_on_validation": int(best.k), "test_rmse_selected": float(best.test_rmse),
                         "test_rmse_no_clusters": float(b.test_rmse)})
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(out / "cluster_k_selected_on_validation.csv", index=False)
    print("\nCluster sweep summary (mean over folds x seeds):")
    print(summ.sort_values(["model", "view", "algo", "k"]).round(4).to_string(index=False))
    if not args.no_plots:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(14, 4))
            for (view, algo), g in summ[summ.model == models[0]].groupby(["view", "algo"]):
                g = g.sort_values("k")
                ax[0].plot(g.k, g.silhouette, marker="o", label=f"{algo}/{view}")
                ax[1].plot(g.k, g.stability_ari, marker="o", label=f"{algo}/{view}")
            for (view, algo), g in summ[summ.model == models[0]].groupby(["view", "algo"]):
                g = g.sort_values("k")
                ax[2].errorbar(g.k, g.delta_vs_no_clusters, yerr=g.delta_sd.fillna(0), marker="o", capsize=2,
                               label=f"{algo}/{view}")
            ax[2].axhline(0, color="k", lw=.8)
            ax[0].set(xlabel="k", ylabel="train silhouette"); ax[1].set(xlabel="k", ylabel="stability (ARI)")
            ax[2].set(xlabel="k", ylabel=f"test RMSE change vs. no clusters ({models[0]})")
            ax[0].legend(fontsize=7)
            fig.tight_layout(); fig.savefig(out / "fig_cluster_sensitivity.png", dpi=200); plt.close(fig)
        except Exception as e:
            print("plot failed:", e)


# =============================================================================
# B. BASELINES: ARIMA, GRU, (Prophet)
# =============================================================================
def region_series(features: pd.DataFrame) -> Dict[str, pd.Series]:
    out = {}
    for r, g in features.groupby("region"):
        s = g.sort_values("date").set_index(pd.to_datetime(g.sort_values("date").date)).ili_percent.astype(float)
        out[str(r)] = s.ffill().bfill()
    return out


def run_arima(args, series: Dict[str, pd.Series], D) -> Optional[np.ndarray]:
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except Exception:
        print("  [ARIMA] statsmodels not installed -> skipped (pip install statsmodels)")
        return None
    warnings.simplefilter("ignore")
    train_cut, val_cut, _ = D["cuts"]
    delay, Hh = args.reporting_delay_weeks, args.horizon
    test = D["test"]
    models = {}
    for r, s in series.items():
        s_tr, s_fit = s[s.index <= train_cut], s[s.index <= val_cut]
        best, best_aic = (1, 0, 0), np.inf
        for p in range(0, args.arima_max_p + 1):
            for d in (0, 1):
                for q in range(0, args.arima_max_q + 1):
                    if p == q == 0 and d == 0:
                        continue
                    try:
                        aic = ARIMA(s_tr.values, order=(p, d, q)).fit().aic
                    except Exception:
                        continue
                    if aic < best_aic:
                        best, best_aic = (p, d, q), aic
        models[r] = (best, ARIMA(s_fit.values, order=best).fit())      # params from train+validation only
    pos = {r: {d: i for i, d in enumerate(s.index)} for r, s in series.items()}
    pred = np.zeros_like(test.y, dtype=float)
    for i in range(len(test.y)):
        r = str(test.regions[i])
        o = pd.Timestamp(test.origin_dates[i])
        x_end = pos[r][o] - delay                        # information available at the forecast origin
        res = models[r][1].apply(series[r].values[:x_end + 1], refit=False)
        pred[i] = np.asarray(res.forecast(steps=delay + Hh))[delay:delay + Hh]
    return np.clip(pred, 0, None)


_PROPHET_BROKEN = False


def run_prophet(args, series, D) -> Optional[np.ndarray]:
    """Static Prophet forecast; any failure of the Stan backend (e.g. segfault on some HPC nodes) skips Prophet."""
    global _PROPHET_BROKEN
    if _PROPHET_BROKEN:
        return None
    try:
        from prophet import Prophet
    except Exception:
        print("  [Prophet] not installed -> skipped (pip install prophet)")
        _PROPHET_BROKEN = True
        return None
    _, val_cut, _ = D["cuts"]
    test = D["test"]
    fc = {}
    try:
        import logging
        logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
        logging.getLogger("prophet").setLevel(logging.CRITICAL)
        for r, s in series.items():
            s_fit = s[s.index <= val_cut]
            m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            m.fit(pd.DataFrame({"ds": s_fit.index, "y": s_fit.values}))
            dates = pd.to_datetime(np.unique(test.target_dates))
            f = m.predict(pd.DataFrame({"ds": dates}))
            fc[r] = dict(zip(f.ds, f.yhat))
    except Exception as e:
        print(f"  [Prophet] Stan backend failed ({type(e).__name__}); Prophet skipped for all folds. "
              f"Use --skip-prophet to silence.")
        _PROPHET_BROKEN = True
        return None
    pred = np.zeros_like(test.y, dtype=float)
    for i in range(len(pred)):
        for h in range(pred.shape[1]):
            pred[i, h] = fc[str(test.regions[i])][pd.Timestamp(test.target_dates[i, h])]
    return np.clip(pred, 0, None)


def install_gru_builder():
    """Add a 'gru' variant (same width/regularisation as the main-script LSTM baseline) to NeuralForecastModel."""
    if not H.TF_AVAILABLE:
        return False
    orig = H.build_hybrid_model

    def builder(seq_len, n_features, horizon, variant):
        if variant.lower() != "gru":
            return orig(seq_len, n_features, horizon, variant)
        L, Input, Model, tf, Adam = H.layers, H.Input, H.Model, H.tf, H.Adam
        inp = Input((seq_len, n_features), name="historical_features")
        x = L.GRU(64, return_sequences=True)(inp)
        x = L.Dropout(.2)(x)
        x = L.GRU(32)(x)
        x = L.Dense(64, activation="gelu")(x)
        x = L.Dropout(.2)(x)
        m = Model(inp, L.Dense(horizon)(x), name="GRU_baseline")
        m.compile(Adam(8e-4, clipnorm=1.0), loss=tf.keras.losses.Huber(), metrics=["mae"])
        return m

    H.build_hybrid_model = builder
    return True


def load_existing_ensemble(existing: Path, fold_label: str, test, seed=42) -> Optional[np.ndarray]:
    f = existing / f"fold_{fold_label}" / f"seed_{seed}" / "tables" / "test_predictions_long.csv"
    if not f.exists():
        f = existing / f"seed_{seed}" / "tables" / "test_predictions_long.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    t = t[t.model == "HATCN-Ensemble"]
    if t.empty:
        return None
    t["forecast_origin"] = pd.to_datetime(t.forecast_origin)
    piv = t.pivot_table(index=["region", "forecast_origin"], columns="horizon", values="prediction")
    keys = list(zip(test.regions.astype(str), pd.to_datetime(test.origin_dates)))
    try:
        return piv.loc[keys].to_numpy()
    except KeyError:
        return None


def run_baselines(args, features, folds, out: Path):
    series = region_series(features)
    gru_ok = install_gru_builder()
    metrics_rows, store = [], {}
    for D in folds:
        test = D["test"]
        print(f"\n[baselines] fold {D['label']}")
        t0 = time.time()
        res = {}
        arima = run_arima(args, series, D)
        if arima is not None:
            res["ARIMA (per region)"] = {None: arima}
            print(f"  ARIMA done in {time.time() - t0:.0f}s, RMSE={H.rmse_fast(test.y, arima):.4f}")
        if not args.skip_prophet:
            pr = run_prophet(args, series, D)
            if pr is not None:
                res["Prophet (static)"] = {None: pr}
        if gru_ok and not args.skip_deep:
            g = {}
            for seed in args.seeds_list:
                H.set_seed(seed)
                m = H.NeuralForecastModel("gru", D["anchor"], args.nn_restarts).fit(
                    D["tr"].X, D["train"].y, args.epochs, args.batch_size, seed, D["train"].origin_dates)
                g[seed] = m.predict(D["te"].X)
            res["GRU"] = g
        for name, by_seed in res.items():
            for seed, p in by_seed.items():
                store.setdefault((name, seed), []).append((D["label"], test, p))
                metrics_rows.append({"fold": D["label"], "seed": -1 if seed is None else seed, "model": name,
                                     **H.compute_metrics(test.y, p)})
    mt = pd.DataFrame(metrics_rows)
    mt.to_csv(out / "baselines_fold_seed_metrics.csv", index=False)
    # pooled over folds (per seed), then mean over seeds
    pooled = []
    for (name, seed), parts in store.items():
        y = np.concatenate([t.y for _, t, _ in parts]); p = np.concatenate([q for _, _, q in parts])
        pooled.append({"model": name, "seed": -1 if seed is None else seed, **H.compute_metrics(y, p),
                       "n_folds": len(parts)})
    pooled = pd.DataFrame(pooled)
    summ = pooled.groupby("model").agg(pooled_rmse_mean=("rmse", "mean"), pooled_rmse_sd=("rmse", "std"),
                                       pooled_mae_mean=("mae", "mean"), pooled_wape_mean=("wape_pct", "mean"),
                                       pooled_r2_mean=("r2", "mean"), n_seeds=("seed", "nunique")).reset_index()
    if args.existing_dir:
        f = Path(args.existing_dir) / "aggregate_rolling" / "rolling_pooled_summary.csv"
        if f.exists():
            main = pd.read_csv(f)[["model", "pooled_rmse_mean", "pooled_rmse_sd", "pooled_mae_mean",
                                   "pooled_wape_mean", "pooled_r2_mean"]]
            summ = pd.concat([main, summ], ignore_index=True)
    summ = summ.sort_values("pooled_rmse_mean").reset_index(drop=True)
    summ.to_csv(out / "baselines_vs_main_pooled_summary.csv", index=False)
    print("\nPooled summary (main models + new baselines):\n", summ.round(4).to_string(index=False))
    # paired comparison with HATCN-Ensemble (seed 42 predictions saved by hatcn_ensemble.py --save-predictions first/all)
    if args.existing_dir:
        rows = []
        for (name, seed), parts in store.items():
            if seed not in (None, 42):
                continue
            ys, ps, ens, ods = [], [], [], []
            for lab, test, p in parts:
                e = load_existing_ensemble(Path(args.existing_dir), lab, test)
                if e is None:
                    ys = []
                    break
                ys.append(test.y); ps.append(p); ens.append(e); ods.append(test.origin_dates)
            if not ys:
                continue
            y, p, e, od = (np.concatenate(v) for v in (ys, ps, ens, ods))
            idx = H.moving_block_indices(od, args.bootstrap, args.block_weeks, 42 + 31)
            pb = H.paired_block_bootstrap_diff(y, e, p, idx)       # ensemble minus baseline, negative = ensemble better
            dm, dp = H.diebold_mariano_by_date(y, p, e, od, args.horizon)
            rows.append({"baseline": name, **pb, "DM_baseline_minus_ref": dm, "DM_p_value": dp})
        if rows:
            fam = pd.DataFrame(rows)
            fam["bootstrap_p_holm"] = H.holm_adjust(fam.p_two_sided.to_numpy())
            fam["DM_p_holm"] = H.holm_adjust(fam.DM_p_value.to_numpy())
            fam.to_csv(out / "baselines_paired_vs_ensemble_seed42.csv", index=False)
            print("\nPaired vs HATCN-Ensemble (seed 42, ensemble minus baseline):\n", fam.round(4).to_string(index=False))


# =============================================================================
# C. ROLLING / ADAPTIVE CONFORMAL RECALIBRATION (post hoc, no retraining)
# =============================================================================
def online_intervals(y, p, origin_dates, target_dates, q0, delay, window, gamma, floor=.5, alpha=.05,
                     min_n=30, adaptive=False):
    """Relative-score conformal with (a) window-based quantile of REALISED scores (target_date <= origin - delay)
    or (b) the same plus ACI alpha updating (Gibbs & Candes 2021). Returns lower, upper arrays."""
    n, Hh = y.shape
    scores = np.abs(y - p) / (np.clip(p, 0, None) + floor)
    od = pd.to_datetime(origin_dates)
    td = pd.to_datetime(target_dates.reshape(-1)).values.reshape(target_dates.shape)
    order = np.argsort(od.values, kind="stable")
    q_used = np.zeros((n, Hh))
    a_t = np.full(Hh, alpha)
    # error bookkeeping for ACI: for each date, miss rate of intervals issued at that date once realised
    issued = {}
    uniq = sorted(pd.unique(od))
    ptr_rows = {d: np.where(od.values == d)[0] for d in uniq}
    done = set()
    for d in uniq:
        cutoff = pd.Timestamp(d) - pd.Timedelta(weeks=delay)
        for h in range(Hh):
            real = np.where(td[:, h] <= np.datetime64(cutoff))[0]
            if adaptive:                                  # update alpha_h with targets that became observable
                new = [i for i in real if (i, h) in issued and (i, h) not in done]
                if new:
                    miss = np.mean([scores[i, h] > issued[(i, h)] for i in new])
                    a_t[h] = float(np.clip(a_t[h] + gamma * (alpha - miss), 0.005, 0.5))
                    done.update((i, h) for i in new)
            if len(real) >= min_n:
                dates_real = od.values[real]
                recent = real[dates_real >= (np.datetime64(cutoff) - np.timedelta64(7 * window, "D"))]
                pool = scores[recent if len(recent) >= min_n else real, h]
                lvl = float(np.clip(1 - (a_t[h] if adaptive else alpha), 0.5, 0.999))
                k = min(len(pool) - 1, int(np.ceil((len(pool) + 1) * lvl)) - 1)
                q = float(np.sort(pool)[k])
            else:
                q = float(q0[h])
            q_used[ptr_rows[d], h] = q
            for i in ptr_rows[d]:
                issued[(i, h)] = q
    scale = np.clip(p, 0, None) + floor
    return np.clip(p - q_used * scale, 0, None), p + q_used * scale


def interval_table(y, lo, hi, label, meta):
    rows = []
    for h in range(y.shape[1]):
        yy, ll, uu = y[:, h], lo[:, h], hi[:, h]
        sc = (uu - ll) + (2 / .05) * (ll - yy) * (yy < ll) + (2 / .05) * (yy - uu) * (yy > uu)
        rows.append({**meta, "method": label, "horizon": h + 1, "PICP": float(np.mean((yy >= ll) & (yy <= uu))),
                     "mean_width": float(np.mean(uu - ll)), "mean_interval_score": float(np.mean(sc))})
    return rows


def run_conformal(args, out: Path):
    if not args.existing_dir:
        print("[conformal] --existing-dir (output of hatcn_ensemble.py with saved test_predictions_long.csv) is required.")
        return
    root = Path(args.existing_dir)
    files = sorted(root.glob("fold_*/seed_*/tables/test_predictions_long.csv")) or \
        sorted(root.glob("seed_*/tables/test_predictions_long.csv"))
    if not files:
        print("[conformal] no test_predictions_long.csv found; run hatcn_ensemble.py with --save-predictions first/all.")
        return
    rows = []
    for f in files:
        tdir = f.parent
        cal = pd.read_csv(tdir / "prediction_interval_calibration.csv")
        q0 = cal.sort_values("horizon").conformal_q95.to_numpy()
        floor = args.interval_floor
        t = pd.read_csv(f)
        t = t[t.model == "HATCN-Ensemble"].copy()
        if t.empty:
            continue
        t["forecast_origin"] = pd.to_datetime(t.forecast_origin)
        t["target_date"] = pd.to_datetime(t.target_date)
        keys = (t.groupby(["region", "forecast_origin"]).size().reset_index()[["region", "forecast_origin"]])
        ypiv = t.pivot_table(index=["region", "forecast_origin"], columns="horizon", values="actual")
        ppiv = t.pivot_table(index=["region", "forecast_origin"], columns="horizon", values="prediction")
        tpiv = t.pivot_table(index=["region", "forecast_origin"], columns="horizon", values="target_date",
                             aggfunc="first")
        ppiv, ypiv, tpiv = ppiv.loc[ypiv.index], ypiv, tpiv.loc[ypiv.index]
        y, p = ypiv.to_numpy(), ppiv.to_numpy()
        od = ypiv.index.get_level_values("forecast_origin").to_numpy()
        td = np.stack([pd.to_datetime(tpiv[c]).to_numpy() for c in tpiv.columns], axis=1)
        parts = f.parts
        fold = next((s[5:] for s in parts if s.startswith("fold_")), "single")
        seed = next((int(s[5:]) for s in parts if s.startswith("seed_")), -1)
        meta = {"fold": fold, "seed": seed}
        scale = p + floor
        rows += interval_table(y, np.clip(p - q0[None] * scale, 0, None), p + q0[None] * scale,
                               "static split conformal", meta)
        for w in args.conformal_windows:
            lo, hi = online_intervals(y, p, od, td, q0, args.reporting_delay_weeks, w, args.aci_gamma,
                                      floor=floor, adaptive=False)
            rows += interval_table(y, lo, hi, f"rolling conformal (window {w} wk)", meta)
            lo, hi = online_intervals(y, p, od, td, q0, args.reporting_delay_weeks, w, args.aci_gamma,
                                      floor=floor, adaptive=True)
            rows += interval_table(y, lo, hi, f"adaptive ACI (window {w} wk, gamma {args.aci_gamma})", meta)
        print(f"[conformal] {fold} seed {seed}: done")
    res = pd.DataFrame(rows)
    res.to_csv(out / "conformal_recalibration_by_run.csv", index=False)
    summ = (res.groupby(["method", "horizon"]).agg(PICP=("PICP", "mean"), PICP_sd=("PICP", "std"),
                                                    mean_width=("mean_width", "mean"),
                                                    mean_interval_score=("mean_interval_score", "mean"),
                                                    n_runs=("fold", "size")).reset_index())
    summ.to_csv(out / "conformal_recalibration_summary.csv", index=False)
    print("\nConformal recalibration (nominal 0.95):\n", summ.round(3).to_string(index=False))


# =============================================================================
def main():
    parser = H.build_parser()
    parser.set_defaults(output_dir="flu_output_pending", seeds="42,43,44", aggregate_only=False)
    g = parser.add_argument_group("pending analyses")
    g.add_argument("--main-module", default=None, help="main script module name (default: hatcn_ensemble)")
    g.add_argument("--tasks", default="cluster,baselines,conformal")
    g.add_argument("--existing-dir", default=None, help="output directory of the main hatcn_ensemble.py run")
    g.add_argument("--cluster-k", default="2,3,4,5,6,8")
    g.add_argument("--cluster-algos", default="kmeans,gmm,ward")
    g.add_argument("--cluster-views", default="temporal,temporal_seasonal")
    g.add_argument("--cluster-models", default="ridge,rf")
    g.add_argument("--cluster-rf-trees", type=int, default=60)
    g.add_argument("--cluster-stability-reps", type=int, default=5)
    g.add_argument("--pca-components", type=int, default=3)
    g.add_argument("--arima-max-p", type=int, default=3)
    g.add_argument("--arima-max-q", type=int, default=2)
    g.add_argument("--skip-prophet", action="store_true")
    g.add_argument("--conformal-windows", type=lambda s: [int(x) for x in s.split(",")], default=[26, 52])
    g.add_argument("--aci-gamma", type=float, default=0.02)
    args = parser.parse_args()
    H._validate_args(parser, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    if tasks == {"conformal"}:
        run_conformal(args, out)
        print(f"\nOutputs in {out.resolve()}")
        return
    df, features, all_columns, plan = build_plan(args)
    folds = [prepare_fold(args, all_columns, item) for item in plan]
    if "cluster" in tasks:
        run_cluster(args, folds, out)
    if "baselines" in tasks:
        run_baselines(args, features, folds, out)
    if "conformal" in tasks:
        run_conformal(args, out)
    print(f"\nOutputs in {out.resolve()}")


if __name__ == "__main__":
    main()
