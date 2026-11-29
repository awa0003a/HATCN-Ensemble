#!/usr/bin/env python3
"""
synthetic_audit.py -- closes the synthetic-dataset reviewer comments (R1.2, R3.3, R3.4, R3.6, and the data
needed for R2.5 / R1.4 on the synthetic panel).  Independent of hatcn_ensemble.py (numpy, pandas, scikit-learn only).

  1. generate  : paper-faithful synthetic panel following Eqs. (3)-(5) of the manuscript (10 regions x 522 weeks,
                 2015-01-04 .. 2024-12-29, N = 5,220 records); regions are named hhs1..hhs10 so that hatcn_ensemble.py can run
                 everything on it (graph baseline, stress tests, conformal) through --data-mode csv.
  2. leakage   : controlled leakage ablation on that panel.  The SAME features/models/split are evaluated with
                 (a) all-causal features, (b) + centred smoothing / centred rolling std (Eq. 6-7),
                 (c) + whole-series entropy/Hurst/Lyapunov (Eq. 10-12), (d) + clustering/PCA fitted on all data
                 (Eq. 13), (e) all three (= the original pipeline).  Shows what produced R^2 > 0.99.
  3. windows   : window-count accounting (R3.6) and a feature inventory with one consistent count (R3.4).

Usage
  python synthetic_audit.py --out-dir syn_audit                       # all three parts
  python synthetic_audit.py --out-dir syn_audit --only generate       # just the CSV for hatcn_ensemble.py
Outputs (in --out-dir): synthetic_paper_hhs.csv, synthetic_leakage_ablation.csv, synthetic_window_accounting.csv,
  synthetic_feature_inventory.csv, fig_synthetic_leakage.png
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Paper-faithful generator (Eqs. 3-5)
# =============================================================================
def generate_paper_synthetic(seed=42, n_regions=10, n_weeks=522, start="2015-01-04", kappa=0.25,
                             outbreak_prob=0.02, outbreak_scale=0.9, outbreak_decay=0.6):
    """y_{r,t} = (mu_r + S_{r,t} + delta*(t_year - t0) + Phi_{r,t} + xi_{r,t} + env_{r,t} + eps_{r,t}) * (1 - 0.35 v_r)

    mu_r ~ U(1.2, 2.8); S = alpha_r [sin + 0.4 sin(2x) + 0.2 sin(3x)] with alpha_r ~ U(0.8, 1.5) and a region-specific
    peak week; delta = 0.02; Phi = spatial coupling with C_ij = exp(-|i-j|/2.5) (row-normalised, lagged one week);
    xi = Poisson-thinned exponential outbreak bursts (persistence 0.6); eps ~ N(0, 0.15^2);
    env = 0.08 (T-10)/15 - 0.05 (H-60)/20.   (Assumed constants not given in the manuscript: kappa, outbreak parameters,
    peak-week range U(3, 9), temperature/humidity seasonality; state them in the paper.)
    """
    rng = np.random.default_rng(seed)
    R, T = n_regions, n_weeks
    dates = pd.date_range(start, periods=T, freq="W-SUN")
    mu = rng.uniform(1.2, 2.8, R)
    alpha = rng.uniform(0.8, 1.5, R)
    peak = rng.uniform(3, 9, R)                     # peak week of the first harmonic
    wstar = peak - 13.0
    vacc = rng.uniform(0.40, 0.80, R)
    tb, hb = rng.uniform(7, 15, R), rng.uniform(50, 70, R)
    idx = np.arange(R)
    C = np.exp(-np.abs(idx[:, None] - idx[None, :]) / 2.5)
    np.fill_diagonal(C, 0.0)
    C = C / C.sum(1, keepdims=True)
    y = np.zeros((T, R))
    base_prev = np.zeros(R)
    xi = np.zeros(R)
    rows = []
    for t in range(T):
        w = float(min(int(dates[t].isocalendar().week), 52))
        S = alpha * (np.sin(2 * np.pi * (w - wstar) / 52) + 0.4 * np.sin(4 * np.pi * (w - wstar) / 52)
                     + 0.2 * np.sin(6 * np.pi * (w - wstar) / 52))
        temp = tb + 10 * np.sin(2 * np.pi * (w - 14) / 52) + rng.normal(0, 2, R)
        hum = hb + 12 * np.cos(2 * np.pi * w / 52) + rng.normal(0, 5, R)
        env = 0.08 * (temp - 10) / 15 - 0.05 * (hum - 60) / 20
        drift = 0.02 * (t / 52.18)
        phi = kappa * (C @ (y[t - 1] - base_prev)) if t > 0 else np.zeros(R)
        xi = outbreak_decay * xi + (rng.random(R) < outbreak_prob) * rng.exponential(outbreak_scale, R)
        base = mu + S + drift + env
        raw = base + phi + xi + rng.normal(0, 0.15, R)
        y[t] = np.clip(raw * (1 - 0.35 * vacc), 0.1, None)
        base_prev = base * (1 - 0.35 * vacc)
        school = int(w not in (1, 26, 27, 28, 29, 30, 52))
        for r in range(R):
            rows.append({"date": dates[t], "region": f"hhs{r + 1}", "ili_percent": float(y[t, r]),
                         "temperature": float(temp[r]), "humidity": float(hum[r]),
                         "vaccination_coverage": float(vacc[r]),
                         "mobility_index": float(0.85 + 0.10 * school + rng.normal(0, 0.025)),
                         "school_in_session": school, "data_source": "synthetic_paper_eqs3-5"})
    return pd.DataFrame(rows)


# =============================================================================
# 2. Complexity measures (whole-series = leaky, trailing = causal)
# =============================================================================
def sample_entropy(x, m=2, r_frac=0.2):
    x = np.asarray(x, float)
    n = len(x)
    r = r_frac * x.std()
    if n < m + 3 or r <= 0:
        return np.nan
    def count(mm):
        X = np.lib.stride_tricks.sliding_window_view(x, mm)[: n - m]
        d = np.abs(X[:, None, :] - X[None, :, :]).max(-1)
        return (d <= r).sum() - len(X)             # exclude self-matches
    b, a = count(m), count(m + 1)
    return float(-np.log(a / b)) if a > 0 and b > 0 else np.nan


def hurst_rs(x):
    x = np.asarray(x, float)
    n = len(x)
    sizes = [s for s in (6, 8, 13, 26, 52, 104, 260) if s <= n]
    if len(sizes) < 3:
        return np.nan
    ls, lr = [], []
    for s in sizes:
        vals = []
        for k in range(n // s):
            c = x[k * s:(k + 1) * s]
            z = np.cumsum(c - c.mean())
            sd = c.std()
            if sd > 0:
                vals.append((z.max() - z.min()) / sd)
        if vals:
            ls.append(np.log(s)); lr.append(np.log(np.mean(vals)))
    return float(np.polyfit(ls, lr, 1)[0]) if len(ls) >= 3 else np.nan


def lyapunov_rosenstein(x, m=3, tau=1, k_max=4, excl=3):
    x = np.asarray(x, float)
    n = len(x) - (m - 1) * tau
    if n < 12:
        return np.nan
    V = np.stack([x[i * tau:i * tau + n] for i in range(m)], 1)
    D = np.linalg.norm(V[:, None] - V[None], axis=-1)
    ii = np.arange(n)
    D[np.abs(ii[:, None] - ii[None]) <= excl] = np.inf
    nn = D.argmin(1)
    div = []
    for k in range(1, k_max + 1):
        ok = (ii + k < n) & (nn + k < n)
        d = np.linalg.norm(V[ii[ok] + k] - V[nn[ok] + k], axis=1)
        d = d[d > 0]
        if len(d) < 3:
            return np.nan
        div.append(np.mean(np.log(d)))
    return float(np.polyfit(np.arange(1, k_max + 1), div, 1)[0])


# =============================================================================
# 3. Leakage ablation
# =============================================================================
ENV = ["temperature", "humidity", "vaccination_coverage", "mobility_index", "school_in_session"]


def centered(a, w=5, fn="mean"):
    s = pd.Series(a)
    r = s.rolling(w, center=True, min_periods=1)
    return (r.mean() if fn == "mean" else r.std().fillna(0)).values


def build_origin_table(df, L=12, H=4, trail=52):
    """One row per (region, forecast origin t) with every feature group; features are labelled causal / leaky."""
    recs = []
    for reg, g in df.sort_values(["region", "date"]).groupby("region", sort=False):
        y = g.ili_percent.values.astype(float)
        T = len(y)
        dates = g.date.values
        wk = pd.DatetimeIndex(dates).isocalendar().week.values.astype(float)
        cm5, cs5 = centered(y, 5, "mean"), centered(y, 5, "std")           # Eq. 6-7 (uses t+1, t+2)
        whole = [sample_entropy(y), hurst_rs(y), lyapunov_rosenstein(y)]    # Eq. 10-12 over the full series
        for t in range(L - 1, T - H):
            lags = y[t - L + 1:t + 1][::-1]
            row = {"region": reg, "date": dates[t], "t": t}
            row.update({f"lag_{k}": lags[k] for k in range(L)})
            for w in (4, 8, 12):
                seg = y[t - w + 1:t + 1]
                row[f"roll_mean_{w}"] = seg.mean()
                row[f"roll_std_{w}"] = seg.std()
            for h in (1, 2):
                row[f"week_sin{h}"] = np.sin(2 * np.pi * h * wk[t] / 52)
                row[f"week_cos{h}"] = np.cos(2 * np.pi * h * wk[t] / 52)
            for c in ENV:
                row[c] = g[c].values[t]
            tr = y[max(0, t - trail + 1):t + 1]
            row["cx_sampen_causal"] = sample_entropy(tr) if len(tr) >= 26 else np.nan
            row["cx_hurst_causal"] = hurst_rs(tr) if len(tr) >= 26 else np.nan
            row["cx_lyap_causal"] = lyapunov_rosenstein(tr) if len(tr) >= 26 else np.nan
            row["leakA_center_mean5"], row["leakA_center_std5"] = cm5[t], cs5[t]
            row["leakB_sampen_all"], row["leakB_hurst_all"], row["leakB_lyap_all"] = whole
            for h in range(1, H + 1):
                row[f"y_h{h}"] = y[t + h]
            recs.append(row)
    return pd.DataFrame(recs)


GROUPS = {
    "lags": [f"lag_{k}" for k in range(12)],
    "rolling_causal": [f"roll_{s}_{w}" for w in (4, 8, 12) for s in ("mean", "std")],
    "seasonal": ["week_sin1", "week_cos1", "week_sin2", "week_cos2"],
    "environment": ENV,
    "complexity_causal": ["cx_sampen_causal", "cx_hurst_causal", "cx_lyap_causal"],
    "centered_smoothing[LEAK]": ["leakA_center_mean5", "leakA_center_std5"],
    "complexity_whole_series[LEAK]": ["leakB_sampen_all", "leakB_hurst_all", "leakB_lyap_all"],
}


def split_masks(tab, fr=(0.70, 0.15, 0.15), H=4):
    dates = np.sort(tab.date.unique())
    n = len(dates)
    c1, c2 = dates[int(fr[0] * n)], dates[int((fr[0] + fr[1]) * n)]
    d = tab.date.values
    # embargo: an origin belongs to a split only if its last target (t+H weeks) is before the next split starts
    emb = np.timedelta64(7 * H, "D")
    tr = d + emb <= c1
    va = (d >= c1) & (d + emb <= c2)
    te = d >= c2
    return tr, va, te


def cluster_onehot(Xwin, fit_mask, k=3, seed=0):
    sc = StandardScaler().fit(Xwin[fit_mask])
    pca = PCA(3, random_state=seed).fit(sc.transform(Xwin[fit_mask]))
    km = KMeans(k, n_init=10, random_state=seed).fit(pca.transform(sc.transform(Xwin[fit_mask])))
    lab = km.predict(pca.transform(sc.transform(Xwin)))
    return np.eye(k)[lab]


def fit_eval(X, Y, tr, va, te, kind, seed=0):
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-9
    Xs = np.nan_to_num((X - mu) / sd)
    if kind == "ridge":
        best, bm = np.inf, None
        for a in (0.1, 1, 10, 100, 1000):
            m = Ridge(alpha=a).fit(Xs[tr], Y[tr])
            e = np.sqrt(np.mean((m.predict(Xs[va]) - Y[va]) ** 2))
            if e < best:
                best, bm = e, m
        P = bm.predict(Xs[te])
    else:
        m = RandomForestRegressor(150, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=seed).fit(Xs[tr], Y[tr])
        P = m.predict(Xs[te])
    return P


def metrics(Y, P):
    out = {"rmse": float(np.sqrt(np.mean((Y - P) ** 2))),
           "r2": float(1 - np.sum((Y - P) ** 2) / np.sum((Y - Y.mean()) ** 2))}
    for h in range(Y.shape[1]):
        out[f"r2_h{h + 1}"] = float(1 - np.sum((Y[:, h] - P[:, h]) ** 2) / np.sum((Y[:, h] - Y[:, h].mean()) ** 2))
        out[f"rmse_h{h + 1}"] = float(np.sqrt(np.mean((Y[:, h] - P[:, h]) ** 2)))
    return out


def run_leakage(df, out, models=("ridge", "rf"), seed=0, H=4):
    t0 = time.time()
    tab = build_origin_table(df, 12, H)
    print(f"[leakage] origin table {tab.shape} built in {time.time() - t0:.0f}s")
    Ycols = [f"y_h{h}" for h in range(1, H + 1)]
    Y = tab[Ycols].values
    tr, va, te = split_masks(tab, H=H)
    print(f"[leakage] origins  train {tr.sum()}  val {va.sum()}  test {te.sum()}")
    base = GROUPS["lags"] + GROUPS["rolling_causal"] + GROUPS["seasonal"] + GROUPS["environment"]
    # all-data vs train-only clustering of the lag window (Eq. 13)
    lagX = tab[GROUPS["lags"]].values
    cl_clean = cluster_onehot(lagX, tr, seed=seed)
    cl_leak = cluster_onehot(lagX, np.ones(len(tab), bool), seed=seed)
    configs = {
        "1 causal (train-only everything)": (base + GROUPS["complexity_causal"], cl_clean),
        "2 + centred smoothing/std (Eq.6-7)": (base + GROUPS["complexity_causal"] + GROUPS["centered_smoothing[LEAK]"], cl_clean),
        "3 + whole-series entropy/Hurst/Lyapunov (Eq.10-12)": (base + GROUPS["complexity_whole_series[LEAK]"], cl_clean),
        "4 + all-data clustering/PCA (Eq.13)": (base + GROUPS["complexity_causal"], cl_leak),
        "5 all three leaks (original pipeline)": (base + GROUPS["centered_smoothing[LEAK]"] + GROUPS["complexity_whole_series[LEAK]"], cl_leak),
    }
    rows = []
    pers = metrics(Y[te], np.repeat(tab["lag_0"].values[te][:, None], H, 1))
    rows.append({"config": "persistence (last observation)", "model": "naive", "n_features": 1, "n_test": int(te.sum()), **pers})
    inventory = []
    for name, (cols, cl) in configs.items():
        X = np.hstack([tab[cols].values, cl])
        for kind in models:
            P = fit_eval(X, Y, tr, va, te, kind, seed)
            m = metrics(Y[te], P)
            rows.append({"config": name, "model": kind, "n_features": X.shape[1], "n_test": int(te.sum()), **m})
            print(f"  {name:<52s} {kind:<5s} RMSE {m['rmse']:.4f}  R2 {m['r2']:.4f}  (features {X.shape[1]})")
        if name.startswith("1 "):
            for c in cols:
                grp = next(g for g, v in GROUPS.items() if c in v)
                inventory.append({"feature": c, "group": grp, "causal": "LEAK" not in grp})
            for j in range(3):
                inventory.append({"feature": f"cluster_onehot_{j}", "group": "cluster (train-only k-means on PCA(3))", "causal": True})
    res = pd.DataFrame(rows)
    res.to_csv(out / "synthetic_leakage_ablation.csv", index=False)
    inv = pd.DataFrame(inventory)
    inv.to_csv(out / "synthetic_feature_inventory.csv", index=False)
    print(f"[leakage] causal feature count (single number to use everywhere in the paper): {len(inv)}")
    print(inv.groupby("group").size().to_string())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3.6))
        rr = res[res.model.isin(["ridge", "rf"])]
        for kind, off in (("ridge", -0.2), ("rf", 0.2)):
            s = rr[rr.model == kind]
            ax.barh(np.arange(len(s)) + off, s.r2, height=0.38, label=kind)
        ax.set_yticks(np.arange(len(s))); ax.set_yticklabels([c.split(" ", 1)[1] if c[0].isdigit() else c for c in s.config], fontsize=7)
        ax.invert_yaxis(); ax.set_xlabel("test R$^2$ (pooled h=1..4)"); ax.legend(fontsize=7)
        ax.set_xlim(max(0, res.r2.min() - 0.05), 1.0)
        fig.tight_layout(); fig.savefig(out / "fig_synthetic_leakage.png", dpi=200); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    return res


# =============================================================================
# 4. Window accounting (R3.6)
# =============================================================================
def window_accounting(df, out, L=12, H=4, delay=0):
    T = df.groupby("region").size()
    N = int(sum(max(0, t - L - H + 1 - delay) for t in T))
    dates = np.sort(df.date.unique())
    n = len(dates)
    rows = [{"quantity": "regions", "value": len(T)}, {"quantity": "weeks per region (T)", "value": int(T.iloc[0])},
            {"quantity": "region-week records", "value": int(T.sum())}, {"quantity": "L (look-back)", "value": L},
            {"quantity": "H (horizon)", "value": H}, {"quantity": "delay", "value": delay},
            {"quantity": "sequences N = sum_r (T_r - L - H + 1 - delay)", "value": N}]
    origins = pd.DataFrame([{"date": d, "region": r} for r in T.index for d in dates[L - 1:n - H]])
    tr, va, te = split_masks(origins, H=H)
    for nm, m in (("train origins", tr), ("validation origins", va), ("test origins", te)):
        rows.append({"quantity": f"{nm} (same split as the leakage ablation, {H - 1}-week embargo)", "value": int(m.sum())})
    rows.append({"quantity": "origins dropped by the embargo", "value": int((~(tr | va | te)).sum())})
    pd.DataFrame(rows).to_csv(out / "synthetic_window_accounting.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="syn_audit")
    ap.add_argument("--only", choices=["generate", "leakage", "windows"], default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--models", default="ridge,rf")
    ap.add_argument("--regions", type=int, default=10)
    ap.add_argument("--weeks", type=int, default=522)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = generate_paper_synthetic(a.seed, a.regions, a.weeks)
    df.to_csv(out / "synthetic_paper_hhs.csv", index=False)
    print(f"[generate] {len(df):,} records -> {out / 'synthetic_paper_hhs.csv'}  "
          f"(ILI mean {df.ili_percent.mean():.2f}, SD {df.ili_percent.std():.2f}, range {df.ili_percent.min():.2f}-{df.ili_percent.max():.2f})")
    if a.only == "generate":
        return
    if a.only in (None, "windows"):
        window_accounting(df, out)
    if a.only in (None, "leakage"):
        run_leakage(df, out, tuple(a.models.split(",")), a.seed)
    print(f"\nOutputs in {out}")


if __name__ == "__main__":
    main()
