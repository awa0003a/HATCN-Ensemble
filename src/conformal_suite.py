#!/usr/bin/env python3
"""
conformal_suite.py -- interval calibration study (Reviewer 2 comment 3; Reviewer 3 comment 5).

PROTOCOL (one forecast origin t, reporting delay d, horizon h)
  * A conformity score of an earlier forecast enters the calibration pool only when its target week is <= t - d,
    i.e. when the outcome had been PUBLISHED at origin t. The current and future targets are never used.
    This is asserted at every step and the smallest observed slack is written to the output.
  * The pool is initialised with the validation-period (out-of-fold) scores and keeps the most recent
    --window weeks of published scores. Test-season outcomes therefore DO enter the online methods, but only
    after publication (prequential evaluation).

METHODS   static split conformal | rolling conformal | rolling with a test-only pool (the submitted protocol) |
          adaptive conformal inference (Gibbs & Candes 2021) | CQR (Romano et al. 2019) | CQR + ACI
Also writes exchangeability diagnostics that show WHY static coverage fails.

  python conformal_suite.py --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 \
         --existing-dir flu_output_full --output-dir out_conformal
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
import revcommon as C  # noqa: E402
from extra_analyses import build_plan, prepare_fold  # noqa: E402

ALPHA = 0.05


def quantile_of(pool: np.ndarray, level: float) -> float:
    n = len(pool)
    k = int(np.ceil((n + 1) * level))
    return float(np.max(pool)) if k > n else float(np.partition(pool, max(k - 1, 0))[max(k - 1, 0)])


def online_quantiles(val_s, val_od, val_td, test_s, test_od, test_td, delay, window, gamma=None,
                     seed_with_validation=True, q0=None, min_n=30):
    """Quantile used for each test row and horizon. gamma=None: fixed alpha; otherwise ACI.
    Returns q (n_test, H) and the smallest (origin - delay - used target date) in weeks, which must be >= 0."""
    n, Hh = test_s.shape
    q = np.zeros((n, Hh))
    dates = np.unique(test_od)
    alpha_t = np.full(Hh, ALPHA)
    pending = [[] for _ in range(Hh)]                       # (target date, miss) of issued test intervals
    slack = np.inf
    for t in dates:
        rows = np.flatnonzero(test_od == t)
        published = t - np.timedelta64(7 * delay, "D")
        for h in range(Hh):
            if gamma is not None:                           # one ACI step per week of newly published outcomes
                ready = [p for p in pending[h] if p[0] <= published]
                pending[h] = [p for p in pending[h] if p[0] > published]
                for week in sorted({p[0] for p in ready}):
                    err = np.mean([p[1] for p in ready if p[0] == week])
                    alpha_t[h] += gamma * (ALPHA - err)
            past = test_td[:, h] <= published
            scores, tdates = test_s[past, h], test_td[past, h]
            if seed_with_validation:
                ok = val_td[:, h] <= published
                scores = np.concatenate([val_s[ok, h], scores])
                tdates = np.concatenate([val_td[ok, h], tdates])
            if window is not None and len(tdates):
                recent = tdates > published - np.timedelta64(7 * window, "D")
                if recent.sum() >= min_n:
                    scores, tdates = scores[recent], tdates[recent]
            if len(scores) >= min_n:
                slack = min(slack, (published - tdates.max()) / np.timedelta64(7, "D"))
                level = float(np.clip(1 - alpha_t[h], 0.0, 1.0))
                q[rows, h] = quantile_of(scores, level)
            else:
                q[rows, h] = q0[h]
            if gamma is not None:
                pending[h] += [(test_td[i, h], float(test_s[i, h] > q[i, h])) for i in rows]
    assert slack >= 0, "a calibration score used an outcome that was not yet published"
    return q, float(slack)


def evaluate(y, lo, hi, weeks, regions):
    rows = []
    in_season = (weeks >= 40) | (weeks <= 20)
    for h in range(y.shape[1]):
        yy, l, u = y[:, h], lo[:, h], hi[:, h]
        cover = (yy >= l) & (yy <= u)
        score = (u - l) + (2 / ALPHA) * (l - yy) * (yy < l) + (2 / ALPHA) * (yy - u) * (yy > u)
        by_region = pd.Series(cover).groupby(regions).mean()
        rows.append({"horizon": h + 1, "PICP": cover.mean(), "mean_width": np.mean(u - l),
                     "interval_score": score.mean(),
                     "PICP_in_season": cover[in_season[:, h]].mean() if in_season[:, h].any() else np.nan,
                     "PICP_off_season": cover[~in_season[:, h]].mean() if (~in_season[:, h]).any() else np.nan,
                     "PICP_worst_region": by_region.min()})
    return rows


def fit_cqr(D, seed):
    """Lower/upper quantile boosting on the same inputs and delta target; returns (val_lo, val_hi, te_lo, te_hi)."""
    tr, va, te, anchor = D["tr"], D["va"], D["te"], D["anchor"]
    Xtr, ytr = H.flatten(tr.X), tr.y - anchor(tr.X)
    out = []
    models = {}
    for qlevel in (ALPHA / 2, 1 - ALPHA / 2):
        models[qlevel] = [HistGradientBoostingRegressor(loss="quantile", quantile=qlevel, max_iter=200,
                                                        learning_rate=0.05, max_depth=3, min_samples_leaf=20,
                                                        random_state=seed).fit(Xtr, ytr[:, h])
                          for h in range(ytr.shape[1])]
    for s in (va, te):
        pred = [np.stack([m.predict(H.flatten(s.X)) for m in models[q]], 1) + anchor(s.X)
                for q in (ALPHA / 2, 1 - ALPHA / 2)]
        lo = np.clip(np.minimum(*pred), 0, None)
        hi = np.maximum(*pred)
        out += [lo, hi]
    return out


def lag1(x):
    x = x - x.mean()
    return float((x[1:] @ x[:-1]) / (x @ x)) if len(x) > 2 and x @ x > 0 else np.nan


def diagnostics(val_s, test_s, val_od, test_od, test_regions, fold, rng):
    rows = []
    for h in range(val_s.shape[1]):
        weekly = pd.Series(test_s[:, h]).groupby(test_od).mean()
        piv = pd.DataFrame({"t": test_od, "r": test_regions, "s": test_s[:, h]}).pivot_table(index="t", columns="r",
                                                                                           values="s")
        corr = piv.corr().to_numpy()
        cross = float(np.nanmean(corr[~np.eye(len(corr), dtype=bool)]))
        ks = stats.ks_2samp(val_s[:, h], test_s[:, h]).statistic
        # block permutation of whole weeks: respects serial and cross-region dependence
        pooled = pd.concat([pd.DataFrame({"t": val_od, "s": val_s[:, h]}), pd.DataFrame({"t": test_od, "s": test_s[:, h]})])
        blocks = [g.s.to_numpy() for _, g in pooled.groupby(pooled.t.to_numpy().astype("datetime64[D]").astype("int64") // 56)]
        n_val, hits = len(val_s), 0
        for _ in range(500):
            order = rng.permutation(len(blocks))
            flat = np.concatenate([blocks[i] for i in order])
            hits += stats.ks_2samp(flat[:n_val], flat[n_val:]).statistic >= ks
        phi = lag1(weekly.to_numpy())
        n_weeks = len(weekly)
        rows.append({"fold": fold, "horizon": h + 1, "median_score_test_over_val": np.median(test_s[:, h]) /
                     np.median(val_s[:, h]), "ks_statistic": ks, "ks_block_permutation_p": (1 + hits) / 501,
                     "lag1_autocorr_weekly_score": phi, "mean_cross_region_corr": cross,
                     "effective_weeks": n_weeks * (1 - max(phi, 0)) / (1 + max(phi, 0)), "n_weeks": n_weeks})
    return rows


def main():
    p = H.build_parser()
    p.set_defaults(output_dir="out_conformal")
    p.add_argument("--existing-dir", required=True)
    p.add_argument("--window", type=int, default=52)
    p.add_argument("--aci-gamma", default="0.005,0.02,0.05")
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = C.load_runs(args.existing_dir)
    df, features, all_columns, plan = build_plan(args)
    folds = {item["label"]: prepare_fold(args, all_columns, item) for item in plan}
    gammas = [float(g) for g in args.aci_gamma.split(",")]
    delay, floor = args.reporting_delay_weeks, args.interval_floor
    rows, diag, slacks = [], [], []
    rng = np.random.default_rng(1)
    for r in runs:
        D = folds[r["fold"]]
        assert np.allclose(D["test"].y, r["test_y"]), "data differ from those of the main run"
        mask = np.isfinite(r["val"]["HATCN-Ensemble"]).all(1)
        vp, vy = r["val"]["HATCN-Ensemble"][mask], r["val_y"][mask]
        p_, y = r["test"]["HATCN-Ensemble"], r["test_y"]
        vod, vtd = r["val_origin"][mask], r["val_target"][mask]
        od, td, wk, reg = r["test_origin"], r["test_target"], r["test_week"], r["test_region"]
        scale_v, scale_t = np.clip(vp, 0, None) + floor, np.clip(p_, 0, None) + floor
        vs, ts = np.abs(vy - vp) / scale_v, np.abs(y - p_) / scale_t
        q0 = np.array([quantile_of(vs[:, h], 1 - ALPHA) for h in range(y.shape[1])])
        diag += diagnostics(vs, ts, vod, od, reg, r["fold"], rng) if r["seed"] == runs[0]["seed"] else []

        def add(method, lo, hi):
            rows.extend({**e, "method": method, "fold": r["fold"], "seed": r["seed"]}
                        for e in evaluate(y, lo, hi, wk, reg))

        def rel(q):
            return np.clip(p_ - q * scale_t, 0, None), p_ + q * scale_t

        add("static split conformal (submitted)", *rel(q0[None]))
        q, s = online_quantiles(vs, vod, vtd, ts, od, td, delay, args.window, None, False, q0)
        slacks.append(s)
        add("rolling, test-only pool (submitted)", *rel(q))
        q, s = online_quantiles(vs, vod, vtd, ts, od, td, delay, args.window, None, True, q0)
        slacks.append(s)
        add("rolling, validation-initialised", *rel(q))
        for g in gammas:
            q, s = online_quantiles(vs, vod, vtd, ts, od, td, delay, args.window, g, True, q0)
            slacks.append(s)
            add(f"ACI (gamma={g:g})", *rel(q))
        # CQR: score max(lo - y, y - hi), calibrated on the validation period
        vlo, vhi, tlo, thi = fit_cqr(D, r["seed"])
        vlo, vhi = vlo[mask], vhi[mask]
        cvs = np.maximum(vlo - vy, vy - vhi)
        cts = np.maximum(tlo - y, y - thi)
        c0 = np.array([quantile_of(cvs[:, h], 1 - ALPHA) for h in range(y.shape[1])])
        add("CQR (static)", np.clip(tlo - c0, 0, None), thi + c0)
        for g in gammas:
            q, s = online_quantiles(cvs, vod, vtd, cts, od, td, delay, args.window, g, True, c0)
            slacks.append(s)
            add(f"CQR + ACI (gamma={g:g})", np.clip(tlo - q, 0, None), thi + q)
        print(f"[conformal] fold {r['fold']} seed {r['seed']} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "conformal_by_run.csv", index=False)
    num = ["PICP", "mean_width", "interval_score", "PICP_in_season", "PICP_off_season", "PICP_worst_region"]
    by_h = res.groupby(["method", "horizon"])[num].mean().reset_index()
    by_h.to_csv(out / "conformal_by_horizon.csv", index=False)
    summ = res.groupby("method", sort=False)[num].mean().reset_index()
    summ["PICP_min_horizon"] = [by_h[by_h.method == m].PICP.min() for m in summ.method]
    summ["PICP_max_horizon"] = [by_h[by_h.method == m].PICP.max() for m in summ.method]
    summ.to_csv(out / "conformal_summary.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "exchangeability_diagnostics.csv", index=False)
    (out / "causality_slack.txt").write_text(
        f"smallest (forecast origin - delay - newest calibration target) over all steps: {min(slacks):.1f} weeks "
        "(>= 0 means no unpublished outcome was used)\n")
    print(summ.round(3).to_string(index=False))
    print(pd.DataFrame(diag).groupby("fold")[["median_score_test_over_val", "ks_statistic", "ks_block_permutation_p",
          "lag1_autocorr_weekly_score", "mean_cross_region_corr"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
