#!/usr/bin/env python3
"""
nowcast.py -- backfill-aware nowcasting front end (Reviewer 3, comment 7).

Two separate problems are handled, because they are different:

  1. REPORTING DELAY: the last d weeks are not yet published.
     A shrunken ridge nowcaster (fitted and tuned on the TRAINING period only) predicts the unreported weeks from
     the data available at the forecast origin; features are then recomputed and passed to the unchanged forecaster.
  2. BACKFILL (revision): the published values of recent weeks are later revised.
     Lag-specific multiplicative revision factors (chain-ladder style) are estimated from historical vintages of the
     training period and applied to the most recent weeks of an as-of series. This needs vintage data
     (columns: date, available_date, region, ili_percent), e.g. hatcn_ensemble.py --data-mode cdc_archive, which
     writes cdc_fluview_ilinet_v5_archive_vintages.csv.

Stand-alone use
  python nowcast.py --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 --output-dir out_nowcast
  python nowcast.py ... --vintage-csv cdc_fluview_ilinet_v5_archive_vintages.csv      # adds the backfill study
  python nowcast.py --self-test                                                        # backfill code check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

_CACHE: Dict[tuple, np.ndarray] = {}


# =============================================================================
# 1. Delay nowcaster
# =============================================================================
def pivot_series(df: pd.DataFrame):
    p = df.pivot_table(index="date", columns="region", values="ili_percent", aggfunc="last", dropna=False).sort_index()
    wk = df.groupby("date").week.first().reindex(p.index).to_numpy(int)
    return p, wk


def _row_features(Y: np.ndarray, c: int, r: int, week_target: int, k: int) -> np.ndarray:
    """Information available when week c is the last published week. Y is (weeks x regions), forward-filled."""
    y = Y[:, r]
    f = [y[c]]
    f += [y[c - j] - y[c - j - 1] for j in range(4)]
    f.append(y[c] - y[max(0, c - 7):c + 1].mean())
    f.append(Y[c].mean())
    f.append(Y[c].mean() - Y[c - 1].mean())
    f.append(y[c + k - 52] - y[c - 52] if c >= 52 else 0.0)          # same step one year earlier (already observed)
    f += [np.sin(2 * np.pi * week_target / 52.18), np.cos(2 * np.pi * week_target / 52.18)]
    return np.asarray(f, float)


class DelayNowcaster:
    """value(c+k) = value(c) + gamma_k * ridge_k(features at c).

    The shrinkage gamma_k in [0, 1] and the ridge penalty are chosen on the LAST 25 % of the training period (fit on
    the first 75 %), then the ridge is refitted on all training weeks. gamma_k = 0 is plain last-value carry-forward,
    so the nowcast falls back to it when the regression does not help inside the training data."""

    ALPHAS = (1.0, 10.0, 100.0)
    GAMMAS = (0.0, 0.25, 0.5, 0.75, 1.0)

    def __init__(self, max_step: int = 3):
        self.max_step = int(max_step)
        self.models: Dict[int, tuple] = {}
        self.gamma: Dict[int, float] = {}

    def fit(self, Y: np.ndarray, weeks: np.ndarray, last_train_index: int):
        for k in range(1, self.max_step + 1):
            X, t, when = [], [], []
            for c in range(8, last_train_index - k + 1):                # target c+k stays inside training
                for r in range(Y.shape[1]):
                    X.append(_row_features(Y, c, r, weeks[c + k], k))
                    t.append(Y[c + k, r] - Y[c, r])
                    when.append(c)
            X, t, when = np.asarray(X), np.asarray(t), np.asarray(when)
            ok = np.isfinite(X).all(1) & np.isfinite(t)
            X, t, when = X[ok], t[ok], when[ok]
            cut = np.quantile(when, 0.75)
            fit_, hold = when + k <= cut, when > cut
            best = (np.mean(t[hold] ** 2), 0.0, self.ALPHAS[-1])
            for a in self.ALPHAS:
                sc = StandardScaler().fit(X[fit_])
                pred = Ridge(alpha=a).fit(sc.transform(X[fit_]), t[fit_]).predict(sc.transform(X[hold]))
                for g in self.GAMMAS[1:]:
                    mse = np.mean((t[hold] - g * pred) ** 2)
                    if mse < best[0]:
                        best = (mse, g, a)
            sc = StandardScaler().fit(X)
            self.models[k] = (sc, Ridge(alpha=best[2]).fit(sc.transform(X), t))
            self.gamma[k] = best[1]
        return self

    def predict(self, Y: np.ndarray, weeks: np.ndarray, c: int, r: int, d: int) -> np.ndarray:
        """Nowcasts of weeks c+1 .. c+d for region r using only rows 0..c of Y."""
        out = np.empty(d)
        for k in range(1, d + 1):
            sc, m = self.models[k]
            x = _row_features(Y, c, r, weeks[c + k], k)[None]
            out[k - 1] = max(0.0, Y[c, r] + self.gamma[k] * m.predict(sc.transform(np.nan_to_num(x)))[0])
        return out


def _asof_features(H, region_df: pd.DataFrame, all_columns: List[str], region: str) -> np.ndarray:
    feats, _ = H.build_features(region_df)
    for col in all_columns:
        if col not in feats.columns:
            feats[col] = 0.0                                              # other regions' indicator columns
    return feats[all_columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)


def nowcast_windows(H, df, all_columns, test, cuts, base_delay: int, extra: int, seq_len: int) -> np.ndarray:
    """Raw (unscaled) test windows when `extra` further weeks are unpublished and are nowcast instead."""
    P, weeks = pivot_series(df)
    dates = P.index
    Y = P.ffill().bfill().to_numpy(float)                               # bfill only affects pre-series gaps
    regions = list(P.columns)
    train_last = int(np.searchsorted(dates.values, np.datetime64(cuts[0]), side="right")) - 1
    nc = DelayNowcaster(max_step=max(3, extra)).fit(Y, weeks, train_last)
    by_region = {r: g.sort_values("date").reset_index(drop=True) for r, g in df.groupby("region")}
    out = np.empty((len(test.y), seq_len, len(all_columns)), np.float32)
    for i, (origin, region) in enumerate(zip(test.origin_dates, test.regions)):
        o = int(np.searchsorted(dates.values, np.datetime64(origin)))
        end, c = o - base_delay, o - base_delay - extra
        r = regions.index(str(region))
        g = by_region[str(region)]
        g = g[g.date <= dates[end]].copy().reset_index(drop=True)
        future = g.date > dates[c]
        g.loc[future, "ili_percent"] = nc.predict(Y, weeks, c, r, extra)[:int(future.sum())]
        for col in H.ENV_COLUMNS:                                        # covariates are held at the last report
            if col in g.columns:
                g.loc[future, col] = g.loc[~future, col].iloc[-1]
        out[i] = _asof_features(H, g, all_columns, str(region))[-seq_len:]
    return out


def nowcast_scaled_windows(H, ctx, extra: int):
    """Hook used by run_input_robustness() of hatcn_ensemble.py."""
    t = ctx["test"]
    key = (str(ctx["cuts"]), extra, ctx["base_delay"], len(t.y), str(t.origin_dates[0]),
           float(np.nansum(ctx["df"].ili_percent)))
    if key not in _CACHE:
        _CACHE[key] = nowcast_windows(H, ctx["df"], ctx["all_columns"], t, ctx["cuts"], ctx["base_delay"], extra,
                                      ctx["seq_len"])
    return ctx["prep"].transform(_CACHE[key][:, :, ctx["ix_final"]]), np.arange(len(t.y))


# =============================================================================
# 2. Backfill (revision) correction
# =============================================================================
def asof_table(v: pd.DataFrame, cutoff) -> pd.Series:
    """Latest value of every (region, date) that had been published at `cutoff`."""
    e = v[v.available_date <= cutoff]
    return e.sort_values("available_date").groupby(["region", "date"]).ili_percent.last()


MAX_FIRST_RELEASE_DAYS = 28


def realtime_cut(v: pd.DataFrame, fraction: float = 0.7) -> pd.Timestamp:
    """Training/test boundary inside the span for which the archive holds first releases."""
    first = v.groupby(["region", "date"]).available_date.min().reset_index()
    real = first[first.available_date - first.date <= pd.Timedelta(days=MAX_FIRST_RELEASE_DAYS)]
    if real.date.nunique() < 60:
        raise ValueError(f"only {real.date.nunique()} weeks have a recorded first release; too few for a backfill study")
    weeks = np.sort(real.date.unique())
    return pd.Timestamp(weeks[int(fraction * (len(weeks) - 1))])


class BackfillCorrector:
    """factor[l] = median over training weeks of (settled value / value l weeks after first availability)."""

    def __init__(self, max_lag: int = 4, settle_weeks: int = 26):
        self.max_lag, self.settle = int(max_lag), int(settle_weeks)
        self.factors = np.ones(self.max_lag + 1)
        self.n = np.zeros(self.max_lag + 1, int)

    def fit(self, v: pd.DataFrame, train_cut):
        known = v[v.available_date <= train_cut]                         # nothing published later is used
        ratios = [[] for _ in range(self.max_lag + 1)]
        for (_, date), g in known.groupby(["region", "date"]):
            if date > train_cut - pd.Timedelta(weeks=self.settle):
                continue
            g = g.sort_values("available_date")
            first, settled = g.available_date.iloc[0], g.ili_percent.iloc[-1]
            if first - date > pd.Timedelta(days=MAX_FIRST_RELEASE_DAYS):
                continue                                                 # first release not recorded in the archive
            for lag in range(self.max_lag + 1):
                s = g[g.available_date <= first + pd.Timedelta(weeks=lag)]
                if len(s) and s.ili_percent.iloc[-1] > 0:
                    ratios[lag].append(settled / s.ili_percent.iloc[-1])
        for lag, x in enumerate(ratios):
            self.n[lag] = len(x)
            if len(x) >= 20:
                self.factors[lag] = float(np.median(x))
        return self

    def correct(self, series: np.ndarray) -> np.ndarray:
        """series = as-of values, oldest first; the last entry is the newest (revision lag 0)."""
        out = np.asarray(series, float).copy()
        for lag in range(min(self.max_lag + 1, len(out))):
            out[-1 - lag] *= self.factors[lag]
        return out


def evaluate_backfill(v: pd.DataFrame, train_cut, max_lag: int = 4) -> pd.DataFrame:
    bc = BackfillCorrector(max_lag).fit(v, train_cut)
    final = v.sort_values("available_date").groupby(["region", "date"]).ili_percent.last()
    origins = sorted(v[v.available_date > train_cut].available_date.dt.normalize().unique())
    err = {lag: [] for lag in range(max_lag + 1)}
    for cutoff in origins:
        s = asof_table(v, cutoff)
        for region, g in s.groupby(level=0):
            vals = g.droplevel(0).sort_index()
            if len(vals) <= max_lag or cutoff - vals.index[-1] > pd.Timedelta(days=MAX_FIRST_RELEASE_DAYS):
                continue                                                 # newest week is not a real-time value
            fixed = bc.correct(vals.to_numpy())
            for lag in range(max_lag + 1):
                d = vals.index[-1 - lag]
                if d <= train_cut:
                    continue
                truth = final.loc[(region, d)]
                err[lag].append((abs(vals.iloc[-1 - lag] - truth), abs(fixed[-1 - lag] - truth)))
    rows = []
    for lag, e in err.items():
        if e:
            e = np.asarray(e)
            rows.append({"revision_lag_weeks": lag, "factor": bc.factors[lag], "n_train_ratios": int(bc.n[lag]),
                         "n_test": len(e), "mae_as_published": e[:, 0].mean(), "mae_backfill_corrected": e[:, 1].mean()})
    return pd.DataFrame(rows)


def simulate_vintages(n_weeks=260, n_regions=3, seed=0, under=(0.85, 0.93, 0.97, 0.99, 1.0)) -> pd.DataFrame:
    """Vintages with a KNOWN downward bias of recent weeks. For checking the code only, never as evidence."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_weeks, freq="W-MON")
    rows = []
    for r in range(n_regions):
        truth = 2 + np.sin(2 * np.pi * np.arange(n_weeks) / 52) + rng.normal(0, .1, n_weeks)
        for t, d in enumerate(dates):
            for lag, f in enumerate(under):
                rows.append((d, d + pd.Timedelta(days=11 + 7 * lag), f"r{r}", truth[t] * f * np.exp(rng.normal(0, .01))))
    return pd.DataFrame(rows, columns=["date", "available_date", "region", "ili_percent"])


# =============================================================================
# 3. Stand-alone study: stale inputs vs delay-matched retraining vs nowcast
# =============================================================================
def delay_study(H, args, out: Path):
    from extra_analyses import build_plan, prepare_fold
    df, features, all_columns, plan = build_plan(args)
    base = args.reporting_delay_weeks
    rows, acc = [], []
    for item in plan:
        D = prepare_fold(args, all_columns, item)
        ix = [all_columns.index(c) for c in D["keep_f"]]

        def fit_models(tr_X, tr_y):
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.linear_model import Ridge as R
            anchor = D["anchor"]
            yd = tr_y - anchor(tr_X)
            ms = {"Ridge": R(alpha=10.0),
                  "Random Forest": RandomForestRegressor(n_estimators=args.rf_trees, max_depth=10, min_samples_leaf=3,
                                                         max_features=.8, random_state=args.seeds_list[0],
                                                         n_jobs=args.cpu_jobs)}
            for m in ms.values():
                m.fit(H.flatten(tr_X), yd)
            return ms

        base_models = fit_models(D["tr"].X, D["tr"].y)

        def predict(m, X):
            return np.clip(m.predict(H.flatten(X)) + D["anchor"](X), 0, None)

        for d in (0, 1, 2, 3):
            if d == 0:
                for name, m in base_models.items():
                    rows.append({"fold": D["label"], "extra_delay": 0, "strategy": "clean", "model": name,
                                 "sse": float(((predict(m, D["te"].X) - D["te"].y) ** 2).sum()),
                                 "n": D["te"].y.size})
                continue
            sp, _, _ = H.make_temporal_samples(features, all_columns, args.seq_len, args.horizon, item["cuts"],
                                               base + d, verbose=False, boundary_embargo=args.boundary_embargo)
            scaled = {k: D["prep"].transform(sp[k].X[:, :, ix]) for k in ("train", "test")}
            ri, ni = H.align_to_reference(D["test"], sp["test"])
            stale = scaled["test"][ni]
            now_raw = nowcast_windows(H, df, all_columns, D["test"], item["cuts"], base, d, args.seq_len)
            now = D["prep"].transform(now_raw[:, :, ix])[ri]
            matched = fit_models(scaled["train"], sp["train"].y)
            y = D["test"].y[ri]
            for name in base_models:
                for strat, p in (("stale inputs (as submitted)", predict(base_models[name], stale)),
                                 ("delay-matched retraining", predict(matched[name], stale)),
                                 ("nowcast + original model", predict(base_models[name], now))):
                    rows.append({"fold": D["label"], "extra_delay": d, "strategy": strat, "model": name,
                                 "sse": float(((p - y) ** 2).sum()), "n": y.size})
            # nowcast accuracy against carrying the last published value forward
            j = D["keep_f"].index("ili_current")
            truth = D["test"].X[ri, -1, j]
            acc.append({"fold": D["label"], "extra_delay": d,
                        "mae_last_value": float(np.nanmean(np.abs(sp["test"].X[ni, -1, ix[j]] - truth))),
                        "mae_nowcast": float(np.nanmean(np.abs(now_raw[ri, -1, ix[j]] - truth)))})
        print(f"[nowcast] fold {D['label']} done")
    r = pd.DataFrame(rows)
    r.to_csv(out / "nowcast_by_fold.csv", index=False)
    g = r.groupby(["model", "extra_delay", "strategy"])[["sse", "n"]].sum()
    g["rmse"] = np.sqrt(g.sse / g.n)
    s = g.reset_index()[["model", "extra_delay", "strategy", "rmse"]]
    clean = s[s.strategy == "clean"].set_index("model").rmse
    s["change_vs_clean_pct"] = 100 * (s.rmse / s.model.map(clean) - 1)
    s.to_csv(out / "nowcast_summary.csv", index=False)
    a = pd.DataFrame(acc).groupby("extra_delay")[["mae_last_value", "mae_nowcast"]].mean().reset_index()
    a.to_csv(out / "nowcast_accuracy.csv", index=False)
    print(s.round(3).to_string(index=False))
    print(a.round(3).to_string(index=False))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if "--self-test" in sys.argv:
        t = evaluate_backfill(simulate_vintages(), pd.Timestamp("2021-06-01"))
        print(t.round(4).to_string(index=False))
        injected = np.array([0.85, 0.93, 0.97])
        assert np.allclose(t.factor[:3] * injected, 1.0, atol=0.005), "injected revision factors not recovered"
        assert (t.mae_backfill_corrected[:3] < t.mae_as_published[:3]).all(), "correction does not reduce error"
        print("backfill self-test passed (simulated vintages; software check only)")
        return
    import hatcn_ensemble as H
    p = H.build_parser()
    p.set_defaults(output_dir="out_nowcast")
    p.add_argument("--vintage-csv", default=None)
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    delay_study(H, args, out)
    if args.vintage_csv:
        v = pd.read_csv(args.vintage_csv, parse_dates=["date", "available_date"])
        cut = realtime_cut(v)
        t = evaluate_backfill(v, cut)
        t.to_csv(out / "backfill_summary.csv", index=False)
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
