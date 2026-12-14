#!/usr/bin/env python3
"""
backfill_study.py -- does correcting for later data revisions help? (Reviewer 3, comment 7)

1. Downloads REAL as-published CDC ILINet vintages (backfill_vintages.py: Delphi fluview issues/lag), or reads
   --vintage-csv (columns date, available_date, region, ili_percent).
2. Checks the coverage. If fewer than --min-weeks weeks have a recorded first release the study is NOT run and
   backfill_status.json says why (exit code 3): no number is produced from a too-short archive.
3. Learns lag-specific revision factors on the earlier 70 % of the archive and scores them on the rest
   (accuracy of the published values themselves; nowcast.evaluate_backfill).
4. Forecast-level study (new): a ridge forecaster (16-week look-back, 1-4 weeks ahead) is trained on data published
   before the training cut and run at every later origin on the values AS PUBLISHED at that origin; it is scored
   against the settled values, with and without the backfill correction, and against a revised-input oracle.

  python backfill_study.py --output-dir results/us/backfill
  python backfill_study.py --vintage-csv my_vintages.csv --output-dir results/us/backfill
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nowcast as N  # noqa: E402


def coverage_table(v: pd.DataFrame) -> pd.DataFrame:
    first = v.groupby(["region", "date"]).available_date.min().reset_index()
    first["first_release_days"] = (first.available_date - first.date).dt.days
    real = first[first.first_release_days <= N.MAX_FIRST_RELEASE_DAYS]
    return pd.DataFrame([{
        "records": len(v), "regions": v.region.nunique(), "reference_weeks": v.date.nunique(),
        "weeks_with_recorded_first_release": real.date.nunique(),
        "first_such_week": real.date.min(), "last_such_week": real.date.max(),
        "median_first_release_days": real.first_release_days.median(),
        "median_versions_per_week": v.groupby(["region", "date"]).size().median()}])


# ------------------------------------------------------------------------------------------------------------
# forecast-level study on as-published inputs
# ------------------------------------------------------------------------------------------------------------
def _windows(series: np.ndarray, L: int, H: int):
    X, Y = [], []
    for t in range(L - 1, len(series) - H):
        x = series[t - L + 1:t + 1]
        y = series[t + 1:t + H + 1]
        if np.isfinite(x).all() and np.isfinite(y).all():
            X.append(x)
            Y.append(y)
    return np.asarray(X), np.asarray(Y)


def _features(x):
    last = x[..., -1:]
    return np.concatenate([last, x - last], axis=-1)


def forecast_study(v: pd.DataFrame, train_cut, L=16, H=4, alpha=1.0, max_lag=4) -> pd.DataFrame:
    from sklearn.linear_model import Ridge
    bc = N.BackfillCorrector(max_lag).fit(v, train_cut)
    final = v.sort_values("available_date").groupby(["region", "date"]).ili_percent.last()
    known = N.asof_table(v, train_cut)
    models = {}
    for region, g in known.groupby(level=0):
        s = g.droplevel(0).sort_index()
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="7D"))
        X, Y = _windows(s.to_numpy(float), L, H)
        if len(X) < 60:
            continue
        m = Ridge(alpha=alpha).fit(_features(X), Y - X[:, -1:])
        models[region] = m
    origins = sorted(v[v.available_date > train_cut].available_date.dt.normalize().unique())
    rows = []
    for cutoff in origins:
        s_all = N.asof_table(v, cutoff)
        for region, m in models.items():
            if region not in s_all.index.get_level_values(0):
                continue
            vals = s_all.loc[region].sort_index()
            if len(vals) < L or cutoff - vals.index[-1] > pd.Timedelta(days=N.MAX_FIRST_RELEASE_DAYS):
                continue
            t0 = vals.index[-1]
            idx = pd.date_range(t0 - pd.Timedelta(weeks=L - 1), t0, freq="7D")
            pub = vals.reindex(idx)
            if pub.isna().any():
                continue
            tgt = [t0 + pd.Timedelta(weeks=h) for h in range(1, H + 1)]
            if not all((region, d) in final.index for d in tgt):
                continue
            truth = np.array([final.loc[(region, d)] for d in tgt])
            if tgt[0] <= train_cut:
                continue
            fin_in = np.array([final.loc[(region, d)] if (region, d) in final.index else np.nan for d in idx])
            variants = {"as_published": pub.to_numpy(float),
                        "backfill_corrected": bc.correct(pub.to_numpy(float)),
                        "settled_inputs_oracle": fin_in}
            for name, x in variants.items():
                if not np.isfinite(x).all():
                    continue
                pred = np.clip(m.predict(_features(x[None, :]))[0] + x[-1], 0, None)
                rows.append({"origin": t0, "region": region, "input": name,
                             **{f"se_h{h + 1}": float((pred[h] - truth[h]) ** 2) for h in range(H)}})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    ok = d.groupby(["origin", "region"]).input.transform("nunique") == 3        # identical windows for all variants
    d = d[ok]
    se_cols = [c for c in d.columns if c.startswith("se_h")]
    out = d.groupby("input")[se_cols].mean().pipe(np.sqrt).rename(columns=lambda c: c.replace("se_", "rmse_"))
    out["rmse_all_horizons"] = np.sqrt(d.groupby("input")[se_cols].mean().mean(axis=1))
    out["n_windows"] = d.groupby("input").size()
    ref = out.loc["as_published", "rmse_all_horizons"]
    out["rmse_change_vs_as_published_pct"] = 100 * (out.rmse_all_horizons / ref - 1)
    # block bootstrap over origin weeks for the correction effect
    per = d.assign(mse=d[se_cols].mean(axis=1)).pivot_table(index="origin", columns="input", values="mse", aggfunc="mean")
    rng = np.random.default_rng(1)
    diffs = []
    n = len(per)
    for _ in range(1000):
        starts = rng.integers(0, max(n - 7, 1), size=int(np.ceil(n / 8)))
        ix = np.concatenate([np.arange(s, min(s + 8, n)) for s in starts])[:n]
        b = per.iloc[ix]
        diffs.append(np.sqrt(b.backfill_corrected.mean()) - np.sqrt(b.as_published.mean()))
    out["correction_effect_ci_low"] = np.nan
    out["correction_effect_ci_high"] = np.nan
    out.loc["backfill_corrected", "correction_effect_ci_low"] = float(np.quantile(diffs, .025))
    out.loc["backfill_corrected", "correction_effect_ci_high"] = float(np.quantile(diffs, .975))
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vintage-csv", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--regions", default=",".join(f"hhs{i}" for i in range(1, 11)))
    ap.add_argument("--start-epiweek", type=int, default=201001)
    ap.add_argument("--min-weeks", type=int, default=150, help="minimum weeks with a recorded first release")
    ap.add_argument("--max-lag", type=int, default=5)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--base-url", default=None)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    status = {"source": None, "strategies_tried": []}
    v = None
    if args.vintage_csv:
        v = pd.read_csv(args.vintage_csv, parse_dates=["date", "available_date"])
        status["source"] = f"file {args.vintage_csv}"
    else:
        import backfill_vintages as BV
        try:                                                           # strategy 1: legacy fluview issues / lag
            f = BV.Fetcher(bases=[args.base_url] if args.base_url else BV.BASES, api_key=args.api_key)
            v = BV.load_vintages(args.regions.split(","), args.start_epiweek, None, args.max_lag, fetcher=f)
            status["strategies_tried"].append({"name": "fluview issues/lag", "records": len(v),
                                               "requests": f.n_requests})
            status["source"] = "Delphi fluview (lag 0..%d + current issue)" % args.max_lag
        except Exception as exc:
            status["strategies_tried"].append({"name": "fluview issues/lag", "error": str(exc)[:300]})
        if v is None or coverage_table(v).weeks_with_recorded_first_release.iloc[0] < args.min_weeks:
            try:                                                       # strategy 2: V5 archive (short history)
                import hatcn_ensemble as H
                v2 = H.CDCILINetLoader().load_archive(args.regions.split(","), args.start_epiweek)
                status["strategies_tried"].append({"name": "V5 archive", "records": len(v2)})
                if v is None or len(v2) > len(v):
                    v, status["source"] = v2, "Delphi V5 archive"
            except Exception as exc:
                status["strategies_tried"].append({"name": "V5 archive", "error": str(exc)[:300]})
    if v is None:
        status["result"] = "NOT RUN: no vintage data could be downloaded"
        (out / "backfill_status.json").write_text(json.dumps(status, indent=1))
        print(json.dumps(status, indent=1))
        sys.exit(3)
    v.to_csv(out / "vintages_raw.csv", index=False)
    cov = coverage_table(v)
    cov.to_csv(out / "vintage_coverage.csv", index=False)
    print(cov.T.to_string(header=False))
    status["coverage"] = json.loads(cov.iloc[0].astype(str).to_json())
    if int(cov.weeks_with_recorded_first_release.iloc[0]) < args.min_weeks:
        status["result"] = (f"NOT RUN: only {int(cov.weeks_with_recorded_first_release.iloc[0])} weeks have a recorded "
                            f"first release (< {args.min_weeks}); no backfill number is reported")
        (out / "backfill_status.json").write_text(json.dumps(status, indent=1))
        print(status["result"])
        sys.exit(3)
    cut = N.realtime_cut(v)
    t = N.evaluate_backfill(v, cut)
    t["train_cut"] = cut.date()
    t.to_csv(out / "backfill_summary.csv", index=False)
    print(t.round(4).to_string(index=False))
    fs = forecast_study(v, cut)
    if len(fs):
        fs.to_csv(out / "backfill_forecast_study.csv", index=False)
        print(fs.round(4).to_string(index=False))
    status["result"] = "RUN"
    status["train_cut"] = str(cut.date())
    (out / "backfill_status.json").write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
