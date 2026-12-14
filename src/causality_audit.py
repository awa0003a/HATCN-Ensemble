#!/usr/bin/env python3
"""
causality_audit.py -- real-data leakage audit (Reviewer 2, comment 2).

For every rolling fold it checks, on the data actually used:
  A  TRUNCATION   the raw series is cut at the last week published at the forecast origin, all features are
                  recomputed from scratch and compared with the pipeline's input window.
  B  CORRUPTION   every observation published after that week is replaced by random noise; the window must not move.
  C  FIT-ON-TRAIN every observation after the training cut is corrupted; training windows, retained features,
                  imputer medians and scaler constants must be unchanged.
  D  BOUNDARY     latest validation target vs. latest week published at the first test origin (v13.2 and v14).
  E  POSITIVE CONTROL  a deliberately centred (leaky) feature is added; the audit MUST flag it.
It also writes the appendix table the reviewer asked for (one fold, one origin, feature by feature).

  python causality_audit.py --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 --output-dir out_audit
Exit status is non-zero if any check fails.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402

TOL = 1e-6


def max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference; a NaN on one side only counts as infinite."""
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        return float("inf")
    return float(np.max(np.abs(np.where(na, 0, a) - np.where(nb, 0, b)))) if a.size else 0.0


def window(features: pd.DataFrame, columns, region, end_date, seq_len):
    g = features[(features.region == region) & (features.date <= end_date)].sort_values("date").tail(seq_len)
    return g[columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)


def add_leaky_column(df, features):
    """Positive control: centred 5-week mean (uses t+1 and t+2)."""
    lk = df.sort_values(["region", "date"]).copy()
    lk["leaky_centred_mean_5"] = lk.groupby("region").ili_percent.transform(
        lambda s: s.rolling(5, center=True, min_periods=1).mean())
    return features.merge(lk[["region", "date", "leaky_centred_mean_5"]], on=["region", "date"], how="left")


def main():
    p = H.build_parser()
    p.set_defaults(output_dir="out_audit")
    p.add_argument("--audit-origins", type=int, default=15, help="random origins per fold and split")
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = H.load_dataset(args)
    features, cols = H.build_features(df)
    delay = args.reporting_delay_weeks
    if args.eval_mode == "rolling":
        folds = H.rolling_fold_cuts(features, args.rolling_starts, args.rolling_val_years, args.seq_len, args.horizon,
                                    args.min_train_weeks, args.min_test_weeks)
    else:
        folds = [{"label": "single", "cuts": H.fraction_cuts(features, args.train_fraction, args.validation_fraction,
                                                             args.seq_len, args.horizon)}]
    rng = np.random.default_rng(0)
    rows, appendix, failed = [], None, False

    for fold in folds:
        cuts = fold["cuts"]
        sp, _, _ = H.make_temporal_samples(features, cols, args.seq_len, args.horizon, cuts, delay,
                                           verbose=False, boundary_embargo=args.boundary_embargo)
        worst = {"A_truncation": 0.0, "B_future_corruption": 0.0, "E_positive_control": 0.0}
        n_checked = 0
        for split, s in sp.items():
            origins = np.unique(s.origin_dates)
            pick = rng.choice(origins, min(args.audit_origins, len(origins)), replace=False)
            for origin in pick:
                origin = pd.Timestamp(origin)
                last_published = origin - pd.Timedelta(weeks=delay)
                trunc, _ = H.build_features(df[df.date <= last_published].copy())
                bad = df.copy()
                bad[[c for c in H.ENV_COLUMNS if c in bad.columns]] = bad[
                    [c for c in H.ENV_COLUMNS if c in bad.columns]].astype(float)
                m = bad.date > last_published
                bad.loc[m, "ili_percent"] = rng.uniform(0, 50, int(m.sum()))
                for c in H.ENV_COLUMNS:
                    if c in bad.columns:
                        bad.loc[m, c] = rng.uniform(0, 50, int(m.sum()))
                corrupt, _ = H.build_features(bad)
                for c in cols:                                  # a truncated panel can lack a region indicator
                    if c not in trunc.columns:
                        trunc[c] = 0.0
                sel = np.flatnonzero(s.origin_dates == np.datetime64(origin))
                for i in sel:
                    region = str(s.regions[i])
                    pipe = s.X[i]
                    wa = window(trunc, cols, region, last_published, args.seq_len)
                    wb = window(corrupt, cols, region, last_published, args.seq_len)
                    worst["A_truncation"] = max(worst["A_truncation"], max_diff(pipe, wa))
                    worst["B_future_corruption"] = max(worst["B_future_corruption"], max_diff(pipe, wb))
                    n_checked += 1
                    if appendix is None and split == "test":
                        appendix = pd.DataFrame({"feature": cols, "pipeline": pipe[-1], "recomputed_truncated": wa[-1]})
                        appendix["abs_difference"] = np.abs(appendix.pipeline - appendix.recomputed_truncated)
                        appendix.attrs = {"fold": fold["label"], "region": region, "origin": str(origin.date()),
                                          "last_published": str(last_published.date())}
                # positive control on the same origin
                full_lk = add_leaky_column(df, features)
                trunc_lk = add_leaky_column(df[df.date <= last_published], trunc)
                r0 = str(s.regions[sel[0]])
                worst["E_positive_control"] = max(worst["E_positive_control"], max_diff(
                    window(full_lk, ["leaky_centred_mean_5"], r0, last_published, args.seq_len),
                    window(trunc_lk, ["leaky_centred_mean_5"], r0, last_published, args.seq_len)))

        # C: corrupt everything after the training cut
        bad = df.copy()
        m = bad.date > cuts[0]
        bad.loc[m, "ili_percent"] = rng.uniform(0, 50, int(m.sum()))
        cf, _ = H.build_features(bad)
        sp_bad, _, _ = H.make_temporal_samples(cf, cols, args.seq_len, args.horizon, cuts, delay, verbose=False,
                                               boundary_embargo=args.boundary_embargo)
        keep_a = H.select_feature_columns_train_only(sp["train"].X, cols, args.min_feature_nonmissing)
        keep_b = H.select_feature_columns_train_only(sp_bad["train"].X, cols, args.min_feature_nonmissing)
        pa, pb = H.InputPreprocessor(), H.InputPreprocessor()
        pa.fit(sp["train"].X)
        pb.fit(sp_bad["train"].X)
        c_diff = max(max_diff(sp["train"].X, sp_bad["train"].X), max_diff(sp["train"].y, sp_bad["train"].y),
                     max_diff(pa.imputer.statistics_, pb.imputer.statistics_),
                     max_diff(pa.scaler.center_, pb.scaler.center_), max_diff(pa.scaler.scale_, pb.scaler.scale_),
                     0.0 if keep_a == keep_b else float("inf"))

        # D: boundary between validation and test
        gaps = {}
        for tag, emb in (("v13.2", False), ("v14", True)):
            s2, _, _ = H.make_temporal_samples(features, cols, args.seq_len, args.horizon, cuts, delay, verbose=False,
                                               boundary_embargo=emb)
            published = pd.Timestamp(s2["test"].origin_dates.min()) - pd.Timedelta(weeks=delay)
            last_val = pd.Timestamp(s2["validation"].target_dates.max())
            late = (pd.to_datetime(s2["validation"].target_dates.ravel()) > published).sum()
            gaps[tag] = (max(0, (last_val - published).days // 7), int(late))

        ok = (worst["A_truncation"] <= TOL and worst["B_future_corruption"] <= TOL and c_diff <= TOL
              and worst["E_positive_control"] > TOL and (not args.boundary_embargo or gaps["v14"][1] == 0))
        failed |= not ok
        rows.append({"fold": fold["label"], "windows_checked": n_checked,
                     "A_truncation_max_diff": worst["A_truncation"],
                     "B_future_corruption_max_diff": worst["B_future_corruption"], "C_train_fit_max_diff": c_diff,
                     "D_v132_unpublished_val_weeks": gaps["v13.2"][0], "D_v132_unpublished_val_targets": gaps["v13.2"][1],
                     "D_v14_unpublished_val_targets": gaps["v14"][1],
                     "E_leaky_control_max_diff": worst["E_positive_control"], "passed": ok})
        print(f"fold {fold['label']}: " + ("PASS" if ok else "FAIL"))

    res = pd.DataFrame(rows)
    res.to_csv(out / "causality_audit_summary.csv", index=False)
    appendix.to_csv(out / "causality_audit_appendix_one_origin.csv", index=False)
    (out / "causality_audit_appendix_info.txt").write_text(
        ", ".join(f"{k}={v}" for k, v in appendix.attrs.items()))
    print(res.to_string(index=False))
    if failed:
        raise SystemExit("CAUSALITY AUDIT FAILED")


if __name__ == "__main__":
    main()
