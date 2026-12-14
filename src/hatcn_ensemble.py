#!/usr/bin/env python3
"""
HATCN-Ensemble v14.0 (revision) -- rolling-origin, validation-selected, horizon-aware ILI forecasting pipeline

WHY v13 (all changes are driven by the v12 results and by the reviewer comments)
  v12 showed (i) the single test window is essentially ONE epidemic (85% of squared error in 2025-26), so models that
  are 0.2-3% apart cannot be ranked; (ii) a Ridge on 9 lag features beat the "full" feature set; (iii) ElasticNet,
  the best single model, was never offered to the fusion layer; (iv) the ensemble wins at 1-2 weeks but loses to the
  linear models at 3-4 weeks; (v) the extra-delay stress test was an imputation artifact; (vi) the single-model
  bootstrap CIs were uninformative (0.4-1.6 around 1.03); (vii) all-pairs DM+Holm (105 tests) wiped out every effect.

CHANGES
  1. Rolling-origin evaluation by season (--eval-mode rolling, default). Each fold = one test year Oct-Sep, trained
     on earlier data, with the preceding --rolling-val-years used ONLY for validation/fusion/conformal calibration.
     Fold + pooled metrics, per-fold ranks, season-phase (in-season vs off-season) metrics are reported.
     --eval-mode single reproduces the v12 single-split protocol.
  2. Feature group is CHOSEN ON VALIDATION (Ridge, train-only fit) -- not on test. "Ridge (lags only)" is always a
     named baseline. ElasticNet and Ridge(lags only) are candidate fusion experts.
  3. Horizon-aware fusion: per-horizon simplex weights (as v12) AND per-horizon configuration selection by blocked-CV
     (--fusion-select per_horizon, default). Rows reported: HATCN-Ensemble, HATCN-Ensemble (no GB),
     HATCN-Ensemble (single config). A parsimony rule (--fusion-tie-tol) breaks near-ties toward fewer experts.
  4. Inference: only PAIRED statistics are used to compare models (paired block bootstrap of the RMSE difference and
     Diebold-Mariano), with Holm correction over the pre-specified family "ensemble vs each baseline" only.
     Single-model RMSE bootstrap CIs are still written but labelled descriptive and are not plotted as a comparison.
  5. Stress tests are rebuilt at the observation level: (a) random missing weekly reports with last-observation-
     carried-forward filling, (b) EXTRA reporting delay by re-windowing the inputs (operational delay, no imputation
     artefact), (c) recent-level uplift. Every model sees identical perturbed inputs.
  6. Reproducibility: the CDC snapshot is cached (--cache-csv) and always saved; --drop-last-weeks can exclude the
     provisional latest weeks; --end-epiweek pins the window.
  7. Figure fixes (title/legend overlap, distinct colours, zoomed axes, 95% CIs instead of SD, no NaN error bars).
  8. NEW ARCHITECTURE EXPERT "HATCN-R" (neural residual on a linear skeleton), added to HATCN-Ensemble:
       * skeleton = the linear model (ElasticNet / Ridge / Ridge-lags) with the lowest VALIDATION RMSE;
       * the HATCN trunk (3 dilated causal conv branches + relative-bias attention, receptive fields 2/5/17 weeks)
         learns only a correction to the skeleton; its output layer starts at ~0;
       * the correction is trained on blocked OUT-OF-FOLD skeleton predictions (honest residuals), with MSE loss
         (Huber under-weights epidemic peaks, which v12 models under-predicted);
       * fusion configurations E10-E17 contain HATCN-R; the configuration is still chosen per horizon by blocked CV
         on validation. If HATCN-R does not help on validation, the selection rule simply does not pick it.
     --skip-residual removes it (gives the v12-style ensemble plus the new linear experts).
  9. SHRINKAGE FUSION (v13.1): every candidate expert set is also fitted with shrinkage toward the expert that is
     best on the training part of validation: W = (1-lam) W_simplex + lam e_anchor, lam in --fusion-shrink-grid
     (default 0, .25, .5, .75). lam is chosen per horizon by the same blocked CV as the expert set, so it can only
     be selected on validation evidence. lam=0 reproduces v13.0. Expect a stabler ensemble, not a guaranteed win.
 10. TUNED TREE FAMILIES (v13.2): "Random Forest (tuned)" and "Extra Trees (tuned)" are tuned on the validation period
     (grid: max_depth x min_samples_leaf x max_features, same budget for both). They are baselines in their own right
     and experts in new fusion configurations E16-E18. The ensemble is still chosen on validation only.

CHANGES IN v14.0 (second revision; each can be switched off to reproduce the submitted v13.2 numbers)
  a. BOUNDARY EMBARGO: validation targets that are not yet reported at the first test origin (the last
     `reporting delay` weeks before the test season) are removed from validation.   --no-boundary-embargo
  b. Graph baseline now shuffles mini-batches and scales its target like every other neural model.
     --legacy-graph-training
  c. Validation and test predictions of every model are saved per run (predictions.npz) so that conformal,
     fusion and significance analyses need no retraining.
  d. Extra delay stress rows with a nowcasting front end (nowcast.py).            --no-nowcast
  e. New ablation variants of HATCN-AF: no dilation, single scale, no feature gate (see ablation_study.py).
  f. --min-train-weeks / --min-test-weeks for short external benchmarks; --refit-full-train (optional).

Scientific limits (keep in the paper)
  * synthetic = software check only. real_cdc = current revised Delphi V5 snapshot, NOT an as-of-vintage backtest.
    The latest weeks of a snapshot are provisional and may still be revised.
  * The persistence "FluSight-style" model is a last-observation proxy, not an official FluSight forecast. v13 does
    not contain an official FluSight comparator, ARIMA or Prophet.
  * The code cannot guarantee that the ensemble (or HATCN-R) beats any baseline; report what is measured, with
    the rolling-origin pooled results and the paired tests as the deciding evidence. Decide protocol choices
    on validation numbers only (test numbers are diagnostics).

Examples
  python hatcn_ensemble.py --data-mode real_cdc --seeds 42,43,44,45,46 --cache-csv cdc_snapshot.csv
  python hatcn_ensemble.py --data-mode real_cdc --eval-mode single --seeds 42           # v12-style single split
  python hatcn_ensemble.py --data-mode synthetic --seeds 42 --skip-deep --skip-graph-baseline   # software smoke test
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import RobustScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow.keras import Input, Model, layers, regularizers
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except Exception:  # pragma: no cover
    tf = None
    layers = None
    TF_AVAILABLE = False

SEED = 42
VERSION = "14.0"
ENV_COLUMNS = ["temperature", "humidity", "vaccination_coverage", "mobility_index", "school_in_session"]
ABLATION_ONLY = {"HATCN-AF (no linear highway)", "HATCN-AF (no attention)"}
ENSEMBLE_NAMES = ("HATCN-Ensemble", "HATCN-Ensemble (no GB)", "HATCN-Ensemble (single config)")
KEY_MODELS = ["HATCN-Ensemble", "HATCN-Ensemble (no GB)", "Random Forest (tuned)", "Extra Trees (tuned)",
              "ElasticNet", "Ridge (lags only)", "Ridge",
              "Gradient Boosting", "Random Forest", "LSTM", "HATCN-AF", "HATCN-R", "DualTopology-STGCN (adapted)"]
RIDGE_LAGS = "Ridge (lags only)"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if TF_AVAILABLE:
        tf.keras.utils.set_random_seed(seed)


# =============================================================================
# MMWR / ISO calendar helpers
# =============================================================================
def _mmwr_year_start(year: int) -> pd.Timestamp:
    jan4 = pd.Timestamp(year=int(year), month=1, day=4)
    return jan4 - pd.Timedelta(days=(jan4.weekday() + 1) % 7)


def mmwr_weeks_in_year(year: int) -> int:
    return (_mmwr_year_start(int(year) + 1) - _mmwr_year_start(int(year))).days // 7


def mmwr_epiweek_to_monday(year: int, week: int) -> pd.Timestamp:
    year, week = int(year), int(week)
    n_weeks = mmwr_weeks_in_year(year)
    if week < 1 or week > n_weeks:
        raise ValueError(f"Invalid CDC MMWR week {year}-W{week:02d}; MMWR year {year} has {n_weeks} weeks.")
    return _mmwr_year_start(year) + pd.Timedelta(weeks=week - 1) + pd.Timedelta(days=1)


def date_to_mmwr_epiweek(date_value) -> Tuple[int, int]:
    d = pd.Timestamp(date_value).normalize()
    sunday = d - pd.Timedelta(days=(d.weekday() + 1) % 7)
    year = int(sunday.year)
    if sunday < _mmwr_year_start(year):
        year -= 1
    elif sunday >= _mmwr_year_start(year + 1):
        year += 1
    week = int((sunday - _mmwr_year_start(year)).days // 7 + 1)
    if week > mmwr_weeks_in_year(year):
        raise ValueError(f"Could not map date {d.date()} to a valid MMWR week.")
    return year, week


def epiweek_to_date(year: int, week: int) -> pd.Timestamp:
    return pd.Timestamp.fromisocalendar(int(year), int(week), 1)


# =============================================================================
# 1. DATA LOADERS
# =============================================================================
class CDCILINetLoader:
    """CDC ILINet through Delphi Epidata V5 (current API)."""
    BASE = "https://delphi.cmu.edu/epidata/v5"
    COLUMNS = "signal,report_time,geo_type,geo_value,fill_method,reference_time,value"

    @staticmethod
    def _region_spec(region: str) -> Tuple[str, str]:
        r = str(region).strip().lower()
        if r in {"nat", "us", "nation"}:
            return "nation", "us"
        m = re.fullmatch(r"hhs0?(\d{1,2})", r)
        if m:
            return "hhs", str(int(m.group(1)))
        m = re.fullmatch(r"cen0?(\d{1,2})", r)
        if m:
            return "census_division", str(int(m.group(1)))
        if re.fullmatch(r"[a-z]{2}", r) or r in {"nyc", "ny_minus_nyc"}:
            return "state", r
        raise ValueError(f"Unsupported CDC region code: {region!r}. Use nat, hhs1-hhs10, cen1-cen9.")

    @staticmethod
    def _canonical_region(geo_type: str, geo_value: Any) -> str:
        v = str(geo_value).strip().lower()
        if geo_type == "nation":
            return "nat" if v in {"us", "usa", "nat", "nation"} else v
        if geo_type == "hhs":
            return f"hhs{int(v)}" if v.isdigit() else (v if v.startswith("hhs") else f"hhs{v}")
        if geo_type == "census_division":
            return f"cen{int(v)}" if v.isdigit() else v
        return v

    @staticmethod
    def _read_csv_response(payload: bytes, endpoint: str) -> pd.DataFrame:
        text = payload.decode("utf-8-sig", errors="replace").strip()
        if not text:
            raise RuntimeError(f"Delphi V5 {endpoint} endpoint returned an empty response.")
        try:
            frame = pd.read_csv(io.StringIO(text))
        except Exception as exc:
            raise RuntimeError(f"Could not parse Delphi V5 {endpoint} CSV: {text[:500]!r}") from exc
        if frame.empty:
            raise RuntimeError(f"Delphi V5 {endpoint} returned no rows. Response: {text[:300]!r}")
        return frame

    def _fetch(self, endpoint: str, params: Dict[str, Any], timeout: int = 90) -> pd.DataFrame:
        import urllib.parse
        import urllib.request
        query = urllib.parse.urlencode({k: str(v) for k, v in params.items() if v is not None})
        url = f"{self.BASE}/{endpoint}/?{query}"
        headers = {"User-Agent": f"HATCN-ILI-Research/{VERSION}", "Accept": "text/csv"}
        token = os.environ.get("DELPHI_EPIDATA_TOKEN") or os.environ.get("DELPHI_EPIDATA_KEY")
        if token:
            headers["token"] = token
        req = urllib.request.Request(url, headers=headers)
        last_error = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return self._read_csv_response(resp.read(), endpoint)
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Delphi V5 {endpoint} request failed after 3 attempts: {last_error}")

    @staticmethod
    def _date_bounds(start_epiweek: int, end_epiweek: Optional[int]):
        start_monday = mmwr_epiweek_to_monday(int(start_epiweek) // 100, int(start_epiweek) % 100)
        if end_epiweek is None:
            return start_monday, None
        return start_monday, mmwr_epiweek_to_monday(int(end_epiweek) // 100, int(end_epiweek) % 100)

    def _requested_groups(self, regions: List[str]) -> Dict[str, set]:
        groups: Dict[str, set] = {}
        for region in regions:
            geo_type, geo_value = self._region_spec(region)
            if geo_type == "state":
                raise ValueError("wILI is not published at state level. Use nat, hhs1-hhs10, or cen1-cen9.")
            groups.setdefault(geo_type, set()).add(geo_value)
        return groups

    def _normalise_rows(self, frame, geo_type, requested_values, start_epiweek, end_epiweek, archive=False):
        required = {"geo_value", "reference_time", "value"}
        if not required.issubset(frame.columns):
            raise RuntimeError(f"Unexpected V5 schema. Missing {sorted(required - set(frame.columns))}; "
                               f"columns={list(frame.columns)}")
        x = frame.copy()
        x["geo_value"] = x["geo_value"].astype(str).str.strip().str.lower()
        x["region"] = [self._canonical_region(geo_type, v) for v in x.geo_value]
        wanted = {self._canonical_region(geo_type, v) for v in requested_values}
        x = x[x.region.isin(wanted)].copy()
        x["reference_time"] = pd.to_datetime(x.reference_time, errors="coerce")
        x["date"] = x.reference_time - pd.Timedelta(days=5)
        x["ili_percent"] = pd.to_numeric(x.value, errors="coerce")
        x = x.dropna(subset=["date", "ili_percent"])
        lo, hi = self._date_bounds(start_epiweek, end_epiweek)
        x = x[x.date >= lo]
        if hi is not None:
            x = x[x.date <= hi]
        if archive:
            if "report_time" not in x:
                raise RuntimeError("V5 archive response lacks report_time.")
            x["available_date"] = pd.to_datetime(x.report_time, errors="coerce", utc=True).dt.tz_convert(None)
            x = x.dropna(subset=["available_date"])
            x["week_system"] = "MMWR"
            x["data_source"] = "CDC_ILINet_V5_archive"
            x = x[["date", "available_date", "region", "ili_percent", "week_system", "data_source"]]
            x = x.drop_duplicates(["date", "available_date", "region"], keep="last")
        else:
            x["week_system"] = "MMWR"
            x["data_source"] = "CDC_ILINet_V5_snapshot"
            x = x[["date", "region", "ili_percent", "week_system", "data_source"]]
            x = x.drop_duplicates(["date", "region"], keep="last")
        return x.sort_values(["region", "date"] + (["available_date"] if archive else [])).reset_index(drop=True)

    def load(self, regions, start_epiweek, end_epiweek=None, snapshot_date=None, strict_regions=True):
        groups = self._requested_groups(regions)
        pieces = []
        for geo_type, values in groups.items():
            params = {"source": "fluview_ilinet", "signal": "wili", "geo_type": geo_type,
                      "fill_method": "source", "columns": self.COLUMNS, "format": "csv", "limit": -1,
                      "snapshot_date": snapshot_date}
            frame = self._fetch("snapshot", params)
            part = self._normalise_rows(frame, geo_type, values, start_epiweek, end_epiweek, archive=False)
            if not part.empty:
                pieces.append(part)
        if not pieces:
            raise RuntimeError("CDC V5 snapshot returned no requested regions in the selected date range.")
        out = pd.concat(pieces, ignore_index=True).sort_values(["region", "date"]).reset_index(drop=True)
        requested = {self._canonical_region(*self._region_spec(r)) for r in regions}
        missing = sorted(requested - set(out.region.unique()))
        if missing and strict_regions:
            raise RuntimeError(f"CDC V5 snapshot missing region(s): {missing}.")
        print(f"Loaded {len(out):,} CDC V5 wILI records from {out.region.nunique()} region(s): "
              f"{sorted(out.region.unique())}")
        print("CDC V5 snapshot: latest available/revised data, NOT historical as-of vintages.")
        return out

    def load_archive(self, regions, start_epiweek, end_epiweek=None, report_time_start=None, strict_regions=True):
        groups = self._requested_groups(regions)
        pieces = []
        for geo_type, values in groups.items():
            params = {"source": "fluview_ilinet", "signal": "wili", "geo_type": geo_type,
                      "fill_method": "source", "columns": self.COLUMNS, "format": "csv", "limit": -1,
                      "use_pagination": "true"}
            if report_time_start:
                params["report_time_query"] = f">{report_time_start}"
            frame = self._fetch("archive", params, timeout=180)
            part = self._normalise_rows(frame, geo_type, values, start_epiweek, end_epiweek, archive=True)
            if not part.empty:
                pieces.append(part)
        if not pieces:
            raise RuntimeError("CDC V5 archive returned no requested region/vintage records.")
        out = pd.concat(pieces, ignore_index=True)
        requested = {self._canonical_region(*self._region_spec(r)) for r in regions}
        missing = sorted(requested - set(out.region.unique()))
        if missing and strict_regions:
            raise RuntimeError(f"CDC V5 archive missing region(s): {missing}.")
        print(f"Loaded {len(out):,} CDC V5 vintage records from {out.region.nunique()} region(s).")
        return out.sort_values(["region", "date", "available_date"]).reset_index(drop=True)


class WHOFluNetLoader:
    URL = "https://www.who.int/tools/flunet/data/FluNetInteractiveReport.csv"

    @staticmethod
    def norm(x: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(x).strip().lower())

    def load(self, csv_path: Optional[str] = None) -> pd.DataFrame:
        raw = pd.read_csv(csv_path or self.URL, skiprows=3)
        lookup = {self.norm(c): c for c in raw.columns}

        def find(*names):
            for n in names:
                if self.norm(n) in lookup:
                    return lookup[self.norm(n)]
            return None

        yc, wc = find("year"), find("week")
        ic = find("ili%", "ili_percent", "ili_p", "ili")
        rc = find("country_area_territory", "country", "countryarea", "whoregion")
        if not all([yc, wc, ic, rc]):
            raise ValueError(f"WHO CSV columns not recognised. Found: {list(raw.columns)}")
        x = raw[[yc, wc, ic, rc]].copy()
        x.columns = ["year", "week", "ili_percent", "region"]
        for c in ["year", "week", "ili_percent"]:
            x[c] = pd.to_numeric(x[c], errors="coerce")
        x = x.dropna(subset=["year", "week", "ili_percent", "region"])
        x["year"] = x.year.astype(int)
        x["week"] = x.week.astype(int)
        x = x[(x.week >= 1) & (x.week <= 53)]
        x["date"] = [epiweek_to_date(y, w) for y, w in zip(x.year, x.week)]
        x["data_source"] = "WHO_FluNet"
        x["week_system"] = "ISO"
        if x.empty:
            raise RuntimeError("No valid weekly WHO observations found.")
        return x.reset_index(drop=True)


class SyntheticILIData:
    """Simulation for software checks ONLY -- not real surveillance data."""

    def generate(self, n_regions=10, start_year=2014, end_year=2024, seed=SEED):
        rng = np.random.default_rng(seed)
        dates = pd.date_range(f"{start_year}-01-06", f"{end_year}-12-28", freq="W-MON")
        shared = np.sin(2 * np.pi * np.arange(len(dates)) / 52.18)
        rows = []
        for r in range(n_regions):
            base, phase, amp = rng.uniform(1.0, 2.0), rng.uniform(-0.8, 0.8), rng.uniform(.55, 1.15)
            vacc, tb, hb = rng.uniform(.35, .72), rng.uniform(7, 15), rng.uniform(50, 70)
            ar = 0.0
            for i, date in enumerate(dates):
                week = int(date.isocalendar().week)
                seasonal = amp * np.sin(2 * np.pi * i / 52.18 + phase) + .22 * np.sin(4 * np.pi * i / 52.18 + .7)
                ar = .55 * ar + rng.normal(0, .12)
                outbreak = rng.exponential(.45) if rng.random() < .018 else 0.0
                temp = tb + 10 * np.sin(2 * np.pi * i / 52.18 + 1) + rng.normal(0, 2)
                hum = hb + 12 * np.cos(2 * np.pi * i / 52.18) + rng.normal(0, 5)
                school = int(week not in [1, 26, 27, 28, 29, 30, 52])
                mobility = .85 + .10 * school + rng.normal(0, .025)
                value = base + seasonal + .22 * shared[i] + .012 * i / 52.18 + ar + outbreak
                value += -.025 * (temp - 10) + .006 * (hum - 60)
                value *= (1 - .22 * vacc)
                value += rng.normal(0, .10)
                value = float(np.clip(value, .15, 7.5))
                rows.append({"date": date, "region": f"Region_{r + 1:02d}", "ili_percent": value,
                             "temperature": temp, "humidity": hum, "vaccination_coverage": vacc,
                             "mobility_index": mobility, "school_in_session": school, "data_source": "synthetic"})
        out = pd.DataFrame(rows)
        miss = rng.choice(out.index, size=max(1, int(.012 * len(out))), replace=False)
        out.loc[miss, "ili_percent"] = np.nan
        print(f"[SYNTHETIC ONLY -- not real evidence] {len(out):,} observations, {n_regions} regions.")
        print("WARNING: synthetic metrics are NOT evidence of real-world forecasting capability.")
        return out


def load_csv_dataset(path: str) -> pd.DataFrame:
    x = pd.read_csv(path)
    required = {"date", "region", "ili_percent"}
    if not required.issubset(x.columns):
        raise ValueError(f"CSV requires columns {sorted(required)}")
    x["date"] = pd.to_datetime(x.date, errors="coerce")
    x["region"] = x.region.astype(str)
    x["ili_percent"] = pd.to_numeric(x.ili_percent, errors="coerce")
    return x.dropna(subset=["date", "region"])


def load_vintage_csv(path: str) -> pd.DataFrame:
    x = pd.read_csv(path)
    required = {"date", "available_date", "region", "ili_percent"}
    if not required.issubset(x.columns):
        raise ValueError(f"Vintage CSV requires columns {sorted(required)}")
    x["date"] = pd.to_datetime(x.date, errors="coerce")
    x["available_date"] = pd.to_datetime(x.available_date, errors="coerce")
    x["region"] = x.region.astype(str)
    x["ili_percent"] = pd.to_numeric(x.ili_percent, errors="coerce")
    x = x.dropna(subset=["date", "available_date", "region", "ili_percent"])
    x["date"] = x.date.map(lambda d: d - pd.Timedelta(days=d.weekday()))
    x["available_date"] = pd.to_datetime(x.available_date, utc=True).dt.tz_convert(None)
    if "week_system" not in x.columns:
        x["week_system"] = "ISO"
    if x.empty:
        raise ValueError("Vintage CSV has no valid records.")
    return x.sort_values(["region", "date", "available_date"]).reset_index(drop=True)


def validate_and_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Keep missing weekly targets (insert absent weeks as NaN). Dates aligned to Monday (W-MON)."""
    required = {"date", "region", "ili_percent"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset missing columns: {sorted(required - set(df.columns))}")
    x = df.copy()
    x["date"] = pd.to_datetime(x.date, errors="coerce")
    x["region"] = x.region.astype(str)
    x["ili_percent"] = pd.to_numeric(x.ili_percent, errors="coerce")
    x = x.dropna(subset=["date", "region"])
    if (x["ili_percent"].dropna() < 0).any():
        raise ValueError("Negative ILI values found; verify target units.")
    x["date"] = x.date.map(lambda d: d - pd.Timedelta(days=d.weekday()))
    for c in ENV_COLUMNS:
        if c in x:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    if "data_source" not in x:
        x["data_source"] = "user_csv"
    if "week_system" not in x:
        x["week_system"] = "ISO"
    x["week_system"] = x["week_system"].fillna("ISO").astype(str).str.upper()
    bad = sorted(set(x.week_system) - {"ISO", "MMWR"})
    if bad:
        raise ValueError(f"Unsupported week_system value(s): {bad}; use ISO or MMWR.")
    parts = []
    for region, g in x.groupby("region", sort=True):
        systems = g.week_system.dropna().unique()
        if len(systems) > 1:
            raise ValueError(f"Region {region} mixes week systems: {systems.tolist()}")
        week_system = systems[0] if len(systems) else "ISO"
        g = g.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        idx = pd.date_range(g.index.min(), g.index.max(), freq="W-MON")
        z = g.reindex(idx)
        z.index.name = "date"
        z["region"] = str(region)
        z["data_source"] = z["data_source"].ffill().bfill()
        z["week_system"] = week_system
        if week_system == "MMWR":
            yws = [date_to_mmwr_epiweek(pd.Timestamp(d) - pd.Timedelta(days=1)) for d in idx]
            z["year"] = [a for a, _ in yws]
            z["week"] = [b for _, b in yws]
        else:
            iso = idx.isocalendar()
            z["year"] = iso.year.astype(int)
            z["week"] = iso.week.astype(int)
        parts.append(z.reset_index())
    out = pd.concat(parts, ignore_index=True).sort_values(["region", "date"])
    if out.date.nunique() < 100:
        raise ValueError("At least 100 distinct weekly dates are recommended.")
    return out.reset_index(drop=True)


# =============================================================================
# 2. CAUSAL FEATURES, WINDOWING (explicit cuts), ROLLING FOLDS, VINTAGES
# =============================================================================
FEATURE_GROUPS = {
    "lags_only": ("ili_current", "ili_observation_missing", "ili_lag_"),
    "lags_rolling": ("ili_current", "ili_observation_missing", "ili_lag_", "rolling_", "diff_", "trend_",
                     "ili_zscore_past"),
    "lags_rolling_seasonal": ("ili_current", "ili_observation_missing", "ili_lag_", "rolling_", "diff_", "trend_",
                              "ili_zscore_past", "sin_year_", "cos_year_"),
    "lags_rolling_seasonal_env": ("ili_current", "ili_observation_missing", "ili_lag_", "rolling_", "diff_",
                                  "trend_", "ili_zscore_past", "sin_year_", "cos_year_", "temperature", "humidity",
                                  "vaccination_coverage", "mobility_index", "school_in_session"),
    "full": ("ili_current", "ili_observation_missing", "ili_lag_", "rolling_", "diff_", "trend_",
             "ili_zscore_past", "sin_year_", "cos_year_", "temperature", "humidity", "vaccination_coverage",
             "mobility_index", "school_in_session", "region_"),
}


def select_group_columns(cols, group):
    prefixes = FEATURE_GROUPS[group]
    return [c for c in cols if any(c == p or c.startswith(p) for p in prefixes)]


def build_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Strictly causal features (lags, trailing windows, expanding z-score, calendar)."""
    frames = []
    for region, g in df.groupby("region", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        y = pd.to_numeric(g.ili_percent, errors="coerce")
        f = pd.DataFrame({
            "date": g.date.values, "region": str(region), "ili_percent": y.values,
            "year": g["year"].to_numpy(dtype=int) if "year" in g.columns else g.date.dt.year.to_numpy(),
            "week": (g["week"].to_numpy(dtype=int) if "week" in g.columns
                     else g.date.dt.isocalendar().week.astype(int).to_numpy()),
            "week_system": (g["week_system"].astype(str).to_numpy() if "week_system" in g.columns
                            else np.repeat("ISO", len(g))),
            "ili_current": y.values,
            "ili_observation_missing": y.isna().astype(float).values,
        })
        for lag in [1, 2, 3, 4, 8, 13, 26, 52]:
            f[f"ili_lag_{lag}"] = y.shift(lag).values
        for w in [4, 8, 13, 26, 52]:
            f[f"rolling_mean_{w}"] = y.rolling(w, min_periods=1).mean().values
            f[f"rolling_std_{w}"] = y.rolling(w, min_periods=2).std().values
        f["diff_1"] = y.diff().values
        f["diff_2"] = y.diff().diff().values
        f["trend_4"] = y.diff().rolling(4, min_periods=1).mean().values
        f["trend_13"] = y.diff().rolling(13, min_periods=1).mean().values
        pmean = y.expanding(min_periods=2).mean().shift(1)
        pstd = y.expanding(min_periods=2).std().shift(1).replace(0, np.nan)
        f["ili_zscore_past"] = ((y - pmean) / pstd).replace([np.inf, -np.inf], np.nan).values
        weeks = f["week"].to_numpy(dtype=int)
        for k in [1, 2, 3]:
            f[f"sin_year_{k}"] = np.sin(2 * np.pi * k * weeks / 52.18)
            f[f"cos_year_{k}"] = np.cos(2 * np.pi * k * weeks / 52.18)
        for c in ENV_COLUMNS:
            if c in g.columns:
                f[c] = pd.to_numeric(g[c], errors="coerce").values
        frames.append(f)
    z = pd.concat(frames, ignore_index=True)
    dummies = pd.get_dummies(z.region, prefix="region", dtype=float)
    z = pd.concat([z, dummies], axis=1)
    cols = [c for c in z.columns if c not in {"date", "region", "ili_percent", "year", "week", "week_system"}]
    return z.sort_values(["date", "region"]).reset_index(drop=True), cols


def select_feature_columns_train_only(X_train: np.ndarray, columns: List[str], min_nonmissing: float = 0.20):
    flat = X_train.reshape(-1, X_train.shape[-1])
    keep = []
    for j, name in enumerate(columns):
        vals = flat[:, j]
        finite = np.isfinite(vals)
        if finite.mean() < min_nonmissing or not finite.any():
            continue
        if np.nanstd(vals) < 1e-10:
            continue
        keep.append(name)
    return keep


@dataclass
class SampleSet:
    X: np.ndarray
    y: np.ndarray
    origin_dates: np.ndarray
    target_dates: np.ndarray
    regions: np.ndarray
    week_system: str = "ISO"
    target_weeks: Optional[np.ndarray] = None

    def copy(self) -> "SampleSet":
        return SampleSet(self.X.copy(), self.y.copy(), self.origin_dates.copy(), self.target_dates.copy(),
                         self.regions.copy(), self.week_system,
                         None if self.target_weeks is None else self.target_weeks.copy())

    def with_X(self, X: np.ndarray) -> "SampleSet":
        return SampleSet(X, self.y, self.origin_dates, self.target_dates, self.regions, self.week_system,
                         self.target_weeks)


def read_region_delays(path: Optional[str]) -> Dict[str, int]:
    if not path:
        return {}
    d = pd.read_csv(path)
    if not {"region", "delay_weeks"}.issubset(d.columns):
        raise ValueError("Region delay CSV requires columns: region, delay_weeks")
    return {str(r.region): max(0, int(r.delay_weeks)) for r in d.itertuples()}


Cuts = Tuple[pd.Timestamp, pd.Timestamp, Optional[pd.Timestamp]]


def fraction_cuts(features: pd.DataFrame, train_fraction: float, val_fraction: float, seq_len: int, horizon: int) -> Cuts:
    dates_all = np.array(sorted(pd.to_datetime(features.date.unique())))
    if len(dates_all) < max(100, seq_len + horizon + 20):
        raise ValueError("Insufficient distinct weeks for requested split/window settings.")
    p_train = int(len(dates_all) * train_fraction) - 1
    p_val = int(len(dates_all) * (train_fraction + val_fraction)) - 1
    p_train = max(1, min(len(dates_all) - 3, p_train))
    p_val = max(p_train + 1, min(len(dates_all) - 2, p_val))
    return pd.Timestamp(dates_all[p_train]), pd.Timestamp(dates_all[p_val]), None


def rolling_fold_cuts(features: pd.DataFrame, test_starts: List[int], val_years: float, seq_len: int,
                      horizon: int, min_train_weeks: int = 156, min_test_weeks: int = 20) -> List[Dict[str, Any]]:
    """One fold per test year Oct-1 .. next Oct-1 (the last fold runs to the end of the data).
    Training = everything before the validation block; validation = the val_years preceding the test year."""
    dates = np.array(sorted(pd.to_datetime(features.date.unique())))
    first, last = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1])
    folds = []
    for y in test_starts:
        val_cut = pd.Timestamp(int(y), 10, 1) - pd.Timedelta(days=1)
        test_end = pd.Timestamp(int(y) + 1, 10, 1) - pd.Timedelta(days=1)
        if test_end >= last:
            test_end = None
        train_cut = val_cut - pd.Timedelta(weeks=int(round(52 * val_years)))
        train_weeks = (train_cut - first).days // 7
        test_weeks = ((last if test_end is None else test_end) - val_cut).days // 7 - horizon
        if train_weeks < min_train_weeks:
            print(f"  [rolling] fold {y}: skipped (only {train_weeks} training weeks; need >= {min_train_weeks})")
            continue
        if test_weeks < min_test_weeks:
            print(f"  [rolling] fold {y}: skipped (only {test_weeks} test weeks; need >= {min_test_weeks})")
            continue
        label = f"{int(y)}-{(int(y) + 1) % 100:02d}" + ("+" if test_end is None else "")
        folds.append({"label": label, "cuts": (train_cut, val_cut, test_end), "test_start_year": int(y)})
    if not folds:
        raise ValueError("No valid rolling folds; adjust --rolling-test-starts / --rolling-val-years / --start-epiweek.")
    return folds


def make_temporal_samples(features, columns, seq_len, horizon, cuts: Cuts, global_delay=0, region_delays=None,
                          verbose=True, boundary_embargo=True):
    train_cut, val_cut, test_end = cuts
    region_delays = region_delays or {}
    # A validation target is usable at the FIRST test origin only if it has been reported by then. With a
    # reporting delay of d weeks the last d weeks before val_cut are still unobserved at that origin.
    embargo = max([int(global_delay)] + [int(v) for v in region_delays.values()]) if boundary_embargo else 0
    val_label_cut = val_cut - pd.Timedelta(weeks=embargo)
    records = {k: [] for k in ["train", "validation", "test"]}
    for region, g in features.groupby("region", sort=True):
        g = g.sort_values("date").reset_index(drop=True)
        delay = int(region_delays.get(str(region), global_delay))
        x = g[columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        y = pd.to_numeric(g.ili_percent, errors="coerce").to_numpy(np.float32)
        d = pd.to_datetime(g.date).to_numpy(dtype="datetime64[ns]")
        weeks = g["week"].to_numpy(dtype=int)
        week_system = str(g["week_system"].iloc[0]) if "week_system" in g.columns else "ISO"
        for origin in range(seq_len - 1 + delay, len(g) - horizon):
            x_end = origin - delay
            x_start = x_end - seq_len + 1
            xx = x[x_start:x_end + 1]
            yy = y[origin + 1:origin + horizon + 1]
            td = d[origin + 1:origin + horizon + 1]
            if xx.shape != (seq_len, len(columns)) or len(yy) != horizon or not np.isfinite(yy).all():
                continue
            first, last = pd.Timestamp(td[0]), pd.Timestamp(td[-1])
            if last <= train_cut:
                split = "train"
            elif first > train_cut and last <= val_label_cut:
                split = "validation"
            elif first > val_cut and (test_end is None or last <= test_end):
                split = "test"
            else:
                continue
            records[split].append((pd.Timestamp(d[origin]), str(region), xx.copy(), yy.copy(), td.copy(),
                                   weeks[origin + 1:origin + horizon + 1].copy(), week_system))
    result = {}
    for split, recs in records.items():
        recs.sort(key=lambda a: (a[0], a[1]))
        if not recs:
            raise ValueError(f"No {split} windows; reduce seq_len/horizon or check data coverage.")
        result[split] = SampleSet(
            X=np.stack([r[2] for r in recs]).astype(np.float32),
            y=np.stack([r[3] for r in recs]).astype(np.float32),
            origin_dates=np.array([r[0] for r in recs], dtype="datetime64[ns]"),
            target_dates=np.stack([r[4] for r in recs]).astype("datetime64[ns]"),
            regions=np.array([r[1] for r in recs], dtype=object),
            week_system=str(recs[0][6]),
            target_weeks=np.stack([r[5] for r in recs]).astype(int))
    if verbose:
        te = "end of data" if test_end is None else str(pd.Timestamp(test_end).date())
        print(f"Chronological target split: train <= {train_cut.date()}, validation <= {val_cut.date()}, "
              f"test until {te}.")
        for k, s in result.items():
            print(f"  {k:10s}: X={s.X.shape}, y={s.y.shape}")
        if global_delay or region_delays:
            print(f"Input reporting delay: global={global_delay} weeks; region overrides={region_delays}")
    return result, train_cut, val_cut


def align_to_reference(ref: SampleSet, new: SampleSet) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ref_row_indices, new_row_indices) of windows present in both (key = origin date, region)."""
    new_idx = {(pd.Timestamp(d).normalize(), str(r)): i
               for i, (d, r) in enumerate(zip(new.origin_dates, new.regions))}
    ri, ni = [], []
    for i, (d, r) in enumerate(zip(ref.origin_dates, ref.regions)):
        j = new_idx.get((pd.Timestamp(d).normalize(), str(r)))
        if j is not None:
            ri.append(i)
            ni.append(j)
    return np.asarray(ri, dtype=int), np.asarray(ni, dtype=int)


def save_reporting_lag_audit(vintage: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    v = vintage.copy()
    v["date"] = pd.to_datetime(v.date).dt.normalize()
    v["available_date"] = pd.to_datetime(v.available_date, utc=True).dt.tz_convert(None).dt.normalize()
    v["reference_saturday"] = v["date"] + pd.Timedelta(days=5)
    v["release_lag_days"] = (v["available_date"] - v["reference_saturday"]).dt.days
    per_record = (v.groupby(["region", "date"], as_index=False)
                  .agg(n_releases=("available_date", "nunique"), first_release=("available_date", "min"),
                       last_release=("available_date", "max"), final_value=("ili_percent", "last")))
    per_record["revision_count"] = per_record["n_releases"] - 1
    first = (v.sort_values("available_date").groupby(["region", "date"], as_index=False).first()
             [["region", "date", "release_lag_days"]])
    summary = first.merge(per_record[["region", "date", "n_releases", "revision_count"]],
                          on=["region", "date"], how="left")
    rows = []
    for region, g in summary.groupby("region", sort=True):
        lag = g.release_lag_days.dropna().to_numpy(float)
        rows.append({"region": str(region), "n_observation_weeks": int(len(g)),
                     "first_release_lag_days_mean": float(np.mean(lag)) if len(lag) else np.nan,
                     "first_release_lag_days_median": float(np.median(lag)) if len(lag) else np.nan,
                     "first_release_lag_days_p90": float(np.quantile(lag, .90)) if len(lag) else np.nan,
                     "weeks_revised_fraction": float(np.mean(g.revision_count > 0)),
                     "mean_releases_per_week": float(g.n_releases.mean()),
                     "mean_revision_count": float(g.revision_count.mean())})
    out = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_dir / "reporting_lag_revision_audit.csv", index=False)
    summary.to_csv(output_dir / "reporting_lag_by_week.csv", index=False)
    return out


def make_vintage_samples(vintage, seq_len, horizon, train_fraction, val_fraction, truth_lag_days=7):
    v = vintage.copy()
    v["date"] = pd.to_datetime(v.date).dt.normalize()
    v["available_date"] = pd.to_datetime(v.available_date, utc=True).dt.tz_convert(None).dt.normalize()
    v["region"] = v.region.astype(str)
    v["ili_percent"] = pd.to_numeric(v.ili_percent, errors="coerce")
    v = v.dropna(subset=["date", "available_date", "region", "ili_percent"])
    v["date"] = v.date.map(lambda d: d - pd.Timedelta(days=d.weekday()))
    week_systems = set(v["week_system"].astype(str).str.upper()) if "week_system" in v.columns else {"MMWR"}
    if len(week_systems) != 1:
        raise ValueError(f"Vintage data mixes calendar systems: {sorted(week_systems)}")
    week_system = next(iter(week_systems))
    all_dates = np.array(sorted(pd.to_datetime(v.date.unique())))
    if len(all_dates) < max(100, seq_len + horizon + 20):
        raise ValueError("Insufficient vintage data history.")
    it = max(1, min(len(all_dates) - 3, int(len(all_dates) * train_fraction) - 1))
    iv = max(it + 1, min(len(all_dates) - 2, int(len(all_dates) * (train_fraction + val_fraction)) - 1))
    train_cut, val_cut = pd.Timestamp(all_dates[it]), pd.Timestamp(all_dates[iv])

    def latest_snapshot(cutoff):
        eligible = v if cutoff is None else v[v.available_date <= cutoff]
        if eligible.empty:
            return eligible
        return eligible.sort_values("available_date").groupby(["region", "date"], as_index=False).tail(1)

    truth_snapshots = {"train": latest_snapshot(train_cut + pd.Timedelta(days=truth_lag_days)),
                       "validation": latest_snapshot(val_cut + pd.Timedelta(days=truth_lag_days)),
                       "test": latest_snapshot(None)}
    columns = ["ili_current", "ili_observation_missing", "ili_lag_1", "ili_lag_2", "ili_lag_4", "ili_lag_13",
               "rolling_mean_4", "rolling_mean_13", "rolling_std_4", "diff_1", "trend_4", "sin_year_1",
               "cos_year_1", "sin_year_2", "cos_year_2"]
    records = {k: [] for k in ["train", "validation", "test"]}

    def week_of(dt):
        if week_system == "MMWR":
            return date_to_mmwr_epiweek(pd.Timestamp(dt) - pd.Timedelta(days=1))[1]
        return int(pd.Timestamp(dt).isocalendar().week)

    for region, raw in v.groupby("region", sort=True):
        raw = raw.sort_values(["available_date", "date"]).copy()
        region_dates = pd.date_range(raw.date.min(), raw.date.max(), freq="W-MON")
        truth_series = {}
        for split, snap in truth_snapshots.items():
            rs = snap[snap.region == region]
            truth_series[split] = rs.set_index("date").ili_percent if len(rs) else pd.Series(dtype=float)
        for oi in range(seq_len - 1, len(region_dates) - horizon):
            origin = pd.Timestamp(region_dates[oi])
            hist_dates = pd.DatetimeIndex(region_dates[:oi + 1])
            available = raw[raw.available_date <= origin]
            if available.empty:
                continue
            asof = available.sort_values("available_date").groupby("date").tail(1).set_index("date").ili_percent
            series = asof.reindex(hist_dates).astype(float)
            rows = []
            for j, dt in enumerate(hist_dates):
                ss = series.iloc[:j + 1]
                val = ss.iloc[-1]
                row = {"ili_current": val, "ili_observation_missing": float(pd.isna(val))}
                for lag in [1, 2, 4, 13]:
                    row[f"ili_lag_{lag}"] = ss.iloc[-1 - lag] if len(ss) > lag else np.nan
                row["rolling_mean_4"] = ss.tail(4).mean()
                row["rolling_mean_13"] = ss.tail(13).mean()
                row["rolling_std_4"] = ss.tail(4).std()
                row["diff_1"] = ((ss.iloc[-1] - ss.iloc[-2])
                                 if len(ss) > 1 and pd.notna(ss.iloc[-1]) and pd.notna(ss.iloc[-2]) else np.nan)
                row["trend_4"] = ss.diff().tail(4).mean()
                w = week_of(dt)
                row["sin_year_1"] = np.sin(2 * np.pi * w / 52.18)
                row["cos_year_1"] = np.cos(2 * np.pi * w / 52.18)
                row["sin_year_2"] = np.sin(4 * np.pi * w / 52.18)
                row["cos_year_2"] = np.cos(4 * np.pi * w / 52.18)
                rows.append(row)
            xx = pd.DataFrame(rows).reindex(columns=columns).to_numpy(np.float32)[-seq_len:]
            future_dates = region_dates[oi + 1:oi + horizon + 1]
            first, last = pd.Timestamp(future_dates[0]), pd.Timestamp(future_dates[-1])
            if last <= train_cut:
                split = "train"
            elif first > train_cut and last <= val_cut:
                split = "validation"
            elif first > val_cut:
                split = "test"
            else:
                continue
            yy = truth_series[split].reindex(pd.to_datetime(future_dates)).to_numpy(dtype=float)
            if len(yy) != horizon or not np.isfinite(yy).all():
                continue
            records[split].append((origin, str(region), xx, yy,
                                   np.asarray(future_dates, dtype="datetime64[ns]"),
                                   [week_of(fd) for fd in future_dates]))
    result = {}
    for split, recs in records.items():
        recs.sort(key=lambda z: (z[0], z[1]))
        if not recs:
            raise ValueError(f"No {split} vintage samples; check archive release dates.")
        result[split] = SampleSet(np.stack([r[2] for r in recs]).astype(np.float32),
                                  np.stack([r[3] for r in recs]).astype(np.float32),
                                  np.array([r[0] for r in recs], dtype="datetime64[ns]"),
                                  np.stack([r[4] for r in recs]).astype("datetime64[ns]"),
                                  np.array([r[1] for r in recs], dtype=object), week_system,
                                  np.stack([r[5] for r in recs]).astype(int))
    print(f"Point-in-time vintage split ({week_system}): train <= {train_cut.date()}, "
          f"validation <= {val_cut.date()}, test afterwards.")
    for key, sample in result.items():
        print(f"  {key:10s}: X={sample.X.shape}, y={sample.y.shape}")
    return result, columns, train_cut, val_cut


# =============================================================================
# 3. TRAIN-ONLY PREPROCESSING, LEVEL ANCHOR, METRICS, PAIRED STATISTICS
# =============================================================================
class InputPreprocessor:
    def __init__(self):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = RobustScaler()
        self.fitted = False

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.scaler.fit(self.imputer.fit_transform(flat))
        self.fitted = True

    def transform(self, X):
        if not self.fitted:
            raise RuntimeError("Fit preprocessing on training data first.")
        n, t, f = X.shape
        out = self.scaler.transform(self.imputer.transform(X.reshape(-1, f)))
        return out.reshape(n, t, f).astype(np.float32)


class LevelAnchor:
    """Anchor for delta targets: last (scaled-window) ili_current mapped back to raw units; enabled=False -> zeros."""

    def __init__(self, enabled: bool, j: int = 0, center: float = 0.0, scale: float = 1.0):
        self.enabled, self.j, self.center, self.scale = bool(enabled), int(j), float(center), float(scale)

    def __call__(self, X):
        if not self.enabled:
            return np.zeros((len(X), 1), dtype=np.float32)
        return np.clip(X[:, -1, self.j] * self.scale + self.center, 0, None)[:, None].astype(np.float32)

    def panel(self, Xp):
        if not self.enabled:
            return np.zeros((Xp.shape[0], Xp.shape[2]), dtype=np.float32)
        return np.clip(Xp[:, -1, :, self.j] * self.scale + self.center, 0, None).astype(np.float32)


def make_anchor(mode: str, prep: InputPreprocessor, feature_cols: List[str]) -> LevelAnchor:
    if mode != "delta":
        return LevelAnchor(False)
    if "ili_current" not in feature_cols:
        print("WARNING: ili_current not retained; falling back to level targets.")
        return LevelAnchor(False)
    j = feature_cols.index("ili_current")
    return LevelAnchor(True, j, float(prep.scaler.center_[j]), float(prep.scaler.scale_[j]))


def compute_metrics(y_true, y_pred):
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    if yt.shape != yp.shape:
        raise ValueError(f"Metric shape mismatch: {yt.shape} vs {yp.shape}")
    yp = np.clip(yp, 0, None)
    a, b = yt.ravel(), yp.ravel()
    return {"rmse": float(np.sqrt(mean_squared_error(a, b))), "mae": float(mean_absolute_error(a, b)),
            "r2": float(r2_score(a, b)) if len(a) > 1 else np.nan,
            "mape_pct": float(np.mean(np.abs(a - b) / np.maximum(np.abs(a), 1e-6)) * 100),
            "wape_pct": float(np.sum(np.abs(a - b)) / (np.sum(np.abs(a)) + 1e-9) * 100)}


def rmse_fast(y, p) -> float:
    d = np.asarray(y, float) - np.clip(np.asarray(p, float), 0, None)
    return float(np.sqrt(np.mean(d * d)))


def horizon_metrics(y, p, name):
    return pd.DataFrame([{"model": name, "horizon": h + 1, **compute_metrics(y[:, h:h + 1], p[:, h:h + 1])}
                         for h in range(y.shape[1])])


def moving_block_indices(origin_dates, n_boot, block_weeks, seed):
    od = pd.to_datetime(origin_dates)
    dates = np.array(sorted(pd.to_datetime(pd.unique(od))))
    if len(dates) < max(5, block_weeks):
        block_weeks = max(2, min(block_weeks, len(dates)))
    rows_by_date = {d: np.where(od == d)[0] for d in dates}
    rng = np.random.default_rng(seed)
    max_start = max(1, len(dates) - block_weeks + 1)
    out = []
    for _ in range(n_boot):
        sampled = []
        while len(sampled) < len(dates):
            s = int(rng.integers(0, max_start))
            sampled.extend(dates[s:s + block_weeks])
        idx = np.concatenate([rows_by_date[d] for d in sampled[:len(dates)] if len(rows_by_date[d])])
        if len(idx):
            out.append(idx)
    return out


def bootstrap_rmse_ci(y, p, idx_sets):
    """DESCRIPTIVE interval for one model's RMSE. Do not use it to compare models (use the paired version)."""
    scores = [rmse_fast(y[i], p[i]) for i in idx_sets]
    if not scores:
        return {"rmse_boot_mean": np.nan, "rmse_ci_lower": np.nan, "rmse_ci_upper": np.nan}
    return {"rmse_boot_mean": float(np.mean(scores)), "rmse_ci_lower": float(np.quantile(scores, .025)),
            "rmse_ci_upper": float(np.quantile(scores, .975))}


def paired_block_bootstrap_diff(y, p_a, p_b, idx_sets):
    """RMSE(a) - RMSE(b); negative = a better. Null-centred two-sided p (approximate)."""
    vals = np.asarray([rmse_fast(y[i], p_a[i]) - rmse_fast(y[i], p_b[i]) for i in idx_sets])
    if not len(vals):
        return {"rmse_difference": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "p_two_sided": np.nan}
    obs = rmse_fast(y, p_a) - rmse_fast(y, p_b)
    centred = vals - np.mean(vals)
    pval = (1 + np.sum(np.abs(centred) >= abs(obs))) / (len(centred) + 1)
    return {"rmse_difference": float(obs), "ci_lower": float(np.quantile(vals, .025)),
            "ci_upper": float(np.quantile(vals, .975)), "p_two_sided": float(min(1, pval))}


def diebold_mariano_by_date(y, p_a, p_b, origin_dates, horizon):
    """Positive statistic = model A has the LARGER loss (model B better)."""
    ea = np.mean((y - np.clip(p_a, 0, None)) ** 2, axis=1)
    eb = np.mean((y - np.clip(p_b, 0, None)) ** 2, axis=1)
    z = (pd.DataFrame({"date": pd.to_datetime(origin_dates), "d": ea - eb})
         .groupby("date").d.mean().sort_index().to_numpy())
    n = len(z)
    if n < max(12, horizon + 2):
        return np.nan, np.nan
    d = z - z.mean()
    lagmax = min(n - 1, max(horizon - 1, int(4 * (n / 100) ** (2 / 9))))
    lrv = float(np.dot(d, d) / n)
    for lag in range(1, lagmax + 1):
        gamma = float(np.dot(d[lag:], d[:-lag]) / n)
        lrv += 2 * (1 - lag / (lagmax + 1)) * gamma
    if lrv <= 0 or not np.isfinite(lrv):
        return np.nan, np.nan
    stat = float(z.mean() / np.sqrt(lrv / n))
    corr = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if corr > 0:
        stat *= np.sqrt(corr)
    return stat, float(2 * stats.t.sf(abs(stat), df=max(n - 1, 1)))


def holm_adjust(p_values):
    p = np.asarray(p_values, float)
    out = np.full(p.shape, np.nan)
    valid = np.where(np.isfinite(p))[0]
    if not len(valid):
        return out
    order = valid[np.argsort(p[valid])]
    m, running = len(order), 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        out[idx] = running
    return out


def paired_family_vs_reference(y, preds: Dict[str, np.ndarray], ref: str, origin_dates, horizon,
                               idx_sets) -> pd.DataFrame:
    """Pre-specified family: reference model vs each baseline (ensemble variants excluded). Holm over the family.
    rmse_difference = RMSE(ref) - RMSE(baseline) (negative = reference better);
    DM_baseline_minus_ref > 0 means the baseline has the larger loss."""
    rows = []
    for name, p in preds.items():
        if name == ref or name in ENSEMBLE_NAMES:
            continue
        pb = paired_block_bootstrap_diff(y, preds[ref], p, idx_sets)
        dm, dp = diebold_mariano_by_date(y, p, preds[ref], origin_dates, horizon)
        rows.append({"baseline": name, **pb, "DM_baseline_minus_ref": dm, "DM_p_value": dp})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["bootstrap_p_holm"] = holm_adjust(out.p_two_sided.to_numpy())
    out["DM_p_holm"] = holm_adjust(out.DM_p_value.to_numpy())
    out["family_size"] = len(out)
    return out.sort_values("rmse_difference").reset_index(drop=True)


# =============================================================================
# 4. NON-NEURAL BASELINES (incl. Ridge on lags only)
# =============================================================================
def flatten(X):
    return X.reshape(X.shape[0], -1)


class FluSightStylePersistence:
    """Last-observation carry-forward proxy (transparent comparator, not an official CDC model)."""

    def __init__(self, current_idx: int):
        self.current_idx = current_idx
        self.fallback = 0.0

    def fit(self, train: SampleSet):
        a = train.X[:, :, self.current_idx].ravel()
        self.fallback = float(np.nanmedian(a)) if np.isfinite(a).any() else 0.0

    def predict(self, samples: SampleSet):
        out = np.zeros_like(samples.y, float)
        for i in range(len(out)):
            s = samples.X[i, :, self.current_idx]
            good = s[np.isfinite(s)]
            out[i, :] = float(good[-1]) if len(good) else self.fallback
        return np.clip(out, 0, None)


class SeasonalClimatology:
    def fit(self, train: SampleSet):
        rows = []
        for i in range(len(train.y)):
            for h in range(train.y.shape[1]):
                rows.append((str(train.regions[i]), pd.Timestamp(train.target_dates[i, h]),
                             int(train.target_weeks[i, h]), float(train.y[i, h])))
        df = pd.DataFrame(rows, columns=["region", "date", "week", "y"]).drop_duplicates(["region", "date"],
                                                                                           keep="last")
        self.region_week = df.groupby(["region", "week"]).y.median().to_dict()
        self.week = df.groupby("week").y.median().to_dict()
        self.global_median = float(df.y.median())

    def predict(self, samples: SampleSet):
        out = np.zeros_like(samples.y, float)
        for i in range(len(out)):
            for h in range(out.shape[1]):
                w = int(samples.target_weeks[i, h])
                out[i, h] = self.region_week.get((str(samples.regions[i]), w), self.week.get(w, self.global_median))
        return out


class ClassicalBundle:
    def __init__(self, model, scaler, uses_scaler, fit_seconds, anchor: LevelAnchor, col_idx=None):
        self.model, self.scaler, self.uses_scaler = model, scaler, uses_scaler
        self.fit_seconds, self.anchor = fit_seconds, anchor
        self.col_idx = None if col_idx is None else list(col_idx)

    def predict(self, X):
        base = self.anchor(X)
        Xs = X if self.col_idx is None else X[:, :, self.col_idx]
        xf = flatten(Xs)
        xx = self.scaler.transform(xf) if self.uses_scaler else xf
        return np.clip(self.model.predict(xx) + base, 0, None)


def train_classical(train, val, test, seed, rf_trees, gb_trees, cpu_jobs, anchor: LevelAnchor, lag_idx=None,
                    tree_tuning=False, tune_trees=100):
    """All classical models share inputs and the (level or delta) target definition.
    lag_idx (columns of the lags-only group) adds the named baseline 'Ridge (lags only)'."""
    ytr = train.y - anchor(train.X)
    specs = {
        "Ridge": (Ridge(alpha=10.0), True, None),
        "ElasticNet": (MultiOutputRegressor(ElasticNet(alpha=.01, l1_ratio=.4, max_iter=20000)), True, None),
        "Random Forest": (RandomForestRegressor(n_estimators=rf_trees, max_depth=10, min_samples_leaf=3,
                                                max_features=.8, random_state=seed, n_jobs=cpu_jobs), False, None),
        # subsample<1 (stochastic GB) so that the seed matters
        "Gradient Boosting": (MultiOutputRegressor(GradientBoostingRegressor(
            n_estimators=gb_trees, max_depth=2, learning_rate=.03, subsample=.8, loss="huber",
            random_state=seed)), False, None),
    }
    if lag_idx is not None and 0 < len(lag_idx) < train.X.shape[2]:
        specs[RIDGE_LAGS] = (Ridge(alpha=10.0), True, list(lag_idx))
    pred, bundles = {}, {}
    # tuned tree baselines are handled below (tuning on validation only)
    for name, (model, scaled, cidx) in specs.items():
        xtr = flatten(train.X if cidx is None else train.X[:, :, cidx])
        sc = RobustScaler().fit(xtr)
        xx = sc.transform(xtr) if scaled else xtr
        t0 = time.perf_counter()
        model.fit(xx, ytr)
        bundle = ClassicalBundle(model, sc, scaled, time.perf_counter() - t0, anchor, cidx)
        bundles[name] = bundle
        pred[name] = {"validation": bundle.predict(val.X), "test": bundle.predict(test.X)}
        print(f"  {name:22s} validation RMSE={compute_metrics(val.y, pred[name]['validation'])['rmse']:.4f}")
    if tree_tuning:
        for fam, label in [("rf", "Random Forest (tuned)"), ("et", "Extra Trees (tuned)")]:
            t0 = time.perf_counter()
            model, table, best = tune_tree_family(fam, train, val, anchor, seed, tune_trees, rf_trees, cpu_jobs)
            b = ClassicalBundle(model, None, False, time.perf_counter() - t0, anchor, None)
            tab = pd.DataFrame(table)
            tab.insert(0, "model", label)
            tab["selected"] = tab.params == str(best)
            b.tuning = tab
            bundles[label] = b
            pred[label] = {"validation": b.predict(val.X), "test": b.predict(test.X)}
            print(f"  {label:22s} validation RMSE={compute_metrics(val.y, pred[label]['validation'])['rmse']:.4f}"
                  f"  selected {best}")
    return pred, bundles


# =============================================================================
# 5. NEURAL ARCHITECTURES
# =============================================================================
if TF_AVAILABLE:
    class CausalRelBiasAttention(layers.Layer):
        """Multi-head causal self-attention with a LEARNED relative-distance bias (ALiBi-style).
        logits[b,h,i,j] = q_i.k_j / sqrt(d) - softplus(s_h) * c_h * (i-j)   for j<=i,  -inf for j>i."""

        def __init__(self, num_heads=4, key_dim=16, dropout=0.0, **kwargs):
            super().__init__(**kwargs)
            self.num_heads, self.key_dim, self.drop_rate = int(num_heads), int(key_dim), float(dropout)

        def build(self, input_shape):
            T, d = int(input_shape[1]), int(input_shape[2])
            hk = self.num_heads * self.key_dim
            self._T = T
            self.wq = self.add_weight(name="wq", shape=(d, hk), initializer="glorot_uniform", trainable=True)
            self.wk = self.add_weight(name="wk", shape=(d, hk), initializer="glorot_uniform", trainable=True)
            self.wv = self.add_weight(name="wv", shape=(d, hk), initializer="glorot_uniform", trainable=True)
            self.wo = self.add_weight(name="wo", shape=(hk, d), initializer="glorot_uniform", trainable=True)
            self.slope_raw = self.add_weight(name="slope_raw", shape=(self.num_heads,), initializer="zeros",
                                             trainable=True)
            dist = np.arange(T)[:, None] - np.arange(T)[None, :]
            self._dist_np = np.maximum(dist, 0).astype("float32")
            self._causal_np = dist >= 0
            self._head_scale_np = (2.0 ** np.linspace(-2.0, 1.0, self.num_heads)).astype("float32")
            self._drop = layers.Dropout(self.drop_rate)
            super().build(input_shape)

        def call(self, x, training=None):
            T, H, K = self._T, self.num_heads, self.key_dim
            q = tf.reshape(tf.einsum("btd,dk->btk", x, self.wq), (-1, T, H, K))
            k = tf.reshape(tf.einsum("btd,dk->btk", x, self.wk), (-1, T, H, K))
            v = tf.reshape(tf.einsum("btd,dk->btk", x, self.wv), (-1, T, H, K))
            logits = tf.einsum("bihk,bjhk->bhij", q, k) / float(np.sqrt(K))
            slopes = tf.nn.softplus(self.slope_raw) * tf.constant(self._head_scale_np)
            logits = logits - slopes[None, :, None, None] * tf.constant(self._dist_np)[None, None, :, :]
            logits = tf.where(tf.constant(self._causal_np)[None, None, :, :], logits,
                              tf.constant(-1e9, dtype=logits.dtype))
            attn = tf.nn.softmax(logits, axis=-1)
            attn = self._drop(attn, training=training)
            out = tf.reshape(tf.einsum("bhij,bjhk->bihk", attn, v), (-1, T, H * K))
            return tf.einsum("btk,kd->btd", out, self.wo)

        def compute_output_shape(self, input_shape):
            return input_shape

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"num_heads": self.num_heads, "key_dim": self.key_dim, "dropout": self.drop_rate})
            return cfg


def build_hybrid_model(seq_len, n_features, horizon, variant):
    """Variants: light, standard, heavy, no_attention, proposed|af, af_no_highway, af_no_attention, lstm."""
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow unavailable.")
    variant = variant.lower()
    allowed = {"light", "standard", "heavy", "no_attention", "proposed", "af", "af_no_highway",
               "af_no_attention", "lstm", "residual", "af_no_dilation", "af_single_scale", "af_no_gate"}
    if variant not in allowed:
        raise ValueError(f"Unknown variant {variant!r}")
    inp = Input((seq_len, n_features), name="historical_features")

    if variant == "lstm":
        x = layers.LSTM(64, return_sequences=True)(inp)
        x = layers.Dropout(.2)(x)
        x = layers.LSTM(32)(x)
        x = layers.Dense(64, activation="gelu")(x)
        x = layers.Dropout(.2)(x)
        m = Model(inp, layers.Dense(horizon)(x), name="LSTM_baseline")
        m.compile(Adam(8e-4, clipnorm=1.0), loss=tf.keras.losses.Huber(), metrics=["mae"])
        return m

    if variant in {"proposed", "af", "af_no_highway", "af_no_attention", "residual", "af_no_dilation",
                   "af_single_scale", "af_no_gate"}:
        use_attn = variant != "af_no_attention"
        # "residual" = HATCN-R: the linear skeleton is supplied by the fitted linear model, so no highway here
        use_highway = variant not in {"af_no_highway", "residual"}
        if variant == "af_no_gate":
            gated = inp
        else:
            gate = layers.Dense(n_features, activation="sigmoid", kernel_regularizer=regularizers.l2(1e-4),
                                name="feature_gate")(inp)
            gated = layers.Multiply(name="gated_input")([inp, gate])
        width, branches = 48, []
        # receptive fields of one causal dilated conv: 1 + (k-1)*d  ->  2, 5, 17 weeks
        specs = [(2, 1), (3, 2), (5, 4)]
        if variant == "af_no_dilation":          # same kernels, every dilation = 1 (receptive fields 2/3/5)
            specs = [(2, 1), (3, 1), (5, 1)]
        elif variant == "af_single_scale":       # one branch with the middle kernel/dilation
            specs = [(3, 2)]
        for b_idx, (k, d) in enumerate(specs):
            b = layers.Conv1D(width, k, padding="causal", dilation_rate=d, activation="gelu",
                              name=f"branch_{b_idx}_conv")(gated)
            b = layers.LayerNormalization(name=f"branch_{b_idx}_ln")(b)
            b = layers.SpatialDropout1D(.12, name=f"branch_{b_idx}_drop")(b)
            if use_attn:
                a = CausalRelBiasAttention(4, width // 4, .08, name=f"branch_{b_idx}_attn")(b)
                b = layers.Add(name=f"branch_{b_idx}_res")([b, a])
                b = layers.LayerNormalization(name=f"branch_{b_idx}_ln2")(b)
            branches.append(b)
        merged = layers.Concatenate(name="branch_concat")(branches) if len(branches) > 1 else branches[0]
        merged = layers.Conv1D(96, 1, padding="same", activation="gelu", name="branch_fusion_conv")(merged)
        res = layers.Conv1D(96, 1, padding="same", name="residual_proj")(gated)
        x = layers.LayerNormalization(name="main_ln")(layers.Add(name="main_residual")([merged, res]))
        x = layers.SpatialDropout1D(.15, name="main_drop")(x)
        last = layers.Lambda(lambda z: z[:, -1, :], name="last_step")(x)
        pooled = layers.Concatenate(name="pool_concat")([layers.GlobalAveragePooling1D(name="gap")(x),
                                                         layers.GlobalMaxPooling1D(name="gmp")(x), last])
        shared = layers.Dense(128, activation="gelu", kernel_regularizer=regularizers.l2(1e-4),
                              name="shared_dense")(pooled)
        shared = layers.Dropout(.25, name="shared_drop")(shared)
        shared = layers.Dense(64, activation="gelu", name="shared_dense2")(shared)
        if variant == "residual":
            # start at exactly the linear skeleton (output ~ 0) and learn only a correction
            deep = layers.Dense(horizon, kernel_initializer=tf.keras.initializers.RandomNormal(stddev=1e-3),
                                name="deep_head")(shared)
        else:
            deep = layers.Dense(horizon, name="deep_head")(shared)
        if use_highway:
            ar = layers.Dense(horizon, kernel_regularizer=regularizers.l2(1e-3), name="linear_highway")(
                layers.Flatten(name="flat_window")(inp))
            out = layers.Add(name="multi_horizon_output")([deep, ar])
        else:
            out = layers.Activation("linear", name="multi_horizon_output")(deep)
        m = Model(inp, out, name=f"HATCN_{variant}")
        # Huber shrinks the influence of large errors (= epidemic peaks); the residual expert uses MSE, which is
        # the loss that matches the RMSE we are judged on.
        loss = "mse" if variant == "residual" else tf.keras.losses.Huber()
        m.compile(Adam(6e-4, clipnorm=1.0), loss=loss, metrics=["mae"])
        return m

    x = inp
    if variant == "light":
        x = layers.Conv1D(32, 3, padding="causal", activation="gelu")(x)
        x = layers.LayerNormalization()(x)
        x = layers.SpatialDropout1D(.15)(x)
        use_attn, width = False, 32
    else:
        width = 64 if variant in {"standard", "no_attention"} else 96
        dilations = [1, 2, 4] if variant != "heavy" else [1, 2, 4, 8]
        for d in dilations:
            residual = x
            z = layers.Conv1D(width, 3, padding="causal", dilation_rate=d, activation="gelu")(x)
            z = layers.LayerNormalization()(z)
            z = layers.SpatialDropout1D(.15 if variant != "heavy" else .22)(z)
            if int(residual.shape[-1]) != width:
                residual = layers.Conv1D(width, 1, padding="same")(residual)
            x = layers.Add()([residual, z])
        use_attn = variant in {"standard", "heavy"}
    if use_attn:
        heads = 4 if variant != "heavy" else 6
        attn = CausalRelBiasAttention(heads, max(8, width // heads), .1, name="rel_bias_attention")(x)
        x = layers.LayerNormalization()(layers.Add()([x, layers.Dropout(.1)(attn)]))
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    x = layers.Dense(96 if variant == "heavy" else 64, activation="gelu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(.25)(x)
    x = layers.Dense(48, activation="gelu")(x)
    out = layers.Dense(horizon, name="multi_horizon_output")(x)
    m = Model(inp, out, name=f"HATCN_{variant}")
    m.compile(Adam(8e-4, clipnorm=1.0), loss=tf.keras.losses.Huber(), metrics=["mae"])
    return m


def date_grouped_split_indices(origin_dates, train_fraction=0.85, embargo_weeks=0):
    dates = pd.to_datetime(origin_dates).normalize().to_numpy()
    unique_dates = np.array(sorted(pd.unique(dates)))
    gap = max(0, int(embargo_weeks))
    if len(unique_dates) < gap + 2:
        return np.arange(len(dates)), np.array([], dtype=int)
    pos = max(1, min(len(unique_dates) - gap - 1, int(np.floor(train_fraction * len(unique_dates)))))
    right = min(len(unique_dates) - 1, pos + gap)
    return np.flatnonzero(dates < unique_dates[pos]), np.flatnonzero(dates >= unique_dates[right])


class NeuralForecastModel:
    # If True, after early stopping the network is re-trained on ALL training windows for the selected number of
    # epochs. (Without it the most recent 15 % of the training period is never used to fit the weights, although
    # Ridge and the tree models use it.)  Set by --refit-full-train.
    refit_full_train = False

    def __init__(self, variant, anchor: Optional[LevelAnchor] = None, n_restarts: int = 1):
        self.variant = variant
        self.anchor = anchor or LevelAnchor(False)
        self.n_restarts = max(1, int(n_restarts))
        self.models: List[Any] = []
        self.model = None
        self.y_scaler = RobustScaler()
        self.fit_seconds = np.nan

    def fit(self, X_train, y_train, epochs, batch_size, seed, train_origin_dates=None):
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is not installed.")
        y_res = y_train - self.anchor(X_train)
        if train_origin_dates is not None:
            tr, ev = date_grouped_split_indices(train_origin_dates, .85, max(0, y_train.shape[1] - 1))
        else:
            cut = max(10, int(.85 * len(X_train)))
            tr, ev = np.arange(cut), np.arange(cut, len(X_train))
        use_es = len(tr) >= 20 and len(ev) >= 5
        if not use_es:
            tr, ev = np.arange(len(X_train)), np.array([], dtype=int)
        self.y_scaler.fit(y_res[tr].reshape(-1, 1))
        yt = self.y_scaler.transform(y_res[tr].reshape(-1, 1)).reshape(y_res[tr].shape)
        yv = (self.y_scaler.transform(y_res[ev].reshape(-1, 1)).reshape(y_res[ev].shape) if use_es else None)
        t0 = time.perf_counter()
        self.models = []
        for r in range(self.n_restarts):
            set_seed(seed + 1000 * r)
            m = build_hybrid_model(X_train.shape[1], X_train.shape[2], y_train.shape[1], self.variant)
            if use_es:
                cbs = [EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True, verbose=0),
                       ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=7, min_lr=1e-5, verbose=0)]
                hist = m.fit(X_train[tr], yt, validation_data=(X_train[ev], yv), epochs=epochs,
                             batch_size=batch_size, shuffle=True, callbacks=cbs, verbose=0)
                if self.refit_full_train:
                    best_epochs = int(np.argmin(hist.history["val_loss"])) + 1
                    y_all = self.y_scaler.transform(y_res.reshape(-1, 1)).reshape(y_res.shape)
                    set_seed(seed + 1000 * r)
                    m = build_hybrid_model(X_train.shape[1], X_train.shape[2], y_train.shape[1], self.variant)
                    m.fit(X_train, y_all, epochs=best_epochs, batch_size=batch_size, shuffle=True, verbose=0)
            else:
                m.fit(X_train[tr], yt, epochs=epochs, batch_size=batch_size, shuffle=True, verbose=0)
            self.models.append(m)
        self.model = self.models[0]
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, X, clip: bool = True):
        p = np.mean([m.predict(X, batch_size=512, verbose=0) for m in self.models], axis=0)
        p = self.y_scaler.inverse_transform(p.reshape(-1, 1)).reshape(p.shape)
        out = p + self.anchor(X)
        return np.clip(out, 0, None) if clip else out


def train_neural(train, val, test, epochs, batch_size, seed, run_ablation, anchor, n_restarts):
    if run_ablation:
        variants = ["light", "standard", "heavy", "no_attention", "proposed", "af_no_highway",
                    "af_no_attention", "lstm"]
    else:
        variants = ["proposed", "lstm"]
    names = {"light": "HATCN-Light", "standard": "HATCN-Standard", "heavy": "HATCN-Heavy",
             "no_attention": "HATCN-NoAttention", "proposed": "HATCN-AF",
             "af_no_highway": "HATCN-AF (no linear highway)", "af_no_attention": "HATCN-AF (no attention)",
             "lstm": "LSTM"}
    pred, models, rows = {}, {}, []
    for v in variants:
        obj = NeuralForecastModel(v, anchor, n_restarts).fit(train.X, train.y, epochs, batch_size, seed,
                                                            train.origin_dates)
        pv, pt = obj.predict(val.X), obj.predict(test.X)
        name = names[v]
        pred[name] = {"validation": pv, "test": pt}
        models[name] = obj
        rows.append({"model": name, "validation_rmse": compute_metrics(val.y, pv)["rmse"],
                     **compute_metrics(test.y, pt), "parameters": obj.model.count_params()})
        print(f"  {name:30s} val RMSE={rows[-1]['validation_rmse']:.4f}  test RMSE={rows[-1]['rmse']:.4f}  "
              f"params={rows[-1]['parameters']:,}")
    return pred, models, pd.DataFrame(rows)


def af_attention_profile(nf: NeuralForecastModel, X: np.ndarray, max_n: int = 600):
    """Attention that the LAST time step pays to each earlier week, per AF branch (recomputed from weights)."""
    if not TF_AVAILABLE or nf is None or not nf.models:
        return None
    m, X = nf.models[0], X[:max_n]
    out = {}
    for b_idx in range(3):
        try:
            layer = m.get_layer(f"branch_{b_idx}_attn")
        except ValueError:
            return None
        h = Model(m.input, layer.input).predict(X, batch_size=256, verbose=0)
        N, T, _ = h.shape
        H, K = layer.num_heads, layer.key_dim
        q = np.einsum("btd,dk->btk", h, layer.wq.numpy()).reshape(N, T, H, K)
        k = np.einsum("btd,dk->btk", h, layer.wk.numpy()).reshape(N, T, H, K)
        logits = np.einsum("bihk,bjhk->bhij", q, k) / np.sqrt(K)
        slopes = np.log1p(np.exp(layer.slope_raw.numpy())) * layer._head_scale_np
        logits = logits - slopes[None, :, None, None] * layer._dist_np[None, None]
        logits = np.where(layer._causal_np[None, None], logits, -1e9)
        logits -= logits.max(-1, keepdims=True)
        a = np.exp(logits)
        a /= a.sum(-1, keepdims=True)
        out[b_idx] = {"profile": a[:, :, -1, :].mean(axis=(0, 1)),
                      "per_head": a[:, :, -1, :].mean(axis=0),
                      "slopes": slopes}
    return out


# =============================================================================
# 5B. MULTI-REGION GRAPH-TEMPORAL BENCHMARK (adapted; delta-target aware)
# =============================================================================
HHS_OFFICE_COORDS = {
    "hhs1": (42.3601, -71.0589), "hhs2": (40.7128, -74.0060), "hhs3": (39.9526, -75.1636),
    "hhs4": (33.7490, -84.3880), "hhs5": (41.8781, -87.6298), "hhs6": (32.7767, -96.7970),
    "hhs7": (39.0997, -94.5786), "hhs8": (39.7392, -104.9903), "hhs9": (37.7749, -122.4194),
    "hhs10": (47.6062, -122.3321),
}


def panelise_sample_set(sample: SampleSet, region_order: List[str]):
    date_maps = {}
    for region in region_order:
        idx_map = {}
        for i, (dt, reg) in enumerate(zip(sample.origin_dates, sample.regions)):
            if str(reg) == region:
                key = pd.Timestamp(dt).normalize()
                if key in idx_map:
                    raise ValueError(f"Duplicate sample for origin={key.date()}, region={region}")
                idx_map[key] = i
        date_maps[region] = idx_map
    common = set.intersection(*(set(m) for m in date_maps.values())) if date_maps else set()
    dates = sorted(common)
    if len(dates) < 30:
        raise ValueError(f"Graph baseline requires >=30 origin dates shared by all regions; found {len(dates)}")
    Xp = np.stack([np.stack([sample.X[date_maps[r][d]] for r in region_order], axis=1) for d in dates]).astype(np.float32)
    Yp = np.stack([np.stack([sample.y[date_maps[r][d]] for r in region_order], axis=1) for d in dates]).astype(np.float32)
    return Xp, Yp, np.asarray(dates, dtype="datetime64[ns]")


def panel_predictions_to_rows(panel_pred, panel_dates, sample: SampleSet, region_order):
    date_idx = {pd.Timestamp(d).normalize(): i for i, d in enumerate(panel_dates)}
    region_idx = {r: i for i, r in enumerate(region_order)}
    out = np.full_like(sample.y, np.nan, dtype=np.float32)
    for i, (dt, reg) in enumerate(zip(sample.origin_dates, sample.regions)):
        key = pd.Timestamp(dt).normalize()
        if key not in date_idx or str(reg) not in region_idx:
            raise ValueError(f"Cannot align graph prediction: {key.date()}, {reg}")
        out[i] = panel_pred[date_idx[key], :, region_idx[str(reg)]]
    if not np.isfinite(out).all():
        raise ValueError("Graph baseline predictions do not cover every row")
    return np.clip(out, 0, None)


def _normalise_adjacency(A):
    A = np.maximum(np.asarray(A, dtype=np.float32), 0.0)
    A = (A + A.T) / 2.0 + np.eye(A.shape[0], dtype=np.float32)
    inv = np.diag(1.0 / np.sqrt(np.maximum(A.sum(axis=1), 1e-8)))
    return (inv @ A @ inv).astype(np.float32)


def build_hhs_geographic_adjacency(region_order, adjacency_csv=None):
    if adjacency_csv:
        matrix = pd.read_csv(adjacency_csv, index_col=0)
        matrix.index = matrix.index.astype(str).str.lower()
        matrix.columns = matrix.columns.astype(str).str.lower()
        missing = sorted((set(region_order) - set(matrix.index)) | (set(region_order) - set(matrix.columns)))
        if missing:
            raise ValueError(f"HHS adjacency CSV missing region labels: {missing}")
        A = matrix.loc[region_order, region_order].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.isfinite(A).all() or (A < 0).any() or not np.allclose(A, A.T, atol=1e-6):
            raise ValueError("HHS adjacency matrix must be finite, nonneg, symmetric")
        return _normalise_adjacency(A), "user_supplied_symmetric_HHS_region_adjacency"
    if not set(region_order).issubset(HHS_OFFICE_COORDS):
        raise ValueError("Automatic geo proxy is available only for hhs1-hhs10; supply --hhs-adjacency-csv")
    coords = np.asarray([HHS_OFFICE_COORDS[r] for r in region_order], dtype=float)
    lat1, lon1 = np.radians(coords[:, 0])[:, None], np.radians(coords[:, 1])[:, None]
    lat2, lon2 = lat1.T, lon1.T
    hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    dist = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    np.fill_diagonal(dist, np.inf)
    k = min(3, max(1, len(region_order) - 1))
    A = np.zeros_like(dist, dtype=float)
    nearest = np.partition(dist, k - 1, axis=1)[:, :k]
    sigma = max(float(np.median(nearest[np.isfinite(nearest)])), 1.0)
    for i in range(len(region_order)):
        for j in np.argsort(dist[i])[:k]:
            A[i, j] = np.exp(-dist[i, j] / sigma)
            A[j, i] = max(A[j, i], A[i, j])
    return _normalise_adjacency(A), "kNN_of_HHS_regional_office_coordinates_proxy"


def build_functional_adjacency(X_train_panel, feature_cols, top_k=3):
    if "ili_current" not in feature_cols:
        raise ValueError("Graph baseline requires the ili_current feature")
    j = feature_cols.index("ili_current")
    corr = np.nan_to_num(np.corrcoef(X_train_panel[:, -1, :, j], rowvar=False), nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.abs(corr)
    np.fill_diagonal(weights, 0.0)
    k = min(int(top_k), max(1, weights.shape[0] - 1))
    A = np.zeros_like(weights)
    for i in range(weights.shape[0]):
        for j2 in np.argsort(weights[i])[-k:]:
            if weights[i, j2] > 0:
                A[i, j2] = weights[i, j2]
                A[j2, i] = max(A[j2, i], A[i, j2])
    return _normalise_adjacency(A)


def build_dual_topology_graph_tcn(seq_len, n_regions, n_features, horizon, A_geo, A_func):
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for the graph-temporal benchmark")
    inp = Input((seq_len, n_regions, n_features), name="regional_history")
    padded = layers.ZeroPadding2D(padding=((2, 0), (0, 0)))(inp)
    content = layers.Conv2D(32, (3, 1), padding="valid", activation="tanh")(padded)
    gate = layers.Conv2D(32, (3, 1), padding="valid", activation="sigmoid")(padded)
    temporal = layers.Multiply()([content, gate])
    ag, af = tf.constant(A_geo, dtype=tf.float32), tf.constant(A_func, dtype=tf.float32)
    geo = layers.Lambda(lambda z: tf.einsum("ij,btjc->btic", ag, z), name="geographic_graph_aggregation")(temporal)
    func = layers.Lambda(lambda z: tf.einsum("ij,btjc->btic", af, z), name="functional_graph_aggregation")(temporal)
    fused = layers.Conv2D(64, (1, 1), padding="same", activation="gelu")(layers.Concatenate(axis=-1)([temporal, geo, func]))
    fused = layers.Add()([fused, layers.Conv2D(64, (1, 1), padding="same")(temporal)])
    padded2 = layers.ZeroPadding2D(padding=((4, 0), (0, 0)))(fused)
    temporal2 = layers.Conv2D(64, (3, 1), padding="valid", dilation_rate=(2, 1), activation="gelu")(padded2)
    temporal2 = layers.LayerNormalization()(temporal2)
    pooled = layers.Lambda(lambda z: tf.reduce_mean(z, axis=1), name="temporal_average_per_region")(temporal2)
    per_region = layers.TimeDistributed(layers.Dense(64, activation="gelu"))(pooled)
    per_region = layers.TimeDistributed(layers.Dense(horizon))(per_region)
    out = layers.Permute((2, 1), name="horizon_by_region_output")(per_region)
    model = Model(inp, out, name="HHS_DualTopology_Graph_TCN")
    model.compile(Adam(learning_rate=7e-4, clipnorm=1.0), loss=tf.keras.losses.Huber(), metrics=["mae"])
    return model


def train_graph_temporal_baseline(train, val, test, feature_cols, args, seed, output_tables, anchor: LevelAnchor):
    region_order = sorted(pd.unique(train.regions).astype(str).tolist())
    if set(region_order) != {f"hhs{i}" for i in range(1, 11)}:
        print("Graph-TCN benchmark skipped: requires the complete hhs1-hhs10 panel.")
        return None
    Xtr, ytr, _ = panelise_sample_set(train, region_order)
    Xv, yv, dv = panelise_sample_set(val, region_order)
    Xte, _, dte = panelise_sample_set(test, region_order)
    A_geo, geo_description = build_hhs_geographic_adjacency(region_order, args.hhs_adjacency_csv)
    A_func = build_functional_adjacency(Xtr, feature_cols, top_k=3)
    atr, av, ate = anchor.panel(Xtr)[:, None, :], anchor.panel(Xv)[:, None, :], anchor.panel(Xte)[:, None, :]
    set_seed(seed + 7907)
    model = build_dual_topology_graph_tcn(Xtr.shape[1], Xtr.shape[2], Xtr.shape[3], ytr.shape[1], A_geo, A_func)
    cbs = [EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=0),
           ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=6, min_lr=1e-5, verbose=0)]
    legacy = bool(getattr(args, "legacy_graph_training", False))
    dtr, dva = ytr - atr, yv - av
    scale = 1.0 if legacy else max(float(np.subtract(*np.percentile(dtr, [75, 25]))), 1e-6)   # train-only
    t0 = time.perf_counter()
    model.fit(Xtr, dtr / scale, validation_data=(Xv, dva / scale), epochs=args.epochs, batch_size=args.batch_size,
              shuffle=not legacy, verbose=0, callbacks=cbs)
    fit_seconds = time.perf_counter() - t0
    pred_val = panel_predictions_to_rows(model.predict(Xv, verbose=0) * scale + av, dv, val, region_order)
    pred_test = panel_predictions_to_rows(model.predict(Xte, verbose=0) * scale + ate, dte, test, region_order)
    meta = {"model_name": "DualTopology-STGCN (adapted)",
            "implementation_note": "adaptation inspired by recent multi-region ILI GNN work; not an exact reproduction",
            "regions": region_order, "geographic_topology": geo_description,
            "functional_topology": "absolute Pearson correlation of training-only ili_current; symmetric top-3 graph",
            "target_mode": "delta" if anchor.enabled else "level",
            "trainable_parameters": int(model.count_params()), "fit_seconds": float(fit_seconds)}
    with open(output_tables / "graph_temporal_baseline_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  DualTopology-STGCN (adapted) val RMSE={compute_metrics(val.y, pred_val)['rmse']:.4f} "
          f"test RMSE={compute_metrics(test.y, pred_test)['rmse']:.4f}; params={model.count_params():,}")
    return {"validation": pred_val, "test": pred_test}


# =============================================================================
# 6. FEATURE-GROUP SELECTION (validation), FUSION (horizon-aware), INTERVALS
# =============================================================================
def select_feature_group(tr: SampleSet, va: SampleSet, te: SampleSet, keep: List[str], anchor: LevelAnchor,
                         requested: str = "auto") -> Tuple[str, pd.DataFrame]:
    """Ridge (train-only fit) per feature group; the group is CHOSEN BY VALIDATION RMSE. Test is a diagnostic."""
    rows, seen = [], {}
    for group in FEATURE_GROUPS:
        cols = select_group_columns(keep, group)
        if not cols:
            continue
        key = tuple(cols)
        if key in seen:
            rows.append({"feature_group": group, "n_features": len(cols), "duplicate_of": seen[key]})
            continue
        seen[key] = group
        idx = [keep.index(c) for c in cols]
        xtr = flatten(tr.X[:, :, idx])
        sc = RobustScaler().fit(xtr)
        model = Ridge(alpha=10.0).fit(sc.transform(xtr), tr.y - anchor(tr.X))
        pv = np.clip(model.predict(sc.transform(flatten(va.X[:, :, idx]))) + anchor(va.X), 0, None)
        pt = np.clip(model.predict(sc.transform(flatten(te.X[:, :, idx]))) + anchor(te.X), 0, None)
        rows.append({"feature_group": group, "n_features": len(cols),
                     "validation_rmse": compute_metrics(va.y, pv)["rmse"],
                     "validation_mae": compute_metrics(va.y, pv)["mae"],
                     "test_rmse": compute_metrics(te.y, pt)["rmse"], "test_role": "diagnostic only"})
    df = pd.DataFrame(rows)
    ok = df.dropna(subset=["validation_rmse"])
    if ok.empty:
        raise RuntimeError("No feature group could be evaluated.")
    if requested == "auto":
        chosen = str(ok.sort_values(["validation_rmse", "n_features"]).iloc[0].feature_group)
    else:
        if requested not in FEATURE_GROUPS:
            raise ValueError(f"Unknown --feature-set {requested!r}")
        chosen = requested
        dup = df.loc[df.feature_group == requested, "duplicate_of"]
        if len(dup) and isinstance(dup.iloc[0], str):
            chosen = str(dup.iloc[0])
        if chosen not in set(ok.feature_group):
            raise ValueError(f"Feature group {requested!r} has no usable columns in this dataset.")
    df["selected"] = df.feature_group == chosen
    df["selection_rule"] = "lowest validation RMSE (Ridge)" if requested == "auto" else f"user-specified: {requested}"
    return chosen, df


def fit_simplex_weights(ex: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> np.ndarray:
    """Per-horizon non-negative weights summing to 1 (MSE + shrinkage towards uniform)."""
    n, h, m = ex.shape
    W = np.zeros((h, m))
    for j in range(h):
        A, b = ex[:, j, :], y[:, j]

        def obj(w, A=A, b=b):
            r = A @ w - b
            return float(np.mean(r * r) + l2 * np.sum((w - 1.0 / m) ** 2))

        def grad(w, A=A, b=b):
            return 2 * A.T @ (A @ w - b) / len(b) + 2 * l2 * (w - 1.0 / m)

        res = minimize(obj, np.ones(m) / m, jac=grad, method="SLSQP", bounds=[(0, 1)] * m,
                       constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1, "jac": lambda w: np.ones(m)}],
                       options={"maxiter": 300})
        w = np.clip(res.x if res.success else np.ones(m) / m, 0, None)
        W[j] = w / max(w.sum(), 1e-12)
    return W


def blocked_date_folds(origin_dates, n_folds: int, embargo_weeks: int):
    od = pd.to_datetime(origin_dates).normalize().to_numpy()
    uniq = np.array(sorted(pd.unique(od)))
    gap = np.timedelta64(7 * max(0, int(embargo_weeks)), "D")
    folds = []
    for ch in np.array_split(np.arange(len(uniq)), n_folds):
        if len(ch) == 0:
            continue
        lo, hi = uniq[ch[0]], uniq[ch[-1]]
        te = np.flatnonzero((od >= lo) & (od <= hi))
        tr = np.flatnonzero((od < lo - gap) | (od > hi + gap))
        folds.append((tr, te))
    return folds


class StackingFusion:
    """Per-horizon simplex stacking with optional SHRINKAGE toward an anchor expert.

    W_final = (1 - lam) * W_simplex + lam * e_anchor,   lam in [0, 1).
    The anchor = the expert with the lowest RMSE on the TRAINING part of the validation period (inside every
    blocked-CV fold), so no held-out fold is used to pick it. lam = 0 reproduces the v13.0 stacking exactly.
    lam is chosen together with the expert set by blocked-CV on validation; the test set is never used."""

    def __init__(self, horizon: int, n_folds: int = 4, l2: float = 1e-3, lam: float = 0.0):
        self.horizon, self.n_folds, self.l2 = int(horizon), int(n_folds), float(l2)
        self.lam = float(lam)
        self.names: List[str] = []
        self.W: Optional[np.ndarray] = None
        self.anchor_idx: Optional[int] = None
        self.oof: Optional[np.ndarray] = None
        self.oof_mask: Optional[np.ndarray] = None
        self.cv_rmse = np.nan
        self.cv_rmse_by_h = np.full(self.horizon, np.nan)
        self.cv_fold_rmse: List[float] = []

    @staticmethod
    def _anchor_index(ex: np.ndarray, y: np.ndarray) -> int:
        err = np.sqrt(np.mean((ex - y[:, :, None]) ** 2, axis=(0, 1)))
        return int(np.argmin(err))

    def _shrink(self, W: np.ndarray, anchor: int) -> np.ndarray:
        if self.lam <= 0:
            return W
        e = np.zeros(W.shape[1])
        e[anchor] = 1.0
        return (1.0 - self.lam) * W + self.lam * e[None, :]

    def fit(self, pred_val: Dict[str, np.ndarray], y_val: np.ndarray, origin_dates):
        self.names = [n for n, p in pred_val.items() if np.asarray(p).shape == y_val.shape and np.isfinite(p).all()]
        if len(self.names) < 2:
            raise ValueError("Fusion needs at least two valid experts.")
        ex = np.stack([pred_val[n] for n in self.names], axis=-1)
        self.anchor_idx = self._anchor_index(ex, y_val)
        self.W = self._shrink(fit_simplex_weights(ex, y_val, self.l2), self.anchor_idx)
        oof = np.full(y_val.shape, np.nan)
        self.cv_fold_rmse = []
        for tr, te in blocked_date_folds(origin_dates, self.n_folds, max(0, self.horizon - 1)):
            if len(tr) < 30 or len(te) < 5:
                continue
            a_k = self._anchor_index(ex[tr], y_val[tr])
            Wk = self._shrink(fit_simplex_weights(ex[tr], y_val[tr], self.l2), a_k)
            oof[te] = np.einsum("nhm,hm->nh", ex[te], Wk)
            self.cv_fold_rmse.append(rmse_fast(y_val[te], oof[te]))
        self.oof_mask = np.isfinite(oof).all(axis=1)
        if self.oof_mask.sum() < 30:
            oof = np.einsum("nhm,hm->nh", ex, self.W)
            self.oof_mask = np.ones(len(oof), bool)
            print("  WARNING: blocked CV had too little data; falling back to in-sample validation fit.")
        self.oof = np.clip(oof, 0, None)
        m = self.oof_mask
        self.cv_rmse = rmse_fast(y_val[m], self.oof[m])
        self.cv_rmse_by_h = np.asarray([rmse_fast(y_val[m][:, j], self.oof[m][:, j]) for j in range(y_val.shape[1])])
        return self

    def predict(self, pred: Dict[str, np.ndarray]) -> np.ndarray:
        ex = np.stack([pred[n] for n in self.names], axis=-1)
        return np.clip(np.einsum("nhm,hm->nh", ex, self.W), 0, None)


FUSION_CONFIGS = {
    "E1_AF_LSTM_Ridge": ["HATCN-AF", "LSTM", "Ridge"],
    "E2_AF_LSTM_RF": ["HATCN-AF", "LSTM", "Random Forest"],
    "E3_AF_LSTM_Ridge_RF": ["HATCN-AF", "LSTM", "Ridge", "Random Forest"],
    "E4_AF_Ridge_RF_GB": ["HATCN-AF", "Ridge", "Random Forest", "Gradient Boosting"],
    "E5_AF_LSTM_Ridge_RF_GB": ["HATCN-AF", "LSTM", "Ridge", "Random Forest", "Gradient Boosting"],
    "E6_AF_LSTM_EN_RF": ["HATCN-AF", "LSTM", "ElasticNet", "Random Forest"],
    "E7_AF_LSTM_EN_RF_GB": ["HATCN-AF", "LSTM", "ElasticNet", "Random Forest", "Gradient Boosting"],
    "E8_AF_LSTM_Ridge_EN_RF_GB": ["HATCN-AF", "LSTM", "Ridge", "ElasticNet", "Random Forest", "Gradient Boosting"],
    "E9_AF_LSTM_RidgeLags_EN_RF_GB": ["HATCN-AF", "LSTM", RIDGE_LAGS, "ElasticNet", "Random Forest",
                                      "Gradient Boosting"],
    # v13: configurations that contain the residual expert HATCN-R (neural correction on a linear skeleton)
    "E10_R_EN": ["HATCN-R", "ElasticNet"],
    "E10b_R_Ridge": ["HATCN-R", "Ridge"],
    "E10c_R_RidgeLags": ["HATCN-R", RIDGE_LAGS],
    "E11_R_EN_RF": ["HATCN-R", "ElasticNet", "Random Forest"],
    "E12_R_RF_GB": ["HATCN-R", "Random Forest", "Gradient Boosting"],
    "E13_R_EN_RF_GB": ["HATCN-R", "ElasticNet", "Random Forest", "Gradient Boosting"],
    "E14_R_AF_EN_RF_GB": ["HATCN-R", "HATCN-AF", "ElasticNet", "Random Forest", "Gradient Boosting"],
    "E15_R_AF_LSTM_RidgeLags_EN_RF_GB": ["HATCN-R", "HATCN-AF", "LSTM", RIDGE_LAGS, "ElasticNet", "Random Forest",
                                         "Gradient Boosting"],
    # v13.2: configurations built on the tuned tree models
    "E16_RT_ET_R": ["HATCN-R", "Random Forest (tuned)", "Extra Trees (tuned)"],
    "E17_RT_ET_AF_EN": ["Random Forest (tuned)", "Extra Trees (tuned)", "HATCN-AF", "ElasticNet"],
    "E18_RT_R_Ridge": ["Random Forest (tuned)", "HATCN-R", "Ridge"],
}


def _pick_config(cv: Dict[str, float], fusions: Dict[str, StackingFusion], tol: float) -> str:
    """Lowest CV RMSE; among candidates within `tol` (relative) of the best, prefer FEWER experts, then MORE
    shrinkage (the more stable weight vector)."""
    best = min(cv.values())
    cand = [n for n, v in cv.items() if v <= best * (1.0 + tol)]
    cand.sort(key=lambda n: (len(fusions[n].names), -fusions[n].lam, cv[n]))
    return cand[0]


def choose_configs(fusions: Dict[str, StackingFusion], mode: str, tol: float, horizon: int) -> List[str]:
    if mode == "global":
        pick = _pick_config({n: f.cv_rmse for n, f in fusions.items()}, fusions, tol)
        return [pick] * horizon
    return [_pick_config({n: float(f.cv_rmse_by_h[j]) for n, f in fusions.items()}, fusions, tol)
            for j in range(horizon)]


class ComposedFusion:
    """Horizon-aware ensemble: horizon j uses the weights of the configuration chosen for that horizon."""

    def __init__(self, fusions: Dict[str, StackingFusion], choice: List[str]):
        self.fusions, self.choice = fusions, list(choice)
        used = sorted(set(self.choice))
        self.members = sorted({e for n in used for e in fusions[n].names})
        self.oof_mask = fusions[used[0]].oof_mask
        self.n_weights = int(sum(len(fusions[n].names) for n in self.choice))

    def oof(self) -> np.ndarray:
        first = self.fusions[self.choice[0]].oof
        out = np.zeros_like(first)
        for j, n in enumerate(self.choice):
            out[:, j] = self.fusions[n].oof[:, j]
        return out

    def predict(self, pred: Dict[str, np.ndarray]) -> np.ndarray:
        cache, cols = {}, []
        for j, n in enumerate(self.choice):
            if n not in cache:
                cache[n] = self.fusions[n].predict({e: pred[e] for e in self.fusions[n].names})
            cols.append(cache[n][:, j])
        return np.clip(np.stack(cols, axis=1), 0, None)

    def weights_table(self) -> pd.DataFrame:
        rows = []
        for j, n in enumerate(self.choice):
            f = self.fusions[n]
            for k, e in enumerate(f.names):
                rows.append({"horizon": j + 1, "configuration": n, "expert": e, "weight": float(f.W[j, k])})
        return pd.DataFrame(rows)


def build_fusion_suite(all_pred, y_val, val_origin_dates, test_y, args):
    """Fit every candidate configuration; return fusion objects and diagnostics (test only as a diagnostic)."""
    configs = dict(FUSION_CONFIGS)
    if args.exclude_gb_from_fusion:
        configs = {k: v for k, v in configs.items() if "Gradient Boosting" not in v}
    lams = list(getattr(args, "lam_grid", [0.0]))
    objs, cfg_rows, test_rows, fold_rows = {}, [], [], []
    candidates = []
    for cname, experts in configs.items():
        if not all(all_pred.get(n, {}).get("validation") is not None and all_pred.get(n, {}).get("test") is not None
                   for n in experts):
            continue
        for lam in lams:
            candidates.append((f"{cname}|lam={lam:g}" if len(lams) > 1 else cname, experts, lam))
    for name, experts, lam in candidates:
        fz = StackingFusion(args.horizon, args.fusion_folds, lam=lam).fit(
            {n: all_pred[n]["validation"] for n in experts}, y_val, val_origin_dates)
        objs[name] = fz
        tp = fz.predict({n: all_pred[n]["test"] for n in fz.names})
        has_gb = "Gradient Boosting" in fz.names
        row = {"configuration": name, "experts": ";".join(fz.names), "n_experts": len(fz.names),
               "shrink_lambda": lam, "anchor_expert": fz.names[fz.anchor_idx],
               "includes_gradient_boosting": has_gb, "validation_blocked_cv_rmse": fz.cv_rmse,
               "cv_fold_rmse_sd": float(np.std(fz.cv_fold_rmse)) if fz.cv_fold_rmse else np.nan}
        for j, v in enumerate(fz.cv_rmse_by_h):
            row[f"cv_rmse_h{j + 1}"] = float(v)
        cfg_rows.append(row)
        for k, r in enumerate(fz.cv_fold_rmse):
            fold_rows.append({"configuration": name, "fold": k + 1, "rmse": r})
        test_rows.append({"configuration": name, "includes_gradient_boosting": has_gb, **compute_metrics(test_y, tp),
                          "role": "diagnostic only; never used for selection"})
        print(f"  {name:32s} CV-val RMSE={fz.cv_rmse:.4f}  test RMSE={compute_metrics(test_y, tp)['rmse']:.4f}")
    return objs, pd.DataFrame(cfg_rows), pd.DataFrame(test_rows), pd.DataFrame(fold_rows)


def make_ensemble_variants(objs: Dict[str, StackingFusion], args) -> Dict[str, ComposedFusion]:
    variants: Dict[str, ComposedFusion] = {}
    if not objs:
        return variants
    pool_nogb = {n: f for n, f in objs.items() if "Gradient Boosting" not in f.names}
    variants["HATCN-Ensemble"] = ComposedFusion(
        objs, choose_configs(objs, args.fusion_select, args.fusion_tie_tol, args.horizon))
    if pool_nogb and set(pool_nogb) != set(objs):
        variants["HATCN-Ensemble (no GB)"] = ComposedFusion(
            pool_nogb, choose_configs(pool_nogb, args.fusion_select, args.fusion_tie_tol, args.horizon))
    if args.fusion_select == "per_horizon":
        g = ComposedFusion(objs, choose_configs(objs, "global", args.fusion_tie_tol, args.horizon))
        if g.choice != variants["HATCN-Ensemble"].choice:
            variants["HATCN-Ensemble (single config)"] = g
    return variants


def conformal_quantiles(y, p, scale_mode="relative", floor=0.5, alpha=0.05):
    scale = (np.clip(p, 0, None) + floor) if scale_mode == "relative" else np.ones_like(p)
    r = np.abs(y - p) / scale
    q = []
    for j in range(y.shape[1]):
        v = np.sort(r[:, j])
        rank = min(len(v) - 1, max(0, int(np.ceil((len(v) + 1) * (1 - alpha))) - 1))
        q.append(float(v[rank]))
    return np.asarray(q)


def interval_bounds(p, q, scale_mode="relative", floor=0.5):
    scale = (np.clip(p, 0, None) + floor) if scale_mode == "relative" else np.ones_like(p)
    return np.clip(p - q[None, :] * scale, 0, None), p + q[None, :] * scale


def interval_metrics(y, p, q, scale_mode="relative", floor=0.5):
    lo, hi = interval_bounds(p, q, scale_mode, floor)
    rows = []
    for j in range(y.shape[1]):
        yy, ll, uu = y[:, j], lo[:, j], hi[:, j]
        score = (uu - ll) + (2 / .05) * (ll - yy) * (yy < ll) + (2 / .05) * (yy - uu) * (yy > uu)
        rows.append({"horizon": j + 1, "nominal_coverage": .95, "PICP": float(np.mean((yy >= ll) & (yy <= uu))),
                     "mean_interval_width": float(np.mean(uu - ll)), "mean_interval_score": float(np.mean(score))})
    return pd.DataFrame(rows)


# =============================================================================
# 7. STRESS TESTS (observation level), SUBGROUPS, SEASON PHASE, OUTPUT TABLES
# =============================================================================
def perturbed_feature_table(ctx: Dict[str, Any], rate: float, seed: int) -> pd.DataFrame:
    """Randomly drop weekly reports after the validation cut and fill them by last-observation-carried-forward.
    Targets (ili_percent) are restored from the original table so that only the INPUTS are perturbed."""
    df = ctx["df"].copy()
    rng = np.random.default_rng(seed)
    mask = (pd.to_datetime(df.date) > ctx["cuts"][1]).to_numpy() & (rng.random(len(df)) < rate)
    df.loc[mask, "ili_percent"] = np.nan
    df["ili_percent"] = df.groupby("region")["ili_percent"].ffill()
    feats, _ = build_features(df)
    base = ctx["features"]
    if (len(feats) != len(base) or not (feats.date.values == base.date.values).all()
            or not (feats.region.values == base.region.values).all()):
        raise RuntimeError("Perturbed feature table is not aligned with the original table.")
    feats["ili_percent"] = base["ili_percent"].values
    return feats


def rebuilt_scaled_windows(ctx: Dict[str, Any], table: pd.DataFrame, extra_delay: int):
    splits, _, _ = make_temporal_samples(table, ctx["all_columns"], ctx["seq_len"], ctx["horizon"], ctx["cuts"],
                                         ctx["base_delay"] + int(extra_delay), ctx["region_delays"], verbose=False)
    t2 = splits["test"]
    ri, ni = align_to_reference(ctx["test"], t2)
    X2 = t2.X[ni][:, :, ctx["ix_final"]]
    return ctx["prep"].transform(X2), ri


def run_input_robustness(ctx, members: Dict[str, Any], fused: Dict[str, ComposedFusion], report_members: List[str],
                         output_tables: Path, seed: int):
    """Identical perturbed inputs for every model. Missing weeks: LOCF-filled; extra delay: re-windowed inputs."""
    test = ctx["test"]
    prep = ctx["prep"]
    keep = ctx["keep"]
    n = len(test.y)
    scen = [("clean", "no perturbation", prep.transform(test.X), np.arange(n))]
    notes = []
    if ctx["features"] is not None:
        for rate in [.10, .20, .30]:
            try:
                tab = perturbed_feature_table(ctx, rate, seed + int(rate * 100))
                X2, ri = rebuilt_scaled_windows(ctx, tab, 0)
                scen.append((f"random_missing_{int(rate * 100)}pct",
                             "random missing weekly reports after the validation cut, LOCF-filled", X2, ri))
            except Exception as e:
                notes.append(f"missing {rate}: {e}")
        for d in [1, 2, 3]:
            try:
                X2, ri = rebuilt_scaled_windows(ctx, ctx["features"], d)
                scen.append((f"extra_reporting_delay_{d}_weeks",
                             "inputs re-windowed to end d weeks earlier (operational delay, no imputation)", X2, ri))
            except Exception as e:
                notes.append(f"delay {d}: {e}")
        if ctx.get("nowcast", True):
            try:
                from nowcast import nowcast_scaled_windows
                for d in [1, 2, 3]:
                    X2, ri = nowcast_scaled_windows(sys.modules[__name__], ctx, d)
                    scen.append((f"extra_reporting_delay_{d}_weeks+nowcast",
                                 "same delay; the unreported weeks are nowcast (ridge fitted on training data only)",
                                 X2, ri))
            except Exception as e:
                notes.append(f"nowcast: {type(e).__name__}: {e}")
    else:
        notes.append("vintage mode: observation-level missingness/delay tests skipped (use the archive's real lags)")
    level_idx = [i for i, c in enumerate(keep) if c.startswith(("ili_current", "ili_lag_", "rolling_mean_"))]
    for up in [.10, .20]:
        d = test.X.copy()
        for j in level_idx:
            d[:, -min(4, d.shape[1]):, j] *= (1.0 + up)
        scen.append((f"recent_ili_input_uplift_{int(up * 100)}pct", "level-shift sensitivity (last 4 input weeks)",
                     prep.transform(d), np.arange(n)))
    needed = sorted(set(report_members) | {e for fz in fused.values() for e in fz.members})
    clean_cache = {m: members[m](scen[0][2]) for m in needed}
    clean_preds = {m: clean_cache[m] for m in report_members}
    for fname, fz in fused.items():
        clean_preds[fname] = fz.predict(clean_cache)
    rows = []
    for name, note, X2, ri in scen:
        cache = clean_cache if name == "clean" else {m: members[m](X2) for m in needed}
        preds = {m: cache[m] for m in report_members}
        for fname, fz in fused.items():
            preds[fname] = fz.predict(cache)
        y = test.y[ri]
        for mname, p in preds.items():
            r = rmse_fast(y, p)
            r0 = rmse_fast(y, clean_preds[mname][ri])
            rows.append({"scenario": name, "interpretation": note, "model": mname, "n_windows": int(len(ri)),
                         **compute_metrics(y, p), "rmse_clean_same_rows": r0,
                         "rmse_change_pct_vs_clean": 100 * (r - r0) / max(r0, 1e-12)})
    out = pd.DataFrame(rows)
    out.to_csv(output_tables / "missingness_reporting_delay_stress.csv", index=False)
    if notes:
        (output_tables / "stress_test_notes.txt").write_text("\n".join(notes))
    return out


def shift_subgroup_metrics(train, test, feature_cols, preds: Dict[str, np.ndarray], output_tables: Path):
    rows = []
    q90 = float(np.quantile(train.y.reshape(-1), .90))
    peak = np.any(test.y >= q90, axis=1)
    thr, high = np.nan, None
    if "diff_1" in feature_cols:
        j = feature_cols.index("diff_1")
        tc = np.abs(train.X[:, -1, j])
        tc = tc[np.isfinite(tc)]
        thr = float(np.quantile(tc, .90)) if len(tc) else np.nan
        high = np.abs(test.X[:, -1, j]) >= thr
    for mname, pred in preds.items():
        groups = [("all", np.ones(len(test.y), bool))]
        if high is not None:
            groups += [("high_change_using_train_p90", high), ("remaining", ~high)]
        groups += [("test_windows_with_peak_target_using_train_p90", peak)]
        for gname, mask in groups:
            if mask.sum() >= 5:
                rows.append({"model": mname, "subgroup": gname, "n_samples": int(mask.sum()),
                             "train_defined_threshold": thr if "change" in gname else q90,
                             **compute_metrics(test.y[mask], pred[mask])})
    pd.DataFrame(rows).to_csv(output_tables / "abrupt_change_subgroup.csv", index=False)


def season_phase_metrics(test: SampleSet, preds: Dict[str, np.ndarray], output_tables: Path) -> pd.DataFrame:
    """In-season = target MMWR/ISO weeks 40-52 and 1-20; off-season otherwise (metrics over target elements)."""
    if test.target_weeks is None:
        return pd.DataFrame()
    tw = np.asarray(test.target_weeks)
    in_season = (tw >= 40) | (tw <= 20)
    rows = []
    for mname, p in preds.items():
        for phase, mask in [("in_season_wk40_to_wk20", in_season), ("off_season_wk21_to_wk39", ~in_season)]:
            if mask.sum() >= 5:
                rows.append({"model": mname, "phase": phase, "n_target_values": int(mask.sum()),
                             **compute_metrics(test.y[mask], p[mask])})
    out = pd.DataFrame(rows)
    out.to_csv(output_tables / "season_phase_metrics.csv", index=False)
    return out


def save_predictions(path: Path, predictions, test: SampleSet):
    rows = []
    for name, p in predictions.items():
        for i in range(len(test.y)):
            for h in range(test.y.shape[1]):
                rows.append((name, test.regions[i], pd.Timestamp(test.origin_dates[i]),
                             pd.Timestamp(test.target_dates[i, h]), h + 1, test.y[i, h], p[i, h]))
    pd.DataFrame(rows, columns=["model", "region", "forecast_origin", "target_date", "horizon", "actual",
                                "prediction"]).to_csv(path / "test_predictions_long.csv", index=False)


def save_prediction_arrays(path: Path, all_pred, val: "SampleSet", test: "SampleSet") -> None:
    """Validation and test predictions of every model (ensembles: out-of-fold on validation, NaN where undefined)."""
    names = [n for n, v in all_pred.items() if v.get("validation") is not None and v.get("test") is not None]
    arrays = {"model_names": np.array(names)}
    for i, n in enumerate(names):
        arrays[f"val_{i}"] = np.asarray(all_pred[n]["validation"], np.float32)
        arrays[f"test_{i}"] = np.asarray(all_pred[n]["test"], np.float32)
    for tag, s in (("val", val), ("test", test)):
        arrays[f"{tag}_y"] = s.y
        arrays[f"{tag}_origin"] = s.origin_dates
        arrays[f"{tag}_target"] = s.target_dates
        arrays[f"{tag}_region"] = s.regions.astype(str)
        arrays[f"{tag}_week"] = s.target_weeks
    np.savez_compressed(path, **arrays)


def save_data_quality_audit(df: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    for region, g in df.groupby("region", sort=True):
        row = {"region": str(region), "n_calendar_weeks": int(len(g)), "first_week": str(g.date.min().date()),
               "last_week": str(g.date.max().date()), "ili_missing_fraction": float(g.ili_percent.isna().mean())}
        for c in ENV_COLUMNS:
            if c in g:
                row[f"{c}_missing_fraction"] = float(pd.to_numeric(g[c], errors="coerce").isna().mean())
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "data_quality_audit.csv", index=False)


def estimate_model_complexity(model_obj: Any) -> Tuple[float, str]:
    if isinstance(model_obj, ResidualExpert) and model_obj.model is not None:
        lin, _ = estimate_model_complexity(model_obj.base)
        return float(model_obj.model.count_params() * len(model_obj.models) + (0 if not np.isfinite(lin) else lin)), \
            "trainable_parameters_plus_linear_skeleton"
    if isinstance(model_obj, NeuralForecastModel) and model_obj.model is not None:
        return float(model_obj.model.count_params() * len(model_obj.models)), "trainable_parameters"
    if isinstance(model_obj, ClassicalBundle):
        m = model_obj.model
        if hasattr(m, "coef_"):
            return float(np.asarray(m.coef_).size + np.asarray(getattr(m, "intercept_", [])).size), "linear_coefficients"
        if hasattr(m, "estimators_"):
            est = np.asarray(m.estimators_, dtype=object).ravel()
            coef = sum(int(np.asarray(e.coef_).size + np.asarray(getattr(e, "intercept_", [])).size)
                       for e in est if hasattr(e, "coef_"))
            if coef:
                return float(coef), "linear_coefficients"
            nodes = sum(int(e.tree_.node_count) for e in est if hasattr(e, "tree_"))
            if nodes:
                return float(nodes), "tree_nodes"
            nested = 0
            for sub in est:
                if hasattr(sub, "estimators_"):
                    nested += sum(int(t.tree_.node_count) for t in np.asarray(sub.estimators_, dtype=object).ravel()
                                  if hasattr(t, "tree_"))
            if nested:
                return float(nested), "tree_nodes"
    return np.nan, "not_comparable_or_unavailable"


def save_inference_profile(path, test_raw, test_scaled, classical_bundles, neural_models, persistence, climatology,
                           fused: Dict[str, ComposedFusion], member_test_preds: Dict[str, np.ndarray]):
    rows, predictors = [], {}
    for n, b in classical_bundles.items():
        predictors[n] = (lambda b=b: b.predict(test_scaled.X), b, b.fit_seconds)
    for n, m in neural_models.items():
        predictors[n] = (lambda m=m: m.predict(test_scaled.X), m, m.fit_seconds)
    predictors["FluSight-style persistence (proxy)"] = (lambda: persistence.predict(test_raw), persistence, np.nan)
    predictors["Seasonal climatology"] = (lambda: climatology.predict(test_raw), climatology, np.nan)
    for name, (fn, obj, fit_seconds) in predictors.items():
        fn()
        el = []
        for _ in range(3):
            t0 = time.perf_counter()
            fn()
            el.append(time.perf_counter() - t0)
        count, kind = estimate_model_complexity(obj)
        rows.append({"model": name, "complexity_count": count, "complexity_count_type": kind,
                     "fit_seconds": fit_seconds, "inference_ms_per_sample": 1000 * np.median(el) / max(len(test_raw.y), 1)})
    for fname, fz in fused.items():
        el = []
        for _ in range(3):
            t0 = time.perf_counter()
            fz.predict(member_test_preds)
            el.append(time.perf_counter() - t0)
        fit_total = float(sum(
            (classical_bundles[e].fit_seconds if e in classical_bundles else neural_models[e].fit_seconds)
            for e in fz.members if (e in classical_bundles or e in neural_models)))
        rows.append({"model": f"{fname} fusion layer", "complexity_count": float(fz.n_weights),
                     "complexity_count_type": "simplex_weights", "fit_seconds": fit_total,
                     "inference_ms_per_sample": 1000 * np.median(el) / max(len(test_raw.y), 1)})
    pd.DataFrame(rows).to_csv(path / "model_complexity_and_runtime.csv", index=False)


# =============================================================================
# 5C. HATCN-R : NEURAL RESIDUAL EXPERT ON A LINEAR SKELETON  (new in v13)
# =============================================================================
# Why this design (all of it follows from measured v12 weaknesses, not from a hope):
#   * A tiny linear model (ElasticNet / Ridge on lags) matches or beats every deep model on this data, so a
#     network that must re-learn the linear AR structure from 4k samples wastes capacity and overfits.
#   * HATCN-R therefore *starts at* the best linear model (chosen on VALIDATION) and learns only a correction
#     on top of it with the multi-scale dilated-conv + relative-bias-attention backbone (HATCN-AF trunk).
#   * The correction is trained on OUT-OF-FOLD linear predictions (blocked, date-grouped, horizon embargo), so the
#     residual the network sees is an honest out-of-sample residual rather than an in-sample one that is too small.
#   * MSE loss (matches RMSE) instead of Huber, which down-weights exactly the epidemic peaks that all v12
#     models under-predicted; output layer is initialised ~0 so early stopping can only move away from the
#     linear skeleton when that helps the internal early-stopping block.
class ResidualExpert:
    def __init__(self, base_name: str, base_bundle: "ClassicalBundle", anchor: LevelAnchor, n_restarts: int = 1,
                 n_oof_folds: int = 5):
        self.base_name, self.base, self.anchor = base_name, base_bundle, anchor
        self.n_restarts, self.n_oof_folds = max(1, int(n_restarts)), int(n_oof_folds)
        self.nf: Optional[NeuralForecastModel] = None
        self.fit_seconds = np.nan
        self.models: List[Any] = []
        self.model = None

    def _oof_base(self, train: SampleSet, horizon: int) -> np.ndarray:
        from sklearn.base import clone
        b = self.base
        X = train.X if b.col_idx is None else train.X[:, :, b.col_idx]
        xf = flatten(X)
        xs = b.scaler.transform(xf) if b.uses_scaler else xf
        a = self.anchor(train.X)
        yd = train.y - a
        out = np.full(train.y.shape, np.nan)
        for tr, te in blocked_date_folds(train.origin_dates, self.n_oof_folds, max(0, horizon - 1)):
            if len(tr) < 50 or len(te) == 0:
                continue
            m = clone(b.model).fit(xs[tr], yd[tr])
            out[te] = np.clip(m.predict(xs[te]) + a[te], 0, None)
        bad = ~np.isfinite(out).all(axis=1)
        if bad.any():
            out[bad] = b.predict(train.X[bad])
        return out

    def fit(self, train: SampleSet, epochs: int, batch_size: int, seed: int):
        t0 = time.perf_counter()
        horizon = train.y.shape[1]
        base_oof = self._oof_base(train, horizon)
        self.nf = NeuralForecastModel("residual", LevelAnchor(False), self.n_restarts)
        self.nf.fit(train.X, train.y - base_oof, epochs, batch_size, seed, train.origin_dates)
        self.models, self.model = self.nf.models, self.nf.model
        self.fit_seconds = time.perf_counter() - t0 + float(getattr(self.base, "fit_seconds", 0.0))
        return self

    def correction(self, X) -> np.ndarray:
        return self.nf.predict(X, clip=False)

    def predict(self, X) -> np.ndarray:
        return np.clip(self.base.predict(X) + self.correction(X), 0, None)


def choose_residual_base(all_pred: Dict[str, Dict[str, np.ndarray]], y_val: np.ndarray) -> Optional[str]:
    """Linear skeleton = the linear model with the lowest VALIDATION RMSE (test is never consulted)."""
    cand = [n for n in ("ElasticNet", RIDGE_LAGS, "Ridge") if n in all_pred and all_pred[n].get("validation") is not None]
    if not cand:
        return None
    return min(cand, key=lambda n: rmse_fast(y_val, all_pred[n]["validation"]))


def train_residual_expert(tr: SampleSet, va: SampleSet, te: SampleSet, c_bundles, all_pred, anchor, args, seed):
    base_name = choose_residual_base(all_pred, va.y)
    if base_name is None:
        return None
    ex = ResidualExpert(base_name, c_bundles[base_name], anchor, args.nn_restarts, args.residual_oof_folds)
    ex.fit(tr, args.epochs, args.batch_size, seed)
    pv, pt = ex.predict(va.X), ex.predict(te.X)
    corr_val = ex.correction(va.X)
    info = {"model": "HATCN-R", "linear_skeleton": base_name,
            "validation_rmse": compute_metrics(va.y, pv)["rmse"],
            "skeleton_validation_rmse": compute_metrics(va.y, all_pred[base_name]["validation"])["rmse"],
            "mean_abs_correction_validation": float(np.mean(np.abs(corr_val))),
            **{f"test_{k}": v for k, v in compute_metrics(te.y, pt).items()},
            "skeleton_test_rmse_diagnostic": compute_metrics(te.y, all_pred[base_name]["test"])["rmse"],
            "parameters": int(ex.model.count_params())}
    print(f"  HATCN-R on {base_name:18s} val RMSE={info['validation_rmse']:.4f} "
          f"(skeleton {info['skeleton_validation_rmse']:.4f})  test RMSE={info['test_rmse']:.4f} "
          f"(skeleton {info['skeleton_test_rmse_diagnostic']:.4f})")
    return ex, {"validation": pv, "test": pt}, info


# =============================================================================
# 5D. TUNED TREE FAMILIES (v13.2): Random Forest and Extra Trees, tuned on VALIDATION
# =============================================================================
# The tuned RF is a BASELINE in its own right (same tuning budget is given to every tree model), and it is also an
# expert in the ensemble. Hyper-parameters are chosen on the validation period only; the test set is never used.
# Caveat (stated in the paper): the validation period is also used for fusion weights, so validation-based
# selection is slightly optimistic for the ensemble; the paired test on the untouched test window is the verdict.
TREE_GRID = [{"max_depth": d, "min_samples_leaf": l, "max_features": f}
             for d in (8, 12, None) for l in (3, 8) for f in (0.33, 0.8)]


def tune_tree_family(family: str, train: SampleSet, val: SampleSet, anchor: LevelAnchor, seed: int,
                     tune_trees: int, final_trees: int, cpu_jobs: int):
    Cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
    Xtr, ytr = flatten(train.X), train.y - anchor(train.X)
    Xva = flatten(val.X)
    rows, best_r, best_g = [], np.inf, None
    for g in TREE_GRID:
        m = Cls(n_estimators=int(tune_trees), random_state=seed, n_jobs=cpu_jobs, **g)
        m.fit(Xtr, ytr)
        pv = np.clip(m.predict(Xva) + anchor(val.X), 0, None)
        r = float(rmse_fast(val.y, pv))
        rows.append({**g, "validation_rmse": r, "params": str(g)})
        if np.isfinite(r) and r < best_r:
            best_r, best_g = r, g
    final = Cls(n_estimators=int(final_trees), random_state=seed, n_jobs=cpu_jobs, **best_g).fit(Xtr, ytr)
    return final, rows, best_g


# =============================================================================
# 8. FIGURES (each wrapped so that a plotting problem never kills a run)
# =============================================================================
PALETTE = {"HATCN-Ensemble": "#d62728", "HATCN-Ensemble (no GB)": "#ff7f0e",
           "HATCN-Ensemble (single config)": "#e377c2", "Gradient Boosting": "#2ca02c", "Ridge": "#1f77b4",
           "Ridge (lags only)": "#17becf", "ElasticNet": "#bcbd22", "Random Forest": "#8c564b",
           "HATCN-AF": "#9467bd", "LSTM": "#7f7f7f", "DualTopology-STGCN (adapted)": "#aec7e8",
           "FluSight-style persistence (proxy)": "#333333", "Seasonal climatology": "#999999"}


def color_for(name: str) -> str:
    if name in PALETTE:
        return PALETTE[name]
    cmap = plt.get_cmap("tab20")
    return matplotlib.colors.to_hex(cmap(abs(hash(name)) % 20))


def _save(fig, path: Path, rect=None):
    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def safe_plot(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:  # pragma: no cover
        print(f"  [plot skipped: {getattr(fn, '__name__', fn)}: {type(e).__name__}: {e}]")
        plt.close("all")


def t_ci_halfwidth(sd, n):
    sd, n = np.asarray(sd, float), np.asarray(n, float)
    out = np.full(sd.shape, np.nan)
    ok = (n > 1) & np.isfinite(sd)
    out[ok] = stats.t.ppf(.975, n[ok] - 1) * sd[ok] / np.sqrt(n[ok])
    return out


def plot_data_overview(df, cuts: Cuts, path: Path):
    train_cut, val_cut, test_end = cuts
    regs = sorted(df.region.unique())[:12]
    ncols = 2 if len(regs) > 1 else 1
    nrows = int(np.ceil(len(regs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 1.9 * nrows + 1.4), sharex=True, squeeze=False)
    for ax, r in zip(axes.ravel(), regs):
        g = df[df.region == r].sort_values("date")
        ax.plot(g.date, g.ili_percent, lw=.9, color="k")
        ax.axvspan(g.date.min(), train_cut, color="tab:blue", alpha=.08)
        ax.axvspan(train_cut, val_cut, color="tab:green", alpha=.12)
        ax.axvspan(val_cut, g.date.max() if test_end is None else test_end, color="tab:orange", alpha=.15)
        ax.set_ylabel(f"{r}\nILI %", fontsize=8)
    for ax in axes.ravel()[len(regs):]:
        ax.axis("off")
    from matplotlib.patches import Patch
    fig.suptitle("Target series and chronological split (distribution shift check)", y=0.995)
    fig.legend(handles=[Patch(color="tab:blue", alpha=.3, label="train"), Patch(color="tab:green", alpha=.3, label="validation"),
                        Patch(color="tab:orange", alpha=.4, label="test")], loc="upper center",
               bbox_to_anchor=(0.5, 0.965), ncol=3, frameon=False)
    _save(fig, path, rect=[0, 0, 1, 0.94])


def plot_rmse_bars(metrics, path: Path):
    """Descriptive point estimates only (zoomed axis). Model comparison uses the paired forest plot."""
    d = metrics.sort_values("rmse")
    fig, ax = plt.subplots(figsize=(9, max(4, .42 * len(d))))
    ax.barh(d.model, d.rmse, color=[color_for(m) for m in d.model])
    ax.set_xlim(max(0, d.rmse.min() * 0.9), d.rmse.max() * 1.03)
    ax.invert_yaxis()
    ax.set_xlabel("Test RMSE (point estimate; axis does not start at 0)")
    ax.set_title("Held-out test RMSE")
    _save(fig, path)


def plot_paired_forest(paired: pd.DataFrame, ref: str, path: Path, title_suffix: str = ""):
    d = paired.sort_values("rmse_difference").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, max(3.5, .42 * len(d) + 1)))
    y = np.arange(len(d))
    lo = d.rmse_difference - d.ci_lower
    hi = d.ci_upper - d.rmse_difference
    ax.errorbar(d.rmse_difference, y, xerr=[np.maximum(lo, 0), np.maximum(hi, 0)], fmt="o", color="k", capsize=3)
    ax.axvline(0, color="r", ls="--", lw=1)
    ax.set_yticks(y)
    labels = [f"{b}{' *' if (pd.notna(p) and p < .05) else ''}" for b, p in zip(d.baseline, d.get("bootstrap_p_holm", np.nan))]
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"RMSE({ref}) - RMSE(baseline), paired block-bootstrap 95% CI   (<0: {ref} better)")
    ax.set_title(f"Pre-specified comparisons vs {ref}{title_suffix}  (* = Holm p < 0.05 within the family)")
    _save(fig, path)


def plot_horizon_rmse(hz_df, models, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for m in models:
        g = hz_df[hz_df.model == m]
        if len(g):
            ax.plot(g.horizon, g.rmse, marker="o", lw=2.4 if m == "HATCN-Ensemble" else 1.3, color=color_for(m), label=m)
    ax.set_xlabel("Forecast horizon (weeks)")
    ax.set_ylabel("Test RMSE")
    ax.set_xticks(sorted(hz_df.horizon.unique()))
    ax.legend(fontsize=8)
    ax.set_title("RMSE by forecast horizon")
    _save(fig, path)


def plot_forecast_timeseries(test, preds, models, band, h, path: Path, max_regions=4):
    regs = sorted(pd.unique(test.regions).astype(str))[:max_regions]
    fig, axes = plt.subplots(len(regs), 1, figsize=(12, 2.7 * len(regs) + .8), sharex=True, squeeze=False)
    for ax, r in zip(axes[:, 0], regs):
        idx = np.where(test.regions.astype(str) == r)[0]
        td = pd.to_datetime(test.target_dates[idx, h - 1])
        order = np.argsort(td.values)
        idx, td = idx[order], td[order]
        ax.plot(td, test.y[idx, h - 1], color="k", lw=1.8, label="Observed")
        if band is not None:
            ax.fill_between(td, band[0][idx, h - 1], band[1][idx, h - 1], color="tab:red", alpha=.15,
                            label="95% interval (ensemble)")
        for m in models:
            if m in preds:
                ax.plot(td, preds[m][idx, h - 1], lw=1.2, color=color_for(m), label=m)
        ax.set_ylabel(f"{r}\nILI %", fontsize=8)
    axes[0, 0].legend(fontsize=7, ncol=4, loc="upper left")
    fig.suptitle(f"Test-period forecasts, {h}-week-ahead horizon (target dates)", y=1.0)
    _save(fig, path)


def plot_scatter(test, preds, models, path: Path):
    models = [m for m in models if m in preds][:4]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.2), squeeze=False)
    lim = float(max(test.y.max(), max(preds[m].max() for m in models))) * 1.02
    for ax, m in zip(axes[0], models):
        ax.scatter(test.y.ravel(), preds[m].ravel(), s=6, alpha=.35, color=color_for(m))
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        mm = compute_metrics(test.y, preds[m])
        ax.set_title(f"{m}\nRMSE={mm['rmse']:.3f}, R2={mm['r2']:.3f}", fontsize=9)
        ax.set_xlabel("Observed ILI %")
        ax.set_ylabel("Predicted ILI %")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    _save(fig, path)


def plot_fusion_weights(cf: ComposedFusion, path: Path):
    wt = cf.weights_table()
    experts = sorted(wt.expert.unique())
    horizons = sorted(wt.horizon.unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bottom = np.zeros(len(horizons))
    for e in experts:
        vals = np.array([wt[(wt.horizon == h) & (wt.expert == e)].weight.sum() for h in horizons])
        ax.bar(horizons, vals, bottom=bottom, label=e, color=color_for(e))
        bottom += vals
    for h in horizons:
        ax.text(h, 1.01, wt[wt.horizon == h].configuration.iloc[0].split("_")[0], ha="center", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Forecast horizon (weeks)   (label = chosen configuration)")
    ax.set_ylabel("Stacking weight")
    ax.set_xticks(horizons)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.set_title("Horizon-aware ensemble weights (validation)")
    _save(fig, path)


def plot_interval_calibration(int_df, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(int_df.horizon, int_df.PICP, marker="o")
    axes[0].axhline(.95, color="k", ls="--", label="nominal 95%")
    axes[0].set_ylim(.7, 1.0)
    axes[0].set_xlabel("Horizon (weeks)")
    axes[0].set_ylabel("Empirical coverage (PICP)")
    axes[0].legend()
    axes[1].bar(int_df.horizon, int_df.mean_interval_width, color="tab:orange")
    axes[1].set_xlabel("Horizon (weeks)")
    axes[1].set_ylabel("Mean interval width (ILI %)")
    fig.suptitle("Interval calibration on the test period")
    _save(fig, path)


def plot_region_heatmap(regional_df, models, path: Path):
    p = regional_df[regional_df.model.isin(models)].pivot(index="region", columns="model", values="rmse")
    p = p[[m for m in models if m in p.columns]]
    fig, ax = plt.subplots(figsize=(1.0 * p.shape[1] + 3, .5 * p.shape[0] + 2))
    im = ax.imshow(p.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(p.shape[1]))
    ax.set_xticklabels(p.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(p.shape[0]))
    ax.set_yticklabels(p.index, fontsize=8)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            ax.text(j, i, f"{p.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Test RMSE")
    ax.set_title("Per-region test RMSE")
    _save(fig, path)


def plot_stress(stress_df, path: Path, value_col: str = "rmse"):
    scen = list(dict.fromkeys(stress_df.scenario))
    fig, ax = plt.subplots(figsize=(11, 5))
    for m in dict.fromkeys(stress_df.model):
        g = stress_df[stress_df.model == m].set_index("scenario").reindex(scen)
        ax.plot(range(len(scen)), g[value_col].values, marker="o", lw=2.6 if m == "HATCN-Ensemble" else 1.2,
                color=color_for(m), label=m)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels(scen, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Test RMSE")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Robustness: missing reports (LOCF), extra reporting delay (re-windowed) and level shifts")
    _save(fig, path)


def plot_attention_profile(profile, path: Path, seq_len: int):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    lags = np.arange(seq_len - 1, -1, -1)
    rf = {0: "k=2,d=1 (2 wk)", 1: "k=3,d=2 (5 wk)", 2: "k=5,d=4 (17 wk)"}
    for b, v in profile.items():
        axes[0].plot(lags, v["profile"], marker="o", label=f"branch {b}: {rf[b]}")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Weeks before the forecast input end")
    axes[0].set_ylabel("Mean attention weight of last step")
    axes[0].legend(fontsize=8)
    axes[0].set_title("What does HATCN-AF attend to?")
    for h in range(profile[2]["per_head"].shape[0]):
        axes[1].plot(lags, profile[2]["per_head"][h], label=f"head {h} (slope={profile[2]['slopes'][h]:.2f})")
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Weeks before the forecast input end")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Per-head attention, longest branch")
    _save(fig, path)


def plot_multiseed_box(combined, path: Path):
    order = combined.groupby("model").rmse.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(10, max(4, .42 * len(order))))
    ax.boxplot([combined[combined.model == m].rmse.values for m in order], orientation="horizontal", showmeans=True)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(order)
    for i, m in enumerate(order, start=1):
        v = combined[combined.model == m].rmse.values
        ax.scatter(v, np.full(len(v), i), s=14, color=color_for(m), zorder=3)
    ax.invert_yaxis()
    ax.set_xlabel("Test RMSE (each dot = one fold x seed run)")
    ax.set_title("Test RMSE over runs (box = runs, triangle = mean)")
    _save(fig, path)


def plot_dot_ci(df, label_col, mean_col, half_col, xlabel, title, path: Path, zero_line=False):
    d = df.sort_values(mean_col).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, max(3.2, .45 * len(d) + 1)))
    y = np.arange(len(d))
    half = d[half_col].fillna(0).to_numpy() if half_col in d else np.zeros(len(d))
    ax.errorbar(d[mean_col], y, xerr=half, fmt="o", color="k", capsize=3)
    for yi, lab in zip(y, d[label_col]):
        ax.scatter([d.loc[yi, mean_col]], [yi], s=60, color=color_for(lab), zorder=3)
    if zero_line:
        ax.axvline(0, color="r", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(d[label_col], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _save(fig, path)


def plot_feature_group_selection(df, path: Path):
    d = df.dropna(subset=["validation_rmse_mean"]).sort_values("validation_rmse_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, max(3.2, .6 * len(d) + 1)))
    y = np.arange(len(d))
    ax.errorbar(d.validation_rmse_mean, y - .12, xerr=d.get("validation_rmse_ci", 0), fmt="o", color="tab:green",
                capsize=3, label="validation (selection)")
    if "test_rmse_mean" in d:
        ax.errorbar(d.test_rmse_mean, y + .12, xerr=d.get("test_rmse_ci", 0), fmt="s", color="tab:orange",
                    capsize=3, label="test (diagnostic)")
    ax.set_yticks(y)
    ax.set_yticklabels(d.feature_group, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Ridge RMSE (mean, 95% CI over runs; axis does not start at 0)")
    ax.legend(fontsize=8)
    ax.set_title("Feature-group choice (decided on validation, not on test)")
    _save(fig, path)


def plot_fold_heatmap(mat: pd.DataFrame, path: Path, title: str):
    fig, ax = plt.subplots(figsize=(1.2 * mat.shape[1] + 4, .45 * mat.shape[0] + 2))
    im = ax.imshow(mat.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns, fontsize=9)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat.values[i, j]):
                ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Test RMSE")
    ax.set_title(title)
    _save(fig, path)


# =============================================================================
# 9. SINGLE RUN (one fold x one seed)
# =============================================================================
def _val_rmse(y_val, pred):
    if pred is None:
        return np.nan
    ok = np.isfinite(pred).all(axis=1)
    return rmse_fast(y_val[ok], pred[ok]) if ok.sum() > 5 else np.nan


def run_one_seed(args, seed, df, features, all_columns, raw_splits, cuts: Cuts, outdir: Path,
                 first_seed=True, label="single"):
    set_seed(seed)
    train_cut, val_cut, test_end = cuts
    tables, plots = outdir / "tables", outdir / "plots"
    tables.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    save_data_quality_audit(df, tables)
    splits = {k: v.copy() for k, v in raw_splits.items()}

    audit = []
    for name, s in splits.items():
        origin = pd.to_datetime(s.origin_dates)
        target = pd.to_datetime(np.asarray(s.target_dates).reshape(-1))
        yy = np.asarray(s.y, dtype=float).reshape(-1)
        audit.append({"split": name, "n_samples": int(len(s.y)), "n_origin_dates": int(origin.normalize().nunique()),
                      "n_regions": int(pd.Series(s.regions).nunique()), "first_origin": str(origin.min().date()),
                      "last_origin": str(origin.max().date()), "first_target": str(target.min().date()),
                      "last_target": str(target.max().date()), "target_min": float(np.nanmin(yy)),
                      "target_q05": float(np.nanquantile(yy, .05)), "target_median": float(np.nanmedian(yy)),
                      "target_mean": float(np.nanmean(yy)), "target_sd": float(np.nanstd(yy)),
                      "target_q95": float(np.nanquantile(yy, .95)), "target_max": float(np.nanmax(yy))})
    pd.DataFrame(audit).to_csv(tables / "chronological_split_audit.csv", index=False)

    # ---- training-only screening, then validation-based feature-group choice ---------------------------
    train0 = splits["train"]
    keep = select_feature_columns_train_only(train0.X, all_columns, args.min_feature_nonmissing)
    if not keep:
        raise RuntimeError("Training-only feature screening removed every feature.")
    flat_train = train0.X.reshape(-1, train0.X.shape[-1])
    pd.DataFrame([{"feature": n, "train_nonmissing_fraction": float(np.isfinite(flat_train[:, j]).mean()),
                   "train_std": float(np.nanstd(flat_train[:, j])) if np.isfinite(flat_train[:, j]).any() else np.nan,
                   "retained": n in keep} for j, n in enumerate(all_columns)]).to_csv(
        tables / "feature_screening_train_only.csv", index=False)
    ix = [all_columns.index(c) for c in keep]
    for s in splits.values():
        s.X = s.X[:, :, ix]
    prep0 = InputPreprocessor()
    prep0.fit(splits["train"].X)
    sc0 = {k: s.with_X(prep0.transform(s.X)) for k, s in splits.items()}
    anchor0 = make_anchor(args.target_mode, prep0, keep)
    chosen, fg_df = select_feature_group(sc0["train"], sc0["validation"], sc0["test"], keep, anchor0, args.feature_set)
    fg_df.to_csv(tables / "feature_group_selection.csv", index=False)
    keep_f = select_group_columns(keep, chosen)
    ix_sel = [keep.index(c) for c in keep_f]
    ix_final = [all_columns.index(c) for c in keep_f]
    for s in splits.values():
        s.X = s.X[:, :, ix_sel]
    train, val, test = splits["train"], splits["validation"], splits["test"]
    prep = InputPreprocessor()
    prep.fit(train.X)
    anchor = make_anchor(args.target_mode, prep, keep_f)
    tr, va, te = (s.with_X(prep.transform(s.X)) for s in (train, val, test))
    print(f"\n===== FOLD {label} | SEED {seed} =====  (target mode: {'delta' if anchor.enabled else 'level'}; "
          f"feature group: {chosen}, {len(keep_f)} features)")

    # ---- baselines ------------------------------------------------------------------------------------
    print("[1] Classical baselines")
    lag_idx = [keep_f.index(c) for c in select_group_columns(keep_f, "lags_only")]
    c_pred, c_bundles = train_classical(tr, va, te, seed, args.rf_trees, args.gb_trees, args.cpu_jobs, anchor, lag_idx,
                                        tree_tuning=args.tree_tuning, tune_trees=args.tree_tune_trees)
    tun = [b.tuning for b in c_bundles.values() if getattr(b, "tuning", None) is not None]
    if tun:
        pd.concat(tun, ignore_index=True).to_csv(tables / "tree_tuning_validation.csv", index=False)
    all_pred = {**c_pred}
    current_idx = keep_f.index("ili_current") if "ili_current" in keep_f else 0
    persistence = FluSightStylePersistence(current_idx)
    persistence.fit(train)
    all_pred["FluSight-style persistence (proxy)"] = {"validation": persistence.predict(val),
                                                      "test": persistence.predict(test)}
    clim = SeasonalClimatology()
    clim.fit(train)
    all_pred["Seasonal climatology"] = {"validation": clim.predict(val), "test": clim.predict(test)}

    neural_models, arch_df = {}, pd.DataFrame()
    if TF_AVAILABLE and not args.skip_deep:
        print("[2] Neural models / architecture ablations")
        neural_pred, neural_models, arch_df = train_neural(
            tr, va, te, args.epochs, args.batch_size, seed, not args.skip_architecture_ablation, anchor,
            args.nn_restarts)
        all_pred.update({k: v for k, v in neural_pred.items() if k not in ABLATION_ONLY})
        if not args.skip_residual:
            print("[2A] HATCN-R: neural residual expert on a validation-chosen linear skeleton")
            try:
                rr = train_residual_expert(tr, va, te, c_bundles, all_pred, anchor, args, seed)
                if rr is not None:
                    rex, rpred, rinfo = rr
                    neural_models["HATCN-R"] = rex
                    all_pred["HATCN-R"] = rpred
                    pd.DataFrame([rinfo]).to_csv(tables / "hatcn_r_residual_expert.csv", index=False)
            except Exception as e:
                print(f"  HATCN-R skipped: {type(e).__name__}: {e}")
    else:
        print("[2] Deep models skipped (TensorFlow unavailable or --skip-deep).")

    if not arch_df.empty:
        arch_df.to_csv(tables / "architecture_ablation.csv", index=False)
        a = arch_df.set_index("model")
        comp = []
        for lab, w, wo in [("attention in standard TCN", "HATCN-Standard", "HATCN-NoAttention"),
                           ("attention in AF", "HATCN-AF", "HATCN-AF (no attention)"),
                           ("linear highway in AF", "HATCN-AF", "HATCN-AF (no linear highway)")]:
            if w in a.index and wo in a.index:
                comp.append({"comparison": lab, "with_component": w, "without_component": wo,
                             "rmse_with": float(a.loc[w, "rmse"]), "rmse_without": float(a.loc[wo, "rmse"]),
                             "rmse_change_pct_with_component": float(
                                 100 * (a.loc[w, "rmse"] - a.loc[wo, "rmse"]) / max(a.loc[wo, "rmse"], 1e-12)),
                             "validation_rmse_with": float(a.loc[w, "validation_rmse"]),
                             "validation_rmse_without": float(a.loc[wo, "validation_rmse"]),
                             "validation_rmse_change_pct_with_component": float(
                                 100 * (a.loc[w, "validation_rmse"] - a.loc[wo, "validation_rmse"])
                                 / max(a.loc[wo, "validation_rmse"], 1e-12)),
                             "interpretation": "negative change = the component lowers RMSE"})
        if comp:
            pd.DataFrame(comp).to_csv(tables / "component_ablation.csv", index=False)

    if TF_AVAILABLE and not args.skip_graph_baseline and not args.skip_deep:
        print("[2B] Multi-region graph-temporal benchmark")
        try:
            g = train_graph_temporal_baseline(tr, va, te, keep_f, args, seed, tables, anchor)
            if g is not None:
                all_pred["DualTopology-STGCN (adapted)"] = g
        except Exception as e:
            print(f"  graph baseline skipped: {type(e).__name__}: {e}")

    # ---- horizon-aware fusion ---------------------------------------------------------------------------
    members: Dict[str, Any] = {n: (lambda X, b=b: b.predict(X)) for n, b in c_bundles.items()}
    members.update({n: (lambda X, m=m: m.predict(X)) for n, m in neural_models.items()})
    variants: Dict[str, ComposedFusion] = {}
    q = band = int_df = None
    if "HATCN-AF" in all_pred and "LSTM" in all_pred:
        print(f"[3] Ensemble configurations (selection = blocked-CV RMSE on validation; mode={args.fusion_select})")
        fusion_objs, cfg_df, diag_df, fold_df = build_fusion_suite(all_pred, va.y, va.origin_dates, test.y, args)
        variants = make_ensemble_variants(fusion_objs, args)
        if variants:
            cfg_df.sort_values("validation_blocked_cv_rmse").to_csv(tables / "fusion_configuration_validation_cv.csv",
                                                                    index=False)
            fold_df.to_csv(tables / "fusion_cv_fold_rmse.csv", index=False)
            diag_df.to_csv(tables / "fusion_configuration_test_diagnostics.csv", index=False)
            wts, sel_json = [], {"selection_rule": ("blocked-CV RMSE on the validation period; parsimony tolerance "
                                                    f"{args.fusion_tie_tol}; test never used"),
                                 "mode": args.fusion_select, "variants": {}}
            for vname, cf in variants.items():
                m = cf.oof_mask
                all_pred[vname] = {"validation": np.where(m[:, None], cf.oof(), np.nan),
                                   "test": cf.predict({e: all_pred[e]["test"] for e in cf.members})}
                w = cf.weights_table()
                w.insert(0, "variant", vname)
                wts.append(w)
                sel_json["variants"][vname] = {
                    "choice_by_horizon": cf.choice,
                    "experts_by_horizon": [cf.fusions[n].names for n in cf.choice],
                    "includes_gradient_boosting": bool(any("Gradient Boosting" in cf.fusions[n].names for n in cf.choice))}
            pd.concat(wts, ignore_index=True).to_csv(tables / "fusion_expert_weights.csv", index=False)
            with open(tables / "selected_fusion_configuration.json", "w") as f:
                json.dump(sel_json, f, indent=2)
            primary = variants["HATCN-Ensemble"]
            m = primary.oof_mask
            q = conformal_quantiles(va.y[m], primary.oof()[m], args.interval_scale, args.interval_floor)
            pd.DataFrame({"horizon": np.arange(1, args.horizon + 1), "conformal_q95": q,
                          "scale_mode": args.interval_scale}).to_csv(tables / "prediction_interval_calibration.csv",
                                                                     index=False)
            sel_test = all_pred["HATCN-Ensemble"]["test"]
            int_df = interval_metrics(test.y, sel_test, q, args.interval_scale, args.interval_floor)
            int_df.to_csv(tables / "prediction_interval_test.csv", index=False)
            band = interval_bounds(sel_test, q, args.interval_scale, args.interval_floor)
            print(f"Primary ensemble choice by horizon: {primary.choice}")
            print(f"Interval PICP per horizon: {np.round(int_df.PICP.to_numpy(), 3)}; widths: "
                  f"{np.round(int_df.mean_interval_width.to_numpy(), 2)}")
    else:
        print("HATCN-Ensemble not reported (HATCN-AF and/or LSTM not trained).")
    proposed = "HATCN-Ensemble" if "HATCN-Ensemble" in all_pred else None

    # ---- test evaluation: paired statistics only for comparisons ------------------------------------------
    print("[4] Test metrics and PAIRED comparisons (family = ensemble vs each baseline)")
    test_preds = {n: v["test"] for n, v in all_pred.items() if v.get("test") is not None}
    idx_sets = moving_block_indices(test.origin_dates, args.bootstrap, args.block_weeks, seed)
    rows, hz_rows, desc_rows = [], [], []
    for name, p in test_preds.items():
        rows.append({"fold": label, "seed": seed, "model": name,
                     "validation_rmse": _val_rmse(val.y, all_pred[name].get("validation")), **compute_metrics(test.y, p)})
        hz_rows.append(horizon_metrics(test.y, p, name))
        desc_rows.append({"model": name, **bootstrap_rmse_ci(test.y, p, idx_sets),
                          "note": "descriptive single-model interval; do NOT use to compare models"})
    metrics = pd.DataFrame(rows).sort_values("rmse")
    hz_df = pd.concat(hz_rows, ignore_index=True)
    metrics.to_csv(tables / "test_metrics.csv", index=False)
    hz_df.to_csv(tables / "horizon_metrics.csv", index=False)
    pd.DataFrame(desc_rows).to_csv(tables / "descriptive_rmse_block_bootstrap.csv", index=False)

    reg_rows = []
    for region in sorted(pd.unique(test.regions)):
        ridx = test.regions == region
        for mn, pa in test_preds.items():
            reg_rows.append({"region": str(region), "model": mn, "n_windows": int(ridx.sum()),
                             **compute_metrics(test.y[ridx], pa[ridx])})
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(tables / "per_region_test_metrics.csv", index=False)

    paired = pd.DataFrame()
    if proposed:
        paired = paired_family_vs_reference(test.y, test_preds, proposed, test.origin_dates, args.horizon, idx_sets)
        paired.insert(0, "seed", seed)
        paired.insert(0, "fold", label)
        paired.to_csv(tables / "paired_vs_ensemble.csv", index=False)
        sens = []
        keyb = {"ElasticNet", RIDGE_LAGS, "Ridge", "Random Forest", "Gradient Boosting",
                "Random Forest (tuned)", "Extra Trees (tuned)"}
        for block in sorted({4, args.block_weeks, 13}):
            sets_b = moving_block_indices(test.origin_dates, args.bootstrap, block, seed + block)
            fam = paired_family_vs_reference(test.y, test_preds, proposed, test.origin_dates, args.horizon, sets_b)
            fam = fam[fam.baseline.isin(keyb)].copy()
            fam.insert(0, "block_weeks", int(block))
            sens.append(fam)
        pd.concat(sens, ignore_index=True).to_csv(tables / "paired_block_length_sensitivity.csv", index=False)
    names = list(test_preds)
    dm_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            stat, pv = diebold_mariano_by_date(test.y, test_preds[names[i]], test_preds[names[j]], test.origin_dates,
                                               args.horizon)
            dm_rows.append({"model_a": names[i], "model_b": names[j], "DM_a_minus_b (>0: a worse)": stat,
                            "p_value_unadjusted": pv})
    pd.DataFrame(dm_rows).to_csv(tables / "diebold_mariano_all_pairs_EXPLORATORY_unadjusted.csv", index=False)

    if args.save_predictions == "all" or (args.save_predictions == "first" and first_seed):
        save_predictions(tables, test_preds, test)
    save_prediction_arrays(tables / "predictions.npz", all_pred, val, test)
    fused_members = {e: test_preds[e] for cf in variants.values() for e in cf.members if e in test_preds}
    save_inference_profile(tables, test, te, c_bundles, neural_models, persistence, clim, variants, fused_members)

    rf = c_bundles.get("Random Forest")
    if rf is not None and hasattr(rf.model, "feature_importances_"):
        fimp = pd.DataFrame({"feature": [c for _ in range(args.seq_len) for c in keep_f],
                             "importance": rf.model.feature_importances_})
        fimp.groupby("feature", as_index=False).importance.sum().sort_values("importance", ascending=False).to_csv(
            tables / "random_forest_feature_importance.csv", index=False)

    key_present = [m for m in KEY_MODELS if m in test_preds]
    key_preds = {m: test_preds[m] for m in key_present}
    shift_subgroup_metrics(train, test, keep_f, key_preds, tables)
    season_phase_metrics(test, key_preds, tables)

    stress_df = None
    if not args.skip_robustness and members:
        print("[5] Stress tests (observation-level missingness, re-windowed delay, level shift)")
        ctx = {"df": df, "features": features, "all_columns": all_columns, "ix_final": ix_final, "prep": prep,
               "cuts": cuts, "base_delay": 0 if features is None else args.reporting_delay_weeks,
               "region_delays": read_region_delays(args.region_delay_csv), "seq_len": args.seq_len,
               "horizon": args.horizon, "test": test, "keep": keep_f, "nowcast": not args.no_nowcast}
        report_members = [m for m in ["Ridge", "ElasticNet", RIDGE_LAGS, "Random Forest", "Gradient Boosting", "LSTM",
                                      "HATCN-AF", "HATCN-R"] if m in members]
        try:
            stress_df = run_input_robustness(ctx, members, variants, report_members, tables, seed)
        except Exception as e:
            print(f"  stress tests skipped: {type(e).__name__}: {e}")

    profile = None
    if first_seed and "HATCN-AF" in neural_models:
        profile = af_attention_profile(neural_models["HATCN-AF"], te.X)
        if profile is not None:
            pd.DataFrame([{"branch": b, "weeks_before_input_end": args.seq_len - 1 - t,
                           "mean_attention": float(v["profile"][t])}
                          for b, v in profile.items() for t in range(args.seq_len)]).to_csv(
                tables / "af_attention_profile.csv", index=False)

    if not args.no_plots:
        if first_seed:
            safe_plot(plot_data_overview, df, cuts, plots / "fig_data_overview_split.png")
        safe_plot(plot_rmse_bars, metrics, plots / "fig_test_rmse_point_estimates.png")
        if proposed and len(paired):
            safe_plot(plot_paired_forest, paired, proposed, plots / "fig_paired_rmse_vs_ensemble.png")
        safe_plot(plot_horizon_rmse, hz_df, key_present, plots / "fig_rmse_by_horizon.png")
        for hh in sorted({1, args.horizon}):
            safe_plot(plot_forecast_timeseries, test, test_preds,
                      [m for m in ["ElasticNet", "Gradient Boosting", "HATCN-Ensemble"] if m in test_preds], band, hh,
                      plots / f"fig_forecast_vs_observed_h{hh}.png")
        safe_plot(plot_scatter, test, test_preds, [m for m in ["HATCN-Ensemble", "ElasticNet", "Gradient Boosting", "Ridge"]
                                                   if m in test_preds], plots / "fig_scatter_pred_vs_obs.png")
        if proposed:
            safe_plot(plot_fusion_weights, variants["HATCN-Ensemble"], plots / "fig_fusion_weights.png")
            safe_plot(plot_interval_calibration, int_df, plots / "fig_interval_calibration.png")
        safe_plot(plot_region_heatmap, reg_df, key_present, plots / "fig_per_region_rmse_heatmap.png")
        if stress_df is not None:
            safe_plot(plot_stress, stress_df, plots / "fig_robustness_stress.png")
        if profile is not None:
            safe_plot(plot_attention_profile, profile, plots / "fig_af_attention_profile.png", args.seq_len)

    meta = {"version": VERSION, "fold": label, "seed": seed, "data_mode": args.data_mode,
            "eval_mode": args.eval_mode, "target_mode": args.target_mode, "n_rows": int(len(df)),
            "n_regions": int(df.region.nunique()), "date_min": str(df.date.min()), "date_max": str(df.date.max()),
            "train_target_end": str(train_cut), "validation_target_end": str(val_cut),
            "test_target_end": "end of data" if test_end is None else str(test_end),
            "seq_len": args.seq_len, "horizon": args.horizon, "nn_restarts": args.nn_restarts,
            "feature_group_chosen_on_validation": chosen, "feature_set_arg": args.feature_set,
            "fusion": {"mode": args.fusion_select, "tie_tol": args.fusion_tie_tol, "folds": args.fusion_folds,
                       "excluded_gb": bool(args.exclude_gb_from_fusion),
                       "shrink_grid": list(getattr(args, "lam_grid", [0.0])),
                       "candidate_configs": list(FUSION_CONFIGS),
                       "residual_expert": "HATCN-R" in all_pred},
            "intervals": {"method": "split conformal on out-of-fold validation residuals", "scale": args.interval_scale,
                          "floor": args.interval_floor},
            "inference": "paired block bootstrap + Diebold-Mariano, Holm over ensemble-vs-baseline family only",
            "leakage_prevention": "strictly causal features; imputation, scaling, screening, feature-group choice, "
                                  "climatology, level anchor and model fits use TRAIN/VALIDATION only",
            "data_vintage_note": ("real_cdc: current CDC V5 snapshot, NOT as-of-vintage; latest weeks provisional"
                                  if args.data_mode == "real_cdc" else args.data_mode),
            "selected_features": keep_f, "n_selected_features": len(keep_f)}
    with open(outdir / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print("\nTEST-SET RESULTS")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return metrics, {"label": label, "seed": seed, "test": test, "preds": test_preds}


# =============================================================================
# 10. ROLLING-ORIGIN POOLING AND AGGREGATION
# =============================================================================
def pooled_rolling_outputs(bundles_by_seed: Dict[int, List[Dict[str, Any]]], args, agg_dir: Path) -> None:
    agg_dir.mkdir(parents=True, exist_ok=True)
    m_rows, f_rows, p_rows = [], [], []
    for seed, bl in bundles_by_seed.items():
        if len(bl) < 2:
            continue
        models = sorted(set.intersection(*[set(b["preds"]) for b in bl]))
        y = np.concatenate([b["test"].y for b in bl])
        od = np.concatenate([b["test"].origin_dates for b in bl])
        preds = {m: np.concatenate([b["preds"][m] for b in bl]) for m in models}
        fold_rmse = {b["label"]: {m: rmse_fast(b["test"].y, b["preds"][m]) for m in models} for b in bl}
        ranks = {lab: pd.Series(v).rank(method="min") for lab, v in fold_rmse.items()}
        for lab, v in fold_rmse.items():
            for m in models:
                f_rows.append({"seed": seed, "fold": lab, "model": m, "rmse": v[m], "rank": float(ranks[lab][m])})
        for m in models:
            met = compute_metrics(y, preds[m])
            m_rows.append({"seed": seed, "model": m, **met, "n_folds": len(bl), "n_windows": int(len(y)),
                           "mean_rank_over_folds": float(np.mean([ranks[lab][m] for lab in ranks])),
                           "worst_fold_rmse": float(max(fold_rmse[lab][m] for lab in fold_rmse))})
        if "HATCN-Ensemble" in preds:
            sets = moving_block_indices(od, args.bootstrap, args.block_weeks, seed + 31)
            fam = paired_family_vs_reference(y, preds, "HATCN-Ensemble", od, args.horizon, sets)
            fam.insert(0, "seed", seed)
            p_rows.append(fam)
    if not m_rows:
        return
    pm = pd.DataFrame(m_rows)
    pm.to_csv(agg_dir / "rolling_pooled_metrics_by_seed.csv", index=False)
    pf = pd.DataFrame(f_rows)
    pf.to_csv(agg_dir / "rolling_fold_rmse_by_seed.csv", index=False)
    summ = (pm.groupby("model").agg(pooled_rmse_mean=("rmse", "mean"), pooled_rmse_sd=("rmse", "std"),
                                    pooled_mae_mean=("mae", "mean"), pooled_wape_mean=("wape_pct", "mean"),
                                    pooled_r2_mean=("r2", "mean"), mean_rank_over_folds=("mean_rank_over_folds", "mean"),
                                    worst_fold_rmse=("worst_fold_rmse", "mean"), n_seeds=("seed", "nunique"))
            .reset_index().sort_values("pooled_rmse_mean"))
    summ.to_csv(agg_dir / "rolling_pooled_summary.csv", index=False)
    mat = pf.groupby(["model", "fold"]).rmse.mean().unstack("fold")
    mat["mean_over_folds"] = mat.mean(axis=1)
    mat = mat.sort_values("mean_over_folds")
    mat.to_csv(agg_dir / "rolling_fold_rmse_matrix.csv")
    rk = pf.groupby(["model", "fold"])["rank"].mean().unstack("fold")
    rk["mean_rank"] = rk.mean(axis=1)
    rk.sort_values("mean_rank").to_csv(agg_dir / "rolling_fold_rank_matrix.csv")
    print("\nROLLING-ORIGIN POOLED SUMMARY (mean over seeds)")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if p_rows:
        pp = pd.concat(p_rows, ignore_index=True)
        pp.to_csv(agg_dir / "rolling_paired_vs_ensemble_by_seed.csv", index=False)
        ps = (pp.groupby("baseline").agg(rmse_difference_mean=("rmse_difference", "mean"),
                                         ci_lower_mean=("ci_lower", "mean"), ci_upper_mean=("ci_upper", "mean"),
                                         seeds_with_ci_below_zero=("ci_upper", lambda s: int((s < 0).sum())),
                                         bootstrap_p_holm_median=("bootstrap_p_holm", "median"),
                                         DM_p_holm_median=("DM_p_holm", "median"), n_seeds=("seed", "nunique"))
              .reset_index().sort_values("rmse_difference_mean"))
        ps.to_csv(agg_dir / "rolling_paired_vs_ensemble_summary.csv", index=False)
        if not args.no_plots:
            plots = agg_dir / "plots"
            plots.mkdir(exist_ok=True)
            forest = ps.rename(columns={"rmse_difference_mean": "rmse_difference", "ci_lower_mean": "ci_lower",
                                        "ci_upper_mean": "ci_upper", "bootstrap_p_holm_median": "bootstrap_p_holm"})
            safe_plot(plot_paired_forest, forest, "HATCN-Ensemble", plots / "fig_rolling_paired_rmse_vs_ensemble.png",
                      " (pooled over folds)")
    if not args.no_plots:
        plots = agg_dir / "plots"
        plots.mkdir(exist_ok=True)
        safe_plot(plot_fold_heatmap, mat.drop(columns=["mean_over_folds"]), plots / "fig_rolling_fold_rmse_heatmap.png",
                  "Test RMSE by season fold (mean over seeds)")


def discover_run_dirs(out: Path) -> List[Tuple[str, int, Path]]:
    runs = []
    for d in sorted(out.glob("seed_*")):
        m = re.search(r"seed_(\d+)$", d.name)
        if m:
            runs.append(("single", int(m.group(1)), d))
    for fd in sorted(out.glob("fold_*")):
        for d in sorted(fd.glob("seed_*")):
            m = re.search(r"seed_(\d+)$", d.name)
            if m:
                runs.append((fd.name[len("fold_"):], int(m.group(1)), d))
    return runs


def aggregate_reviewer_outputs(out: Path, make_plots: bool = True) -> None:
    out = Path(out)
    runs = discover_run_dirs(out)
    if not runs:
        return
    agg = out / "aggregate"
    plots = agg / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    def collect(filename):
        parts = []
        for lab, seed, d in runs:
            f = d / "tables" / filename
            if f.exists():
                try:
                    x = pd.read_csv(f)
                    x["fold"], x["seed"] = lab, seed
                    parts.append(x)
                except (pd.errors.EmptyDataError, pd.errors.ParserError):
                    pass
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def mean_sd(df, group_cols, metric_cols, name):
        if df.empty or not all(c in df.columns for c in group_cols):
            return pd.DataFrame()
        keep_cols = [c for c in metric_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if not keep_cols:
            return pd.DataFrame()
        spec = {}
        for c in keep_cols:
            spec[f"{c}_mean"], spec[f"{c}_sd"], spec[f"{c}_n"] = (c, "mean"), (c, "std"), (c, "count")
        res = df.groupby(group_cols, dropna=False).agg(**spec).reset_index()
        res.to_csv(agg / name, index=False)
        return res

    metrics = collect("test_metrics.csv")
    if not metrics.empty:
        metrics.to_csv(out / "multi_seed_metrics.csv", index=False)
        per_run = (metrics.groupby("model").agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                                                mae_mean=("mae", "mean"), r2_mean=("r2", "mean"),
                                                validation_rmse_mean=("validation_rmse", "mean"),
                                                n_runs=("rmse", "count")).reset_index().sort_values("rmse_mean"))
        per_run.to_csv(out / "multi_seed_summary.csv", index=False)
        gap = []
        for (fold, seed), g in metrics.groupby(["fold", "seed"]):
            r = g.set_index("model").rmse
            if "HATCN-Ensemble" not in r:
                continue
            row = {"fold": fold, "seed": int(seed), "ensemble_rmse": float(r["HATCN-Ensemble"])}
            for other in ["ElasticNet", RIDGE_LAGS, "Ridge", "Gradient Boosting", "Random Forest", "LSTM", "HATCN-AF"]:
                if other in r:
                    row[f"ensemble_vs_{other}_pct (negative = ensemble better)"] = float(
                        100 * (r["HATCN-Ensemble"] - r[other]) / r[other])
            best_single = r.drop(labels=[m for m in r.index if m.startswith("HATCN-Ensemble")]).min()
            row["ensemble_vs_best_single_model_pct"] = float(100 * (r["HATCN-Ensemble"] - best_single) / best_single)
            gap.append(row)
        if gap:
            pd.DataFrame(gap).to_csv(agg / "ensemble_vs_baselines_by_run.csv", index=False)
        if make_plots:
            safe_plot(plot_multiseed_box, metrics, plots / "fig_runs_rmse_boxplot.png")

    comp = mean_sd(collect("component_ablation.csv"), ["comparison"],
                   ["rmse_with", "rmse_without", "rmse_change_pct_with_component", "validation_rmse_with",
                    "validation_rmse_without", "validation_rmse_change_pct_with_component"],
                   "component_ablation_summary.csv")
    arch = mean_sd(collect("architecture_ablation.csv"), ["model"], ["validation_rmse", "rmse", "mae", "r2", "parameters"],
                   "architecture_ablation_summary.csv")
    fg_raw = collect("feature_group_selection.csv")
    fg = pd.DataFrame()
    if not fg_raw.empty and "validation_rmse" in fg_raw:
        fg = mean_sd(fg_raw.dropna(subset=["validation_rmse"]), ["feature_group"],
                     ["n_features", "validation_rmse", "test_rmse"], "feature_group_selection_summary.csv")
        if not fg.empty:
            sel = fg_raw.groupby("feature_group").selected.mean().rename("fraction_of_runs_selected").reset_index()
            fg = fg.merge(sel, on="feature_group", how="left")
            fg.to_csv(agg / "feature_group_selection_summary.csv", index=False)
    mean_sd(collect("prediction_interval_test.csv"), ["horizon", "nominal_coverage"],
            ["PICP", "mean_interval_width", "mean_interval_score"], "prediction_interval_summary.csv")
    mean_sd(collect("fusion_configuration_validation_cv.csv"), ["configuration"], ["validation_blocked_cv_rmse"],
            "fusion_validation_cv_summary.csv")
    mean_sd(collect("fusion_configuration_test_diagnostics.csv"), ["configuration"], ["rmse", "mae", "r2"],
            "fusion_configuration_test_diagnostics_summary.csv")
    sel_rows = []
    for lab, seed, d in runs:
        f = d / "tables" / "selected_fusion_configuration.json"
        if f.exists():
            try:
                obj = json.loads(f.read_text())
                for vname, v in obj.get("variants", {}).items():
                    for h, cname in enumerate(v.get("choice_by_horizon", [])):
                        sel_rows.append({"fold": lab, "seed": seed, "variant": vname, "horizon": h + 1,
                                         "configuration": cname})
            except (ValueError, OSError):
                pass
    if sel_rows:
        sel = pd.DataFrame(sel_rows)
        sel.to_csv(agg / "fusion_selected_by_run.csv", index=False)
        sel.groupby(["variant", "horizon", "configuration"]).size().rename("count").reset_index().to_csv(
            agg / "fusion_selection_frequency.csv", index=False)
    w = collect("fusion_expert_weights.csv")
    if not w.empty:
        w[w.variant == "HATCN-Ensemble"].groupby(["horizon", "expert"]).weight.mean().rename("mean_weight").reset_index().to_csv(
            agg / "fusion_mean_expert_weights_by_horizon.csv", index=False)
    mean_sd(collect("per_region_test_metrics.csv"), ["region", "model"], ["n_windows", "rmse", "mae", "r2", "wape_pct"],
            "per_region_summary.csv")
    mean_sd(collect("model_complexity_and_runtime.csv"), ["model", "complexity_count_type"],
            ["complexity_count", "fit_seconds", "inference_ms_per_sample"], "complexity_runtime_summary.csv")
    stress = collect("missingness_reporting_delay_stress.csv")
    stress_s = mean_sd(stress, ["scenario", "model"], ["rmse", "mae", "r2", "rmse_change_pct_vs_clean"],
                       "robustness_summary.csv")
    mean_sd(collect("abrupt_change_subgroup.csv"), ["model", "subgroup"], ["n_samples", "rmse", "mae", "r2"],
            "abrupt_change_summary.csv")
    mean_sd(collect("season_phase_metrics.csv"), ["model", "phase"], ["n_target_values", "rmse", "mae", "r2"],
            "season_phase_summary.csv")
    mean_sd(collect("horizon_metrics.csv"), ["model", "horizon"], ["rmse", "mae", "r2"], "horizon_summary.csv")
    mean_sd(collect("paired_vs_ensemble.csv"), ["baseline"],
            ["rmse_difference", "ci_lower", "ci_upper", "p_two_sided", "bootstrap_p_holm", "DM_baseline_minus_ref",
             "DM_p_value", "DM_p_holm"], "paired_vs_ensemble_summary_by_run.csv")

    if make_plots:
        if len(comp):
            c2 = comp.copy()
            c2["ci"] = t_ci_halfwidth(c2["rmse_change_pct_with_component_sd"], c2["rmse_change_pct_with_component_n"])
            safe_plot(plot_dot_ci, c2, "comparison", "rmse_change_pct_with_component_mean", "ci",
                      "RMSE change (%) when the component is added (<0 = helps); mean and 95% CI over runs",
                      "Component ablation", plots / "fig_component_ablation.png", True)
        if len(arch):
            a2 = arch.copy()
            a2["ci"] = t_ci_halfwidth(a2["rmse_sd"], a2["rmse_n"])
            safe_plot(plot_dot_ci, a2, "model", "rmse_mean", "ci", "Test RMSE (mean and 95% CI over runs)",
                      "Architecture ablation (axis zoomed)", plots / "fig_architecture_ablation.png")
        if len(fg) and "validation_rmse_mean" in fg:
            f2 = fg.copy()
            f2["validation_rmse_ci"] = t_ci_halfwidth(f2["validation_rmse_sd"], f2["validation_rmse_n"])
            f2["test_rmse_ci"] = t_ci_halfwidth(f2["test_rmse_sd"], f2["test_rmse_n"])
            safe_plot(plot_feature_group_selection, f2, plots / "fig_feature_group_selection.png")
        if len(stress_s):
            safe_plot(plot_stress, stress_s.rename(columns={"rmse_mean": "rmse"}), plots / "fig_robustness_summary.png")


# =============================================================================
# 11. DATA LOADING, CLI, MAIN
# =============================================================================
def load_dataset(args) -> pd.DataFrame:
    cache = Path(args.cache_csv) if args.cache_csv else None
    if args.data_mode == "synthetic":
        df = SyntheticILIData().generate(args.synthetic_regions, args.synthetic_start, args.synthetic_end,
                                         args.seeds_list[0])
    elif args.data_mode == "real_cdc":
        if cache is not None and cache.exists() and not args.refresh_cache:
            print(f"Using cached CDC snapshot: {cache}  (use --refresh-cache to re-download)")
            df = pd.read_csv(cache)
            df["date"] = pd.to_datetime(df.date)
            if "week_system" not in df.columns:
                df["week_system"] = "MMWR"
        else:
            regions = [x.strip() for x in args.regions.split(",") if x.strip()]
            df = CDCILINetLoader().load(regions, args.start_epiweek, args.end_epiweek,
                                        snapshot_date=args.snapshot_date,
                                        strict_regions=not args.allow_missing_regions)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache, index=False)
                print(f"CDC snapshot cached to {cache} (re-use it for exactly reproducible re-runs).")
    elif args.data_mode == "real_who":
        df = WHOFluNetLoader().load(args.who_csv)
    elif args.data_mode == "csv":
        if not args.csv_path:
            raise ValueError("--csv-path required for --data-mode csv")
        df = load_csv_dataset(args.csv_path)
    else:
        raise ValueError(f"Data mode {args.data_mode} is not a snapshot dataset.")
    df = validate_and_clean_data(df)
    if args.drop_last_weeks > 0:
        keep_dates = sorted(df.date.unique())[:-args.drop_last_weeks]
        df = df[df.date.isin(keep_dates)].reset_index(drop=True)
        print(f"Dropped the last {args.drop_last_weeks} provisional week(s); data now end {pd.Timestamp(keep_dates[-1]).date()}.")
    return df


def build_parser():
    p = argparse.ArgumentParser(description=f"HATCN-Ensemble v{VERSION} -- multi-regional ILI forecasting")
    p.add_argument("--data-mode", choices=["real_cdc", "cdc_archive", "real_who", "csv", "vintage_csv", "synthetic"],
                   default="real_cdc", help="real_cdc (default) | synthetic (software check only) | ...")
    p.add_argument("--eval-mode", choices=["rolling", "single"], default="rolling",
                   help="rolling: one fold per test season (default); single: one chronological split (v12)")
    p.add_argument("--rolling-test-starts", default="2019,2022,2023,2024,2025",
                   help="first year of each test season (Oct Y .. Sep Y+1); folds with too little data are skipped")
    p.add_argument("--rolling-val-years", type=float, default=1.5)
    p.add_argument("--regions", default=",".join(f"hhs{i}" for i in range(1, 11)))
    p.add_argument("--start-epiweek", type=int, default=201001)
    p.add_argument("--end-epiweek", type=int, default=None)
    p.add_argument("--snapshot-date", default=None)
    p.add_argument("--cache-csv", default=None, help="save/load the downloaded CDC snapshot here")
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--drop-last-weeks", type=int, default=0, help="drop the latest provisional weeks")
    p.add_argument("--archive-report-start", default=None)
    p.add_argument("--vintage-truth-lag-days", type=int, default=14)
    p.add_argument("--allow-missing-regions", action="store_true")
    p.add_argument("--who-csv", default=None)
    p.add_argument("--csv-path", default=None)
    p.add_argument("--region-delay-csv", default=None)
    p.add_argument("--reporting-delay-weeks", type=int, default=1)
    p.add_argument("--synthetic-regions", type=int, default=10)
    p.add_argument("--synthetic-start", type=int, default=2014)
    p.add_argument("--synthetic-end", type=int, default=2024)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--train-fraction", type=float, default=.70)
    p.add_argument("--validation-fraction", type=float, default=.15)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--nn-restarts", type=int, default=1, help="average K random restarts per neural model")
    p.add_argument("--target-mode", choices=["delta", "level"], default="delta")
    p.add_argument("--feature-set", default="auto", choices=["auto"] + list(FEATURE_GROUPS),
                   help="auto = chosen on validation Ridge RMSE")
    p.add_argument("--fusion-folds", type=int, default=4, help="blocked-CV folds over the validation period")
    p.add_argument("--fusion-select", choices=["per_horizon", "global"], default="per_horizon")
    p.add_argument("--fusion-tie-tol", type=float, default=0.01,
                   help="configurations within this relative CV-RMSE of the best are tied; fewer experts win")
    p.add_argument("--exclude-gb-from-fusion", action="store_true")
    p.add_argument("--skip-residual", action="store_true", help="do not train the HATCN-R residual expert")
    p.add_argument("--residual-oof-folds", type=int, default=5)
    p.add_argument("--interval-scale", choices=["relative", "absolute"], default="relative")
    p.add_argument("--interval-floor", type=float, default=0.5)
    p.add_argument("--rf-trees", type=int, default=200)
    p.add_argument("--gb-trees", type=int, default=100)
    p.add_argument("--cpu-jobs", type=int, default=4)
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--output-dir", default="flu_output_v15")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--block-weeks", type=int, default=8)
    p.add_argument("--min-feature-nonmissing", type=float, default=.20)
    p.add_argument("--save-predictions", choices=["none", "first", "all"], default="first")
    p.add_argument("--hhs-adjacency-csv", default=None)
    p.add_argument("--skip-graph-baseline", action="store_true")
    p.add_argument("--skip-deep", action="store_true")
    p.add_argument("--skip-architecture-ablation", action="store_true")
    p.add_argument("--skip-robustness", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--fusion-shrink-grid", default="0,0.25,0.5,0.75",
                   help="shrinkage toward the validation-best expert, chosen by blocked CV together with the "
                        "expert set. '0' alone reproduces v13.0. Values must be in [0, 1); 1 (single expert) is "
                        "excluded on purpose so HATCN-Ensemble is always an ensemble.")
    p.add_argument("--no-tree-tuning", action="store_true",
                   help="do not tune RF / Extra Trees (v13.1 behaviour)")
    p.add_argument("--tree-tune-trees", type=int, default=100,
                   help="trees per candidate during tuning (the final model uses --rf-trees)")
    p.add_argument("--no-boundary-embargo", action="store_true",
                   help="v13.2 behaviour: keep validation targets not yet reported at the first test origin")
    p.add_argument("--legacy-graph-training", action="store_true", help="v13.2 graph-baseline training protocol")
    p.add_argument("--no-nowcast", action="store_true", help="skip the nowcasting rows of the delay stress test")
    p.add_argument("--min-train-weeks", type=int, default=156)
    p.add_argument("--min-test-weeks", type=int, default=20)
    p.add_argument("--refit-full-train", action="store_true",
                   help="after early stopping, re-train neural models on the full training period")
    p.add_argument("--fast", action="store_true",
                   help="screening preset: no architecture ablation / graph baseline / stress tests, "
                        "60 epochs, 100 RF trees, 500 bootstrap draws, first 3 seeds")
    return p


def _validate_args(parser, args):
    try:
        args.lam_grid = [float(x) for x in str(args.fusion_shrink_grid).split(",") if x.strip()]
    except ValueError:
        parser.error("--fusion-shrink-grid must be comma-separated numbers")
    if not args.lam_grid or any((l < 0) or (l >= 1) for l in args.lam_grid):
        parser.error("--fusion-shrink-grid values must lie in [0, 1)")
    args.tree_tuning = not args.no_tree_tuning
    args.boundary_embargo = not args.no_boundary_embargo
    NeuralForecastModel.refit_full_train = bool(args.refit_full_train)
    if args.tree_tune_trees < 10:
        parser.error("--tree-tune-trees must be >= 10")
    if args.fast:
        args.skip_architecture_ablation = args.skip_graph_baseline = args.skip_robustness = True
        args.epochs, args.rf_trees, args.bootstrap = min(args.epochs, 60), min(args.rf_trees, 100), min(args.bootstrap, 500)
        args.seeds = ",".join(args.seeds.split(",")[:3])
        print("FAST preset on: screening run only; rerun without --fast for the final manuscript tables.")
    try:
        args.seeds_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if not args.seeds_list: parser.error("At least one seed is required")
    if args.seq_len < 4: parser.error("--seq-len must be >= 4")
    if args.horizon < 1: parser.error("--horizon must be >= 1")
    if args.rf_trees < 10 or args.gb_trees < 10: parser.error("--rf-trees and --gb-trees must be >= 10")
    if args.cpu_jobs < 1: parser.error("--cpu-jobs must be >= 1")
    if args.nn_restarts < 1: parser.error("--nn-restarts must be >= 1")
    if args.fusion_folds < 2: parser.error("--fusion-folds must be >= 2")
    if args.residual_oof_folds < 2: parser.error("--residual-oof-folds must be >= 2")
    if args.fusion_tie_tol < 0: parser.error("--fusion-tie-tol must be >= 0")
    if args.reporting_delay_weeks < 0: parser.error("--reporting-delay-weeks must be nonnegative")
    if args.drop_last_weeks < 0: parser.error("--drop-last-weeks must be nonnegative")
    if not (.5 < args.train_fraction < .9): parser.error("--train-fraction must be between .5 and .9")
    if not (.05 < args.validation_fraction < .4): parser.error("--validation-fraction must be between .05 and .4")
    if args.train_fraction + args.validation_fraction >= .98: parser.error("Train+validation must leave test data")
    if not (0 < args.min_feature_nonmissing <= 1): parser.error("--min-feature-nonmissing must be in (0,1]")
    try:
        args.rolling_starts = [int(x) for x in str(args.rolling_test_starts).split(",") if x.strip()]
    except ValueError:
        parser.error("--rolling-test-starts must be comma-separated years")
    if args.eval_mode == "rolling" and args.data_mode in {"cdc_archive", "vintage_csv"}:
        print("NOTE: rolling evaluation is only implemented for snapshot data; using --eval-mode single.")
        args.eval_mode = "single"
    if args.data_mode in {"cdc_archive", "vintage_csv"} and args.reporting_delay_weeks:
        print("NOTE: archive/vintage mode reconstructs availability at each origin; --reporting-delay-weeks ignored.")
    if args.skip_deep or not TF_AVAILABLE:
        print("NOTE: no neural experts -> HATCN-Ensemble cannot be formed (it needs HATCN-AF and LSTM).")


def _summarise(results: pd.DataFrame, out: Path, name: str):
    summary = (results.groupby("model").agg(
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        r2_mean=("r2", "mean"), r2_sd=("r2", "std"), validation_rmse_mean=("validation_rmse", "mean"),
        n_seeds=("seed", "nunique")).reset_index().sort_values("rmse_mean"))
    summary.to_csv(out / name, index=False)
    print("\nSUMMARY (mean +/- SD over seeds; classical models vary only through RF/GB subsampling)")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main():
    parser = build_parser()
    args = parser.parse_args()
    out = Path(args.output_dir)
    if args.aggregate_only:
        if not out.exists():
            parser.error(f"--aggregate-only: directory does not exist: {out}")
        aggregate_reviewer_outputs(out, not args.no_plots)
        print(f"Multi-seed tables aggregated in: {out.resolve()}")
        return
    _validate_args(parser, args)
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "plots").mkdir(exist_ok=True)
        features, all_columns = None, None
        with open(out / "command.json", "w") as fh:
            json.dump({"argv": sys.argv, "version": VERSION}, fh, indent=2)
        if args.data_mode in {"vintage_csv", "cdc_archive"}:
            if args.data_mode == "vintage_csv":
                if not args.csv_path:
                    raise ValueError("--csv-path required for vintage_csv")
                vint = load_vintage_csv(args.csv_path)
            else:
                regions = [x.strip() for x in args.regions.split(",") if x.strip()]
                vint = CDCILINetLoader().load_archive(regions, args.start_epiweek, args.end_epiweek,
                                                      report_time_start=args.archive_report_start,
                                                      strict_regions=not args.allow_missing_regions)
                vint.to_csv(out / "cdc_fluview_ilinet_v5_archive_vintages.csv", index=False)
                save_reporting_lag_audit(vint, out)
            splits, all_columns, train_cut, val_cut = make_vintage_samples(
                vint, args.seq_len, args.horizon, args.train_fraction, args.validation_fraction,
                args.vintage_truth_lag_days)
            df = vint.sort_values("available_date").groupby(["region", "date"], as_index=False).tail(1).copy()
            plan = [{"label": "single", "cuts": (train_cut, val_cut, None), "splits": splits}]
        else:
            df = load_dataset(args)
            features, all_columns = build_features(df)
            region_delays = read_region_delays(args.region_delay_csv)
            plan = []
            if args.eval_mode == "single":
                cuts = fraction_cuts(features, args.train_fraction, args.validation_fraction, args.seq_len, args.horizon)
                sp, _, _ = make_temporal_samples(features, all_columns, args.seq_len, args.horizon, cuts,
                                                 args.reporting_delay_weeks, region_delays,
                                                 boundary_embargo=args.boundary_embargo)
                plan.append({"label": "single", "cuts": cuts, "splits": sp})
            else:
                folds = rolling_fold_cuts(features, args.rolling_starts, args.rolling_val_years, args.seq_len,
                                          args.horizon, args.min_train_weeks, args.min_test_weeks)
                print(f"Rolling-origin folds: {[f['label'] for f in folds]}")
                for f in folds:
                    print(f"\n--- building samples for fold {f['label']} ---")
                    sp, _, _ = make_temporal_samples(features, all_columns, args.seq_len, args.horizon, f["cuts"],
                                                     args.reporting_delay_weeks, region_delays,
                                                     boundary_embargo=args.boundary_embargo)
                    plan.append({"label": f["label"], "cuts": f["cuts"], "splits": sp})
        if not args.no_plots:
            safe_plot(plot_data_overview, df, plan[-1]["cuts"], out / "plots" / "fig_data_overview_split.png")

        all_results: List[pd.DataFrame] = []
        bundles_by_seed: Dict[int, List[Dict[str, Any]]] = {s: [] for s in args.seeds_list}
        for item in plan:
            for k, seed in enumerate(args.seeds_list):
                sdir = (out / f"seed_{seed}") if item["label"] == "single" else (out / f"fold_{item['label']}" / f"seed_{seed}")
                sdir.mkdir(parents=True, exist_ok=True)
                metrics, bundle = run_one_seed(args, seed, df, features, all_columns, item["splits"], item["cuts"],
                                               sdir, first_seed=(k == 0), label=item["label"])
                all_results.append(metrics)
                bundles_by_seed[seed].append(bundle)
        combined = pd.concat(all_results, ignore_index=True)
        if len(plan) == 1:
            combined.to_csv(out / "multi_seed_metrics.csv", index=False)
            _summarise(combined, out, "multi_seed_summary.csv")
        else:
            combined.to_csv(out / "rolling_metrics_by_fold_and_seed.csv", index=False)
            per_fold = (combined.groupby(["fold", "model"]).rmse.mean().unstack("fold"))
            per_fold["mean_over_folds"] = per_fold.mean(axis=1)
            per_fold.sort_values("mean_over_folds").to_csv(out / "rolling_fold_rmse_matrix_simple.csv")
            pooled_rolling_outputs(bundles_by_seed, args, out / "aggregate_rolling")
        aggregate_reviewer_outputs(out, not args.no_plots)

        if args.data_mode == "synthetic":
            print("\n" + "=" * 70 + "\nWARNING: ALL VALUES ARE SIMULATION-ONLY (not evidence of real forecasting).\n" + "=" * 70)
        if args.data_mode == "real_cdc":
            print("\nData-vintage note: CDC V5 snapshot (latest revised data, NOT as-of-vintage).")
        print(f"\nAll outputs saved to: {out.resolve()}")
    except Exception as exc:
        print(f"\nFATAL: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
