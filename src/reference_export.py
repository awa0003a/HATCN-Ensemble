#!/usr/bin/env python3
"""
reference_export.py -- step 1 of 3 for the library (NeuralForecast) comparison.

Writes, for the SAME folds as hatcn_ensemble.py, the weekly ILI series and the fold dates, so that
reference_models.py (PyTorch, separate environment) can train PatchTST / Informer / TimesNet on exactly these folds.

  python reference_export.py <same data/fold flags as the main run> --output-dir ref_export
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
from extra_analyses import build_plan  # noqa: E402


def main():
    p = H.build_parser()
    p.set_defaults(output_dir="ref_export")
    args = p.parse_args()
    H._validate_args(p, args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, features, all_columns, plan = build_plan(args)
    if H.read_region_delays(args.region_delay_csv):
        raise SystemExit("region-specific reporting delays are not supported by the library comparison")
    series = features[["date", "region", "ili_percent"]].copy()
    series["date"] = pd.to_datetime(series.date).dt.strftime("%Y-%m-%d")
    series.to_csv(out / "series.csv", index=False)
    folds = []
    for item in plan:
        cuts = item["cuts"]
        train_cut, val_cut, test_end = cuts
        folds.append({"label": item["label"], "train_cut": str(pd.Timestamp(train_cut).date()),
                      "val_cut": str(pd.Timestamp(val_cut).date()),
                      "test_end": None if test_end is None else str(pd.Timestamp(test_end).date()),
                      "delay": int(args.reporting_delay_weeks), "horizon": int(args.horizon)})
    (out / "folds.json").write_text(json.dumps(folds, indent=1))
    print(f"exported {len(series)} rows, {series.region.nunique()} regions, {len(folds)} fold(s) -> {out}")


if __name__ == "__main__":
    main()
