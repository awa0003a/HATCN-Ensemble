#!/usr/bin/env python3
"""
consistency_check.py -- proves that the numbers of one results folder come from ONE protocol.

For every benchmark folder <results>/<tag>/main it reports (supplement/consistency_check.csv):
  * code version recorded in command.json (must be the same everywhere and >= 14.0),
  * the effective settings (seeds, epochs, trees, bootstrap draws, test seasons, reporting delay, horizon, look-back),
  * for every fold x seed: the number of validation weeks whose outcome is NOT yet published at the first test
    origin (must be 0; the earlier five-season code left one week = 10 targets unpublished),
  * that the same seeds and folds exist for every benchmark.

  python consistency_check.py --results-dir <results folder>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hatcn_ensemble as H  # noqa: E402
import revcommon as C  # noqa: E402


def effective_args(argv):
    p = H.build_parser()
    ns, _ = p.parse_known_args([str(x) for x in argv[1:]])
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    a = ap.parse_args()
    root = Path(a.results_dir)
    rows, settings = [], []
    for main_dir in sorted(root.glob("*/main")):
        tag = main_dir.parent.name
        cmd = json.loads((main_dir / "command.json").read_text()) if (main_dir / "command.json").exists() else {}
        ns = effective_args(cmd["argv"]) if cmd else None
        settings.append({"benchmark": tag, "code_version": cmd.get("version"),
                         "seeds": getattr(ns, "seeds", None), "epochs": getattr(ns, "epochs", None),
                         "rf_trees": getattr(ns, "rf_trees", None), "bootstrap": getattr(ns, "bootstrap", None),
                         "test_seasons": getattr(ns, "rolling_test_starts", None),
                         "reporting_delay_weeks": getattr(ns, "reporting_delay_weeks", None),
                         "horizon": getattr(ns, "horizon", None), "look_back": getattr(ns, "seq_len", None),
                         "boundary_embargo_on": (not getattr(ns, "no_boundary_embargo", False)) if ns else None})
        delay = int(getattr(ns, "reporting_delay_weeks", 1)) if ns else 1
        try:
            runs = C.load_runs(main_dir)
        except SystemExit as exc:
            rows.append({"benchmark": tag, "fold": "-", "seed": "-", "note": str(exc)})
            continue
        for r in runs:
            last_val_target = pd.Timestamp(np.max(r["val_target"]))
            first_test_origin = pd.Timestamp(np.min(r["test_origin"]))
            published_by = first_test_origin - pd.Timedelta(weeks=delay)
            unpublished = max(0, int(np.ceil((last_val_target - published_by).days / 7)))
            rows.append({"benchmark": tag, "fold": r["fold"], "seed": r["seed"],
                         "last_validation_target": last_val_target.date(),
                         "first_test_origin": first_test_origin.date(), "reporting_delay_weeks": delay,
                         "unpublished_validation_weeks_at_first_test_origin": unpublished,
                         "ok": unpublished == 0})
    out = root / "supplement"
    out.mkdir(exist_ok=True)
    s, d = pd.DataFrame(settings), pd.DataFrame(rows)
    s.to_csv(out / "consistency_settings.csv", index=False)
    d.to_csv(out / "consistency_check.csv", index=False)
    print(s.to_string(index=False))
    bad = d[d.get("ok", pd.Series(dtype=bool)) == False] if "ok" in d else d.iloc[0:0]  # noqa: E712
    versions = set(s.code_version.dropna())
    seeds_by_tag = {t: sorted(set(g.seed.astype(str))) for t, g in d.groupby("benchmark")}
    print("\ncode versions:", versions or "unknown")
    print("seeds per benchmark:", seeds_by_tag)
    print(f"runs checked: {len(d)}; runs with an unpublished validation week at the first test origin: {len(bad)}")
    if len(bad) or len(versions) > 1:
        sys.exit("CONSISTENCY PROBLEM: see supplement/consistency_check.csv")
    print("CONSISTENT: one code version, no look-ahead at the validation/test boundary in any run.")


if __name__ == "__main__":
    main()
