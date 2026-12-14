#!/usr/bin/env python3
"""
extra_benchmarks.py -- longer independent real benchmarks (answers "the ECDC panel has only two test seasons").

All are real national ILI surveillance series served by Delphi Epidata; every series is stored in the pipeline's CSV
format (date, region, ili_percent, week_system, data_source) so that the unchanged scripts can be run on it:

  taiwan   Taiwan NIDSS (nidss_flu), 6 regions (central, eastern, kaoping, northern, southern, taipei), 2008w14-2018w10
           (the source is paused). About 10 seasons -> 5-6 rolling test seasons with the standard protocol.
  korea    Korea KCDC (kcdc_ili), national series ROK, 2004w36-2020w44 (paused): one series, 16 seasons ->
           about 10 test seasons. A single region has no graph or cluster structure, so only the forecasting,
           audit and conformal stages apply.
  states   US ILINet by state (fluview, unweighted ILI), 2015-present: 50 states + DC, a different spatial resolution
           from the 10 HHS regions (heavy: about five times the windows of the HHS panel; optional).

Documented ranges (Delphi pages for nidss_flu and kcdc_ili) and region labels (Geographic Codes page) were read on
2026-12-13; the sandbox used for development could not reach Delphi, so the download code was tested against a mock
server that follows the documented response format. Each download prints its coverage; the launcher skips a benchmark
whose coverage is too small instead of running it.

  python extra_benchmarks.py --source taiwan --output taiwan_ili_panel.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backfill_vintages as BV  # noqa: E402

TAIWAN_REGIONS = ["central", "eastern", "kaoping", "northern", "southern", "taipei"]
STATES = ("al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd "
          "oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy").split()
SOURCES = {
    "taiwan": dict(url="https://api.delphi.cmu.edu/epidata/nidss_flu/", regions=TAIWAN_REGIONS, first=200814,
                   last=201810, field="ili", name="Taiwan_NIDSS_ILI"),
    "korea": dict(url="https://api.delphi.cmu.edu/epidata/kcdc_ili/", regions=["ROK"], first=200436, last=202044,
                  field="ili", name="Korea_KCDC_ILI"),
    "states": dict(url="https://api.delphi.cmu.edu/epidata/fluview/", regions=STATES, first=201501, last=None,
                   field="ili", name="US_ILINet_state_ILI"),
}


def fetch(source: str, fetcher=None, log=print) -> pd.DataFrame:
    cfg = SOURCES[source]
    f = fetcher or BV.Fetcher(bases=[cfg["url"]])
    last = cfg["last"] or (pd.Timestamp.today().year * 100 + 52)
    rows = []
    step = 3
    for y0 in range(cfg["first"] // 100, last // 100 + 1, step):
        y1 = min(last // 100, y0 + step - 1)
        lo = cfg["first"] if y0 == cfg["first"] // 100 else y0 * 100 + 1
        hi = last if y1 == last // 100 else y1 * 100 + 52
        got = BV._fetch_split(f, cfg["regions"], y0, y1, None, lo, hi)
        log(f"  {source} {y0}-{y1}: {len(got)} rows")
        rows += got
    if not rows:
        raise RuntimeError(f"{source}: Delphi returned no rows")
    d = pd.DataFrame(rows)
    d["epiweek"] = pd.to_numeric(d.epiweek, errors="coerce")
    d["ili_percent"] = pd.to_numeric(d[cfg["field"]], errors="coerce")
    d = d.dropna(subset=["epiweek", "ili_percent"])
    d["date"] = [BV.epiweek_to_monday(e) for e in d.epiweek.astype(int)]
    d["region"] = d.region.astype(str).str.lower()
    d = d.drop_duplicates(["region", "date"], keep="last")
    return d[["date", "region", "ili_percent"]].assign(week_system="MMWR", data_source=cfg["name"]).sort_values(
        ["region", "date"]).reset_index(drop=True)


def coverage(panel: pd.DataFrame, min_region_share=0.9) -> dict:
    n_weeks = panel.date.nunique()
    per = panel.groupby("region").date.nunique()
    share = float(per.min() / n_weeks)
    return {"rows": int(len(panel)), "regions": int(panel.region.nunique()), "weeks": int(n_weeks),
            "first_week": str(panel.date.min().date()), "last_week": str(panel.date.max().date()),
            "min_region_share_of_weeks": share, "seasons_approx": round(n_weeks / 52.0, 1),
            "usable": bool(share >= min_region_share)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=sorted(SOURCES), required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-weeks", type=int, default=300, help="refuse to write a panel shorter than this")
    ap.add_argument("--base-url", default=None, help="override the endpoint URL (testing)")
    ap.add_argument("--api-key", default=None)
    a = ap.parse_args()
    cfg = SOURCES[a.source]
    f = BV.Fetcher(bases=[a.base_url or cfg["url"]], api_key=a.api_key)
    panel = fetch(a.source, f)
    cov = coverage(panel)
    print(json.dumps(cov, indent=1))
    if cov["weeks"] < a.min_weeks:
        print(f"NOT USED: only {cov['weeks']} weeks (< {a.min_weeks}).")
        sys.exit(3)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(a.output, index=False)
    Path(a.output).with_suffix(".coverage.json").write_text(json.dumps(cov, indent=1))
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
