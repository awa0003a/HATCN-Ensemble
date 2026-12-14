#!/usr/bin/env python3
"""
make_ecdc_panel.py -- independent real benchmark (Reviewer 3, comment 6): primary-care ILI consultation rates from
the ECDC repository EU-ECDC/Respiratory_viruses_weekly_data (file data/ILIARIRates.csv).

Selection rule (fixed in advance, uses coverage only): countries with at least --min-weeks reported weeks.
Each country is divided by its own mean over the weeks up to --norm-end, which precedes the first validation period,
so that countries reporting on very different scales can be pooled without using later data.

  python make_ecdc_panel.py --input ILIARIRates.csv --output ecdc_ili_panel.csv       (downloads if --input is absent)
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/EU-ECDC/Respiratory_viruses_weekly_data/main/data/ILIARIRates.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="ILIARIRates.csv")
    ap.add_argument("--output", default="ecdc_ili_panel.csv")
    ap.add_argument("--min-weeks", type=int, default=220)
    ap.add_argument("--norm-end", default="2023-09-30")
    a = ap.parse_args()
    if not Path(a.input).exists():
        urllib.request.urlretrieve(URL, a.input)
    d = pd.read_csv(a.input)
    d = d[(d.indicator == "ILIconsultationrate") & (d.age == "total")].copy()
    d["date"] = pd.to_datetime(d.yearweek + "-1", format="%G-W%V-%u")
    d = d.dropna(subset=["value"]).drop_duplicates(["countryname", "date"])
    n = d.groupby("countryname").size()
    keep = sorted(n[n >= a.min_weeks].index)
    d = d[d.countryname.isin(keep)]
    ref = d[d.date <= pd.Timestamp(a.norm_end)].groupby("countryname").value.mean()
    d["ili_percent"] = d.value / d.countryname.map(ref)
    out = d.rename(columns={"countryname": "region"})[["date", "region", "ili_percent"]]
    out = out.assign(week_system="ISO", data_source="ECDC_ERVISS_ILI_normalised").sort_values(["region", "date"])
    out.to_csv(a.output, index=False)
    print(f"{len(out)} rows, {len(keep)} countries: {', '.join(keep)}")
    print(f"weeks {out.date.min().date()} .. {out.date.max().date()}; normalised by the mean up to {a.norm_end}")


if __name__ == "__main__":
    main()
