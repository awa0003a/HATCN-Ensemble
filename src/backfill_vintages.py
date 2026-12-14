#!/usr/bin/env python3
"""
backfill_vintages.py -- real CDC ILINet "as-published" vintages from Delphi Epidata (needs internet; the sandbox of the
authors could not reach Delphi, so this was tested against a mock server that follows the documented response format).

Why a new loader: the V5 *archive* endpoint holds only the versions recorded since the V5 migration (Oct 2026): a run in
Dec 2026 returned 51 records (9 reference weeks). The legacy fluview endpoint, however, keeps the issue history and
accepts `lag` (weeks between an epiweek and the issue that reported it):
  https://api.delphi.cmu.edu/epidata/fluview/?regions=hhs1,...&epiweeks=201001-201252&lag=0
Documented: result 1 = success, 2 = too many results, -2 = no results; fields epiweek, issue, lag, wili, ili,
release_date. We request lag = 0..MAXLAG (first release and the next revisions) plus the current issue (no lag
parameter; the "settled" value) and rebuild vintages:  available_date = Friday after the issue week (Monday(issue)+11 d),
which is when CDC publishes that week's FluView.

Optional free API key (higher rate limit): environment variable DELPHI_EPIDATA_KEY, or --api-key.

  python backfill_vintages.py --output vintages.csv
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

BASES = ("https://api.delphi.cmu.edu/epidata/fluview/", "https://delphi.cmu.edu/epidata/fluview/")
HHS = [f"hhs{i}" for i in range(1, 11)]


def _mmwr_year_start(year: int) -> pd.Timestamp:
    jan1 = pd.Timestamp(year=year, month=1, day=1)
    sunday = jan1 - pd.Timedelta(days=(jan1.weekday() + 1) % 7)       # Sunday on or before Jan 1
    return sunday if jan1.weekday() in (6, 0, 1, 2) else sunday + pd.Timedelta(days=7)   # week 1 has >= 4 days in Jan


def weeks_in_year(year: int) -> int:
    return int((_mmwr_year_start(year + 1) - _mmwr_year_start(year)).days // 7)


def epiweek_to_monday(epiweek: int) -> pd.Timestamp:
    y, w = divmod(int(epiweek), 100)
    return _mmwr_year_start(y) + pd.Timedelta(weeks=w - 1) + pd.Timedelta(days=1)


def available_date_of_issue(issue: int) -> pd.Timestamp:
    """CDC publishes week W on the Friday after it ends; Monday(W) + 11 days."""
    return epiweek_to_monday(issue) + pd.Timedelta(days=11)


class Fetcher:
    def __init__(self, bases=BASES, api_key=None, pause=0.4, timeout=90):
        mock = os.environ.get("HATCN_DELPHI_MOCK")                      # testing hook: redirect to a local mock server
        if mock:
            bases = [mock.rstrip("/") + "/" + b.rstrip("/").split("/")[-1] + "/" for b in bases]
        self.bases = [b if b.endswith("/") else b + "/" for b in bases]
        self.api_key = api_key or os.environ.get("DELPHI_EPIDATA_KEY") or os.environ.get("DELPHI_EPIDATA_TOKEN")
        self.pause, self.timeout = pause, timeout
        self.base = None
        self.n_requests = 0
        self.errors = []

    def _get(self, params):
        q = {k: v for k, v in params.items() if v is not None}
        if self.api_key:
            q["api_key"] = self.api_key
        last = None
        for base in ([self.base] if self.base else self.bases):
            url = base + "?" + urllib.parse.urlencode(q)
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "HATCN-ILI-Research/15"})
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                    self.base = base
                    self.n_requests += 1
                    time.sleep(self.pause)
                    return payload
                except urllib.error.HTTPError as exc:
                    last = f"HTTP {exc.code} from {base}"
                    if exc.code in (401, 403):
                        break                                          # key/permission problem: do not hammer
                    time.sleep(2 ** attempt * (3 if exc.code == 429 else 1))
                except Exception as exc:                               # network, JSON
                    last = f"{type(exc).__name__}: {exc} ({base})"
                    time.sleep(2 ** attempt)
        self.errors.append(str(last))
        raise RuntimeError(f"Delphi request failed: {last}")

    def rows(self, regions, epiweeks, lag):
        p = self._get({"regions": ",".join(regions), "epiweeks": epiweeks, "lag": lag})
        code = p.get("result")
        if code == 1:
            return p.get("epidata", [])
        if code == -2:
            return []
        if code == 2:
            raise OverflowError("too many results")
        raise RuntimeError(f"Delphi result code {code}: {p.get('message')}")


def _chunks(start_year, end_year, span):
    y = start_year
    while y <= end_year:
        yield y, min(end_year, y + span - 1)
        y += span


def _epiweek_spec(y0, y1, first=None, last=None):
    """Range string covering weeks 01-52 plus the 53rd week of 53-week years."""
    lo = first if first else y0 * 100 + 1
    hi = last if last else y1 * 100 + 52
    parts = [f"{lo}-{hi}"]
    for y in range(y0, y1 + 1):
        if weeks_in_year(y) == 53 and lo <= y * 100 + 53 <= hi + 1:
            parts.append(str(y * 100 + 53))
    return ",".join(parts)


def _fetch_split(fetcher, regions, y0, y1, lag, first, last):
    try:
        return fetcher.rows(regions, _epiweek_spec(y0, y1, first, last), lag)
    except OverflowError:
        if y1 > y0:                                                    # halve the year span
            mid = (y0 + y1) // 2
            return (_fetch_split(fetcher, regions, y0, mid, lag, first, None)
                    + _fetch_split(fetcher, regions, mid + 1, y1, lag, None, last))
        if len(regions) > 1:                                           # one year is still too much: split regions
            h = len(regions) // 2
            return (_fetch_split(fetcher, regions[:h], y0, y1, lag, first, last)
                    + _fetch_split(fetcher, regions[h:], y0, y1, lag, first, last))
        raise


def load_vintages(regions=None, start_epiweek=201001, end_epiweek=None, max_lag=5, span_years=4, fetcher=None,
                  log=print) -> pd.DataFrame:
    """Vintage table: date, available_date, region, ili_percent (wILI), week_system, data_source."""
    regions = list(regions or HHS)
    fetcher = fetcher or Fetcher()
    end_epiweek = end_epiweek or (pd.Timestamp.today().year * 100 + 52)
    y0, y1 = start_epiweek // 100, end_epiweek // 100
    records = []
    for a, b in _chunks(y0, y1, span_years):
        first = start_epiweek if a == y0 else None
        last = end_epiweek if b == y1 else None
        for lag in list(range(max_lag + 1)) + [None]:
            rows = _fetch_split(fetcher, regions, a, b, lag, first, last)
            log(f"  {a}-{b} lag={'current' if lag is None else lag}: {len(rows)} rows")
            records += rows
    if not records:
        raise RuntimeError("Delphi returned no rows at all (check the network, the key and the region names).")
    d = pd.DataFrame(records)
    for col in ("epiweek", "issue"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    val = pd.to_numeric(d.get("wili"), errors="coerce")
    if "ili" in d:
        val = val.fillna(pd.to_numeric(d["ili"], errors="coerce"))
    d = d.assign(ili_percent=val).dropna(subset=["epiweek", "issue", "ili_percent"])
    d["date"] = [epiweek_to_monday(e) for e in d.epiweek.astype(int)]
    d["available_date"] = [available_date_of_issue(i) for i in d.issue.astype(int)]
    d["region"] = d.region.astype(str).str.lower()
    d = d[d.available_date >= d.date]                                 # an issue cannot precede its own week
    out = d[["date", "available_date", "region", "ili_percent"]].assign(
        week_system="MMWR", data_source="CDC_ILINet_Delphi_fluview_issues")
    return out.drop_duplicates(["region", "date", "available_date"], keep="last").sort_values(
        ["region", "date", "available_date"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--regions", default=",".join(HHS))
    ap.add_argument("--start-epiweek", type=int, default=201001)
    ap.add_argument("--end-epiweek", type=int, default=None)
    ap.add_argument("--max-lag", type=int, default=5)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--base-url", default=None, help="override the Delphi fluview URL (testing)")
    a = ap.parse_args()
    f = Fetcher(bases=[a.base_url] if a.base_url else BASES, api_key=a.api_key)
    v = load_vintages(a.regions.split(","), a.start_epiweek, a.end_epiweek, a.max_lag, fetcher=f)
    v.to_csv(a.output, index=False)
    print(f"{len(v):,} vintage records, {v.region.nunique()} regions, {v.date.nunique()} weeks -> {a.output}")


if __name__ == "__main__":
    main()
