"""Build-week history pull (GitHub Actions). Steps can be chosen: python -m tenstock.ops.history prices fred ..."""

from __future__ import annotations

import sys
import traceback

import pandas as pd
import yaml

from tenstock import collect, pools

U = yaml.safe_load(open("tenstock/universe.yaml"))
TEN = [s["ticker"] for s in U["stocks"]]
NAMES = {s["ticker"]: s["company"] for s in U["stocks"]}
# Names searched in other companies' filings (distinctive forms)
XREF_NAME = {"NVDA": "NVIDIA", "MU": "Micron Technology", "VRT": "Vertiv", "LMT": "Lockheed Martin",
             "KTOS": "Kratos", "AVAV": "AeroVironment", "ISRG": "Intuitive Surgical",
             "BSX": "Boston Scientific", "XOM": "Exxon", "JPM": "JPMorgan"}
D = collect.DATA
# SEC central index keys (public EDGAR identifiers) for the ten
CIK = {"NVDA": 1045810, "MU": 723125, "VRT": 1674101, "LMT": 936468, "KTOS": 1069258,
       "AVAV": 1368622, "ISRG": 1035267, "BSX": 885725, "XOM": 34088, "JPM": 19617}


def step_prices():
    (D / "prices").mkdir(parents=True, exist_ok=True)
    for t in TEN + ["SPY"]:
        df = collect.prices(t, "2015-01-01")
        df.to_csv(D / "prices" / f"{t}.csv")
        print(t, len(df), df.index.min().date(), df.index.max().date())


def step_fred():
    s = pd.concat({k: collect.fred(k) for k in collect.FRED_SERIES}, axis=1)
    s.to_csv(D / "fred.csv")
    print("fred", s.shape)


def step_filings():
    rows = []
    for t in TEN:
        cik = CIK[t]
        f = collect.filings(cik)
        f["ticker"] = t
        rows.append(f)
        print(t, cik, len(f))
    pd.concat(rows).to_csv(D / "filings_index.csv", index=False)


def step_texts():
    """Press-release and report text for 8-K, 10-Q and 10-K filings (Form 4 kept as index rows only)."""
    import os
    if not os.environ.get("SEC_CONTACT"):
        print("texts skipped: www.sec.gov requires the SEC_CONTACT secret")
        return
    idx = pd.read_csv(D / "filings_index.csv")
    idx = idx[idx["form"].isin(["8-K", "10-Q", "10-K"])]
    out = D / "texts"
    out.mkdir(exist_ok=True)
    n = 0
    for _, r in idx.iterrows():
        p = out / f"{r['accessionNumber']}.txt"
        if p.exists():
            continue
        try:
            p.write_text(collect.filing_text(int(r["cik"]), r["accessionNumber"], r["primaryDocument"]))
            n += 1
        except Exception as e:
            print("text", r["accessionNumber"], e)
    print("texts written", n)


def step_xrefs():
    (D / "xrefs").mkdir(exist_ok=True)
    for t in TEN:
        cik = CIK[t]
        parts = []
        for y in range(2016, pd.Timestamp.today().year + 1):
            try:
                parts.append(collect.crossrefs(XREF_NAME[t], cik, f"{y}-01-01", f"{y}-12-31"))
            except Exception as e:
                print("xref", t, y, e)
        df = pd.concat([p for p in parts if len(p)], ignore_index=True) if parts else pd.DataFrame()
        df.to_csv(D / "xrefs" / f"{t}.csv", index=False)
        print(t, "xrefs", len(df))


def step_gdelt():
    """Daily tone per query and year, saved after each request so a rerun resumes where it stopped."""
    end = pd.Timestamp.today().normalize()
    part_dir = D / "gdelt_parts"
    part_dir.mkdir(exist_ok=True)
    for k, q in collect.GDELT_QUERIES.items():
        for y in range(2017, end.year + 1):
            p = part_dir / f"{k}_{y}.csv"
            if p.exists() and y < end.year:
                continue
            s, e = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y}-12-31"), end)
            try:
                ser = collect.gdelt_timeline(q, s, e, "timelinetone")
                ser.rename(f"{k}_tone").to_csv(p)
                print("gdelt", k, y, len(ser))
            except Exception as ex:
                print("gdelt", k, y, ex)
    cols = {}
    for k in collect.GDELT_QUERIES:
        parts = [pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0] for f in sorted(part_dir.glob(f"{k}_*.csv"))]
        if parts:
            ser = pd.concat(parts).sort_index()
            cols[f"{k}_tone"] = ser[~ser.index.duplicated(keep="last")]
    if cols:
        pd.DataFrame(cols).sort_index().to_csv(D / "gdelt.csv")
    print("gdelt columns", list(cols))


def step_pools():
    import os
    if not os.environ.get("SEC_CONTACT"):
        print("pools skipped: www.sec.gov requires the SEC_CONTACT secret")
        return
    tm = collect.ticker_map()
    start = (pd.Timestamp.today() - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    pl, stats = pools.build(set(TEN), tm, start)
    yaml.safe_dump({"built": str(pd.Timestamp.today().date()), "pools": pl}, open(D / "pools.yaml", "w"), sort_keys=False)
    stats.to_csv(D / "pools_stats.csv", index=False)


STEPS = {"prices": step_prices, "fred": step_fred, "filings": step_filings, "texts": step_texts,
         "xrefs": step_xrefs, "gdelt": step_gdelt, "pools": step_pools}

if __name__ == "__main__":
    D.mkdir(parents=True, exist_ok=True)
    for name in (sys.argv[1:] or list(STEPS)):
        print(f"== {name}")
        try:
            STEPS[name]()
        except Exception:
            traceback.print_exc()
