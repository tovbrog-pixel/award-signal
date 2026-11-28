"""Comparison pools: 30 to 50 US-listed stocks per group from SEC industry (SIC) codes,
ranked by recent dollar volume, the ten test stocks excluded. Frozen before the first trade."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pandas as pd

from . import collect

GROUP_SIC = {
    "ai_hardware": [3674, 3672, 3572, 3576, 3577, 3679, 3585, 3612, 3613, 3621],
    "defense": [3812, 3721, 3724, 3728, 3760, 3761, 3764, 3769, 3480, 3489, 3795, 3663],
    "medical_devices": [3841, 3842, 3843, 3844, 3845, 3851],
    "world_events": [1311, 2911, 1381, 1389, 6021, 6022, 6211],
}
POOL_SIZE = 40
MIN_PRICE = 5.0
MIN_ADV = 10e6
ATOM = "{http://www.w3.org/2005/Atom}"


def companies_by_sic(sic: int) -> list[int]:
    ciks, start = [], 0
    while start < 1000:
        url = (f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&SIC={sic}&type=10-K"
               f"&dateb=&owner=include&count=100&start={start}&output=atom")
        root = ET.fromstring(collect.get(url, collect.SEC_UA, pause=0.15))
        entries = root.findall(f"{ATOM}entry")
        for e in entries:
            m = re.search(r"CIK=(\d+)", ET.tostring(e, encoding="unicode")) or \
                re.search(r"<cik>(\d+)</cik>", ET.tostring(e, encoding="unicode"))
            if m:
                ciks.append(int(m.group(1)))
        if len(entries) < 100:
            break
        start += 100
    return ciks


def build(exclude: set, tmap: pd.DataFrame, lookback_start: str) -> tuple[dict, pd.DataFrame]:
    tmap = tmap[tmap["exchange"].isin(["NYSE", "Nasdaq", "NYSE American"])]
    pools, stats = {}, []
    for group, sics in GROUP_SIC.items():
        ciks = set()
        for s in sics:
            try:
                ciks |= set(companies_by_sic(s))
            except Exception as e:
                print(f"SIC {s}: {e}")
        cand = tmap[tmap["cik"].isin(ciks) & ~tmap["ticker"].isin(exclude)]
        cand = cand.drop_duplicates("cik")
        rows = []
        for t in cand["ticker"]:
            if not re.fullmatch(r"[A-Z]{1,5}", str(t)):
                continue
            try:
                px = collect.prices(t, lookback_start)
            except Exception:
                continue
            px = px.tail(60)
            if len(px) < 40:
                continue
            adv = float((px["close"] * px["volume"]).mean())
            price = float(px["close"].iloc[-1])
            rows.append({"group": group, "ticker": t, "adv": adv, "price": price})
        df = pd.DataFrame(rows)
        if len(df):
            df = df[(df["price"] >= MIN_PRICE) & (df["adv"] >= MIN_ADV)].sort_values("adv", ascending=False)
            pools[group] = df["ticker"].head(POOL_SIZE).tolist()
            stats.append(df.head(POOL_SIZE))
        print(f"{group}: {len(ciks)} SEC companies, {len(cand)} listed, {len(pools.get(group, []))} in pool")
    return pools, pd.concat(stats) if stats else pd.DataFrame()
