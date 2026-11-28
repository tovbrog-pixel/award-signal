"""Feature table: about 40 numbers per stock per session, built only from items
available before 8:30 am ET on that session (prices through the prior close)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .scoring import EVENT_TYPES, TEN

STOCK_FEATURES = (
    ["sent_1d", "sent_5d", "surprise_last", "guidance_20d", "docs_5d", "materiality_5d"]
    + [f"ev_{e}_5d" for e in EVENT_TYPES]
    + ["news_sent_1d", "news_count_1d", "form4_20d", "xref_5d", "xref_z", "peer_tone_5d"]
    + ["ret_1d", "ret_5d", "ret_20d", "ret_60d", "vol_20d", "volume_z", "off_high", "rel_spy_60d"]
)
MARKET_FEATURES = ["spy_5d", "spy_20d", "vix", "dgs10_chg20", "oil_chg20", "hy_spread", "usd_chg20"]
GDELT_KEYS = ["oil", "conflict", "sanctions", "fed", "defense_budget", "ai_chips"]
FEATURES = STOCK_FEATURES + MARKET_FEATURES + [f"gdelt_{k}" for k in GDELT_KEYS]


def session_of(available: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Map availability stamps (UTC) to the first session whose 8:30 ET run can see them."""
    cut = pd.DatetimeIndex(sessions).tz_localize("America/New_York") + pd.Timedelta(hours=8, minutes=30)
    cut = cut.tz_convert("UTC")
    a = pd.to_datetime(available, utc=True)
    pos = cut.searchsorted(a, side="right")  # first cutoff strictly after the stamp
    out = pd.Series(pd.NaT, index=available.index, dtype="datetime64[ns]")
    ok = pos < len(sessions)
    out[ok] = pd.DatetimeIndex(sessions)[pos[ok]]
    return out


def _z(s: pd.Series, n: int = 250) -> pd.Series:
    m, sd = s.rolling(n, min_periods=40).mean(), s.rolling(n, min_periods=40).std()
    return ((s - m) / sd.replace(0, np.nan)).clip(-5, 5)


def build(sessions, prices: dict, docs: pd.DataFrame, xrefs: dict, form4: pd.DataFrame,
          fred: pd.DataFrame, gdelt: pd.DataFrame) -> pd.DataFrame:
    """Return a long table indexed by (date, ticker) with FEATURES columns, NaN filled with 0."""
    sessions = pd.DatetimeIndex(sessions)
    docs = docs.copy()
    if len(docs):
        docs["session"] = session_of(docs["available"], sessions)
        docs = docs.dropna(subset=["session"])
    spy = prices["SPY"].reindex(sessions)
    spy_ret = spy["close"].pct_change()
    frames = []
    for t in TEN:
        f = pd.DataFrame(index=sessions)
        d = docs[docs["ticker"] == t] if len(docs) else docs
        filings = d[d["kind"] != "news"] if len(d) else d
        news = d[d["kind"] == "news"] if len(d) else d
        if len(filings):
            g = filings.groupby("session")
            w = filings["materiality"].clip(lower=0.05)
            sent = (filings["sentiment"] * w).groupby(filings["session"]).sum() / w.groupby(filings["session"]).sum()
            f["sent_1d"] = sent.reindex(sessions)
            f["sent_5d"] = sent.reindex(sessions).rolling(5, min_periods=1).mean()
            surp = filings[filings["events"].apply(lambda e: "earnings" in e)].groupby("session")["surprise"].mean()
            f["surprise_last"] = surp.reindex(sessions).ffill(limit=70)
            f["guidance_20d"] = g["guidance_change"].sum().reindex(sessions).fillna(0).rolling(20, min_periods=1).sum()
            f["docs_5d"] = g.size().reindex(sessions).fillna(0).rolling(5, min_periods=1).sum()
            f["materiality_5d"] = g["materiality"].max().reindex(sessions).fillna(0).rolling(5, min_periods=1).max()
            for e in EVENT_TYPES:
                c = filings["events"].apply(lambda ev: e in ev).groupby(filings["session"]).sum()
                f[f"ev_{e}_5d"] = c.reindex(sessions).fillna(0).rolling(5, min_periods=1).sum()
        if len(news):
            gn = news.groupby("session")
            f["news_sent_1d"] = gn["sentiment"].mean().reindex(sessions)
            f["news_count_1d"] = gn.size().reindex(sessions).fillna(0)
        if form4 is not None and len(form4):
            f4 = form4[form4["ticker"] == t]
            s4 = session_of(f4["available"], sessions).value_counts().reindex(sessions).fillna(0)
            f["form4_20d"] = s4.rolling(20, min_periods=1).sum()
        x = xrefs.get(t)
        if x is not None and len(x):
            sx = session_of(x["available"], sessions).value_counts().reindex(sessions).fillna(0)
            f["xref_5d"] = sx.rolling(5, min_periods=1).sum()
            f["xref_z"] = _z(sx.rolling(20, min_periods=1).sum())
        if len(docs):
            tone = docs[docs["ticker"] != t]["mentions"].apply(lambda m: m.get(t, np.nan) if isinstance(m, dict) else np.nan)
            peer = tone.groupby(docs.loc[tone.index, "session"]).mean()
            f["peer_tone_5d"] = peer.reindex(sessions).rolling(5, min_periods=1).mean()
        px = prices[t].reindex(sessions)
        c = px["close"]
        # prices through the prior close only: shift by one session
        r = c.pct_change()
        f["ret_1d"] = r.shift(1)
        f["ret_5d"] = c.pct_change(5).shift(1)
        f["ret_20d"] = c.pct_change(20).shift(1)
        f["ret_60d"] = c.pct_change(60).shift(1)
        f["vol_20d"] = r.rolling(20).std().shift(1)
        f["volume_z"] = _z(px["volume"], 60).shift(1)
        f["off_high"] = (c / c.rolling(252, min_periods=20).max() - 1).shift(1)
        f["rel_spy_60d"] = (c.pct_change(60) - spy["close"].pct_change(60)).shift(1)
        f["ticker"] = t
        frames.append(f)
    long = pd.concat(frames)
    mk = pd.DataFrame(index=sessions)
    mk["spy_5d"] = spy["close"].pct_change(5).shift(1)
    mk["spy_20d"] = spy["close"].pct_change(20).shift(1)
    fr = fred.reindex(sessions).ffill().shift(1)  # FRED values post with a lag; use the prior day's
    mk["vix"] = fr.get("VIXCLS") / 100.0
    mk["dgs10_chg20"] = fr.get("DGS10").diff(20) / 100.0
    mk["oil_chg20"] = fr.get("DCOILWTICO").pct_change(20)
    mk["hy_spread"] = fr.get("BAMLH0A0HYM2") / 100.0
    mk["usd_chg20"] = fr.get("DTWEXBGS").pct_change(20)
    gd = gdelt.reindex(sessions).ffill().shift(1) if gdelt is not None and len(gdelt) else pd.DataFrame(index=sessions)
    for k in GDELT_KEYS:
        col = f"{k}_tone"
        mk[f"gdelt_{k}"] = _z(gd[col]) if col in gd else 0.0
    long = long.join(mk, how="left")
    long.index.name = "date"
    long = long.reset_index().set_index(["date", "ticker"])
    for c in FEATURES:
        if c not in long:
            long[c] = 0.0
    return long[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
