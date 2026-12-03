"""Daily run (GitHub Actions, 8:30 am ET on trading days):
update data -> score new items -> set today's targets for arms A and B -> replay all arms
through the last known open -> write results and, after a checkpoint, the scorecard."""

from __future__ import annotations

import json
import sys
import traceback

import numpy as np
import pandas as pd
import yaml

from tenstock import collect, compare, models, sim
from tenstock.ops import store, train
from tenstock.ops.history import CIK, XREF_NAME
from tenstock.scoring import TEN

D = collect.DATA
START = pd.Timestamp(store.U["first_trade_open"])
NEWS_QUERY = {t: f'"{c}"' for t, c in store.NAMES.items()}
NEWS_QUERY.update({"MU": '"Micron"', "XOM": '"Exxon"', "JPM": '"JPMorgan"', "KTOS": '"Kratos Defense"'})


def pool_tickers() -> list:
    p = D / "pools.yaml"
    if not p.exists():
        return []
    pl = yaml.safe_load(open(p))["pools"]
    return sorted({t for v in pl.values() for t in v})


def update_prices():
    (D / "prices").mkdir(parents=True, exist_ok=True)
    for t in TEN + ["SPY"] + pool_tickers():
        p = D / "prices" / f"{t}.csv"
        try:
            old = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else None
            since = (old.index.max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d") if old is not None else "2025-06-01"
            new = collect.prices(t, since)
            df = new if old is None else pd.concat([old[old.index < new.index.min()], new])
            df.to_csv(p)
        except Exception as e:
            print("price", t, e)


def update_fred():
    try:
        pd.concat({k: collect.fred(k) for k in collect.FRED_SERIES}, axis=1).to_csv(D / "fred.csv")
    except Exception as e:
        print("fred", e)


def update_news():
    p = D / "news.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["ticker", "title", "source", "link", "available"])
    rows = []
    for t, q in NEWS_QUERY.items():
        try:
            df = collect.google_news(q)
            df["ticker"] = t
            rows.append(df)
        except Exception as e:
            print("news", t, e)
    if rows:
        new = pd.concat(rows)
        new["available"] = new["available"].astype(str)
        allr = pd.concat([old, new[old.columns]]).drop_duplicates(["ticker", "link"], keep="first")
        allr.to_csv(p, index=False)


def update_filings():
    idx = store.filings_index()
    fresh = []
    for t in TEN:
        cik = CIK[t]
        try:
            f = collect.filings(cik, since=(pd.Timestamp.today() - pd.Timedelta(days=30)).strftime("%Y-%m-%d"))
            f["ticker"] = t
            fresh.append(f)
        except Exception as e:
            print("filings", t, e)
    if fresh:
        allf = pd.concat([idx.astype({"available": str}), pd.concat(fresh).astype({"available": str})])
        allf = allf.drop_duplicates("accessionNumber", keep="first")
        allf.to_csv(D / "filings_index.csv", index=False)
        for _, r in pd.concat(fresh).iterrows():
            if r["form"] in ("8-K", "10-Q", "10-K"):
                p = D / "texts" / f"{r['accessionNumber']}.txt"
                if not p.exists():
                    try:
                        p.write_text(collect.filing_text(int(r["cik"]), r["accessionNumber"], r["primaryDocument"]))
                    except Exception as e:
                        print("text", r["accessionNumber"], e)


def update_xrefs():
    s = (pd.Timestamp.today() - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    e = pd.Timestamp.today().strftime("%Y-%m-%d")
    for t in TEN:
        p = D / "xrefs" / f"{t}.csv"
        cik = CIK[t]
        try:
            new = collect.crossrefs(XREF_NAME[t], cik, s, e)
            old = pd.read_csv(p) if p.exists() and p.stat().st_size > 5 else pd.DataFrame()
            allx = pd.concat([old, new.astype({"available": str, "ciks": str})]) if len(new) else old
            if len(allx):
                allx.drop_duplicates(["file_date", "form", "names"]).to_csv(p, index=False)
        except Exception as ex:
            print("xref", t, ex)


def update_gdelt():
    """Last 30 days of tone per query, kept in its own file so it never collides with the history job."""
    p = D / "gdelt_live.csv"
    end = pd.Timestamp.today().normalize()
    cols = {}
    for k, q in collect.GDELT_QUERIES.items():
        try:
            cols[f"{k}_tone"] = collect.gdelt_timeline(q, end - pd.Timedelta(days=30), end, "timelinetone")
        except Exception as e:
            print("gdelt", k, e)
    if cols:
        new = pd.DataFrame(cols)
        old = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else pd.DataFrame()
        allg = pd.concat([old[old.index < new.index.min()] if len(old) else old, new]).sort_index()
        allg.to_csv(p)


def next_session(now_et: pd.Timestamp) -> pd.Timestamp | None:
    """First session whose 9:30 ET open is still ahead of now."""
    sess = store.sessions(str((now_et - pd.Timedelta(days=1)).date()), str((now_et + pd.Timedelta(days=12)).date()))
    for d in sess:
        if d + pd.Timedelta(hours=9, minutes=30) > now_et.tz_localize(None):
            return d
    return None


def decide(now_et: pd.Timestamp) -> None:
    """Set targets for the next session not yet opened. Runs may come late or early (GitHub
    delays scheduled runs); any run before that open rewrites the targets with everything
    published before the 8:30 ET cutoff, so the last run before the open wins."""
    day = next_session(now_et)
    if day is None or day <= START:
        print("no decision: next session", day)
        return
    feat = train.feature_table(score_missing=True, end=str(day.date()))
    X, keys = models.windows(feat, pd.DatetimeIndex([day]))
    if not keys:
        print("no feature window for", day.date())
        return
    tick = [k[1] for k in keys]
    for arm in ("A", "B"):
        out = D / "targets" / arm / f"{day.date()}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        m = models.MLP.load(store.MODELS / f"{arm}.npz")
        w = models.target_weights(m, X, tick)
        json.dump({k: float(v) for k, v in w.items()}, open(out, "w"), indent=1)
        print(arm, day.date(), "set at", now_et.strftime("%Y-%m-%d %H:%M ET"), {k: round(float(v), 3) for k, v in w.items()})


def target_fn_from_files(arm: str):
    def fn(d, p):
        f = D / "targets" / arm / f"{d.date()}.json"
        return json.load(open(f)) if f.exists() else None
    return fn


def market_for(tickers, sess) -> sim.Market:
    px = store.load_prices(tickers)
    tb = store.load_fred()["DTB3"]
    return sim.Market(px, sess, tb)


def replay() -> None:
    sess_all = store.sessions(str(START.date()))
    px = store.load_prices(TEN + ["SPY"])
    last_open = min(px[t].index.max() for t in TEN + ["SPY"])
    sess = sess_all[sess_all <= last_open]
    if not len(sess):
        print("trading has not started")
        return
    rules = sim.Rules()
    m = market_for(TEN + ["SPY"], sess)
    arms = {
        "model_A": sim.run(m, TEN, target_fn_from_files("A"), rules),
        "model_B": sim.run(m, TEN, target_fn_from_files("B"), rules),
        "equal_weight": sim.run(m, TEN, compare.equal_weight_fn(TEN), rules),
        "sp500": sim.run(m, ["SPY"], None, rules, initial={"SPY": 1.0}),
    }
    out = D / "results"
    out.mkdir(parents=True, exist_ok=True)
    for k, v in arms.items():
        v.to_csv(out / f"{k}.csv")
    pd.DataFrame({k: v["value"] for k, v in arms.items()}).to_csv(out / "values.csv")
    summary = {"as_of": str(sess[-1].date()), "values": {k: round(float(v["value"].iloc[-1]), 2) for k, v in arms.items()}}
    for cp in store.U["checkpoints"]:
        d = pd.Timestamp(cp["close"])
        card_p = out / f"checkpoint_{cp['label']}.csv"
        if sess[-1] >= d and not card_p.exists():
            pl = yaml.safe_load(open(D / "pools.yaml"))["pools"]
            pool_t = sorted({t for v in pl.values() for t in v})
            pm = market_for(pool_t, sess[sess <= d])
            rnd = {}
            for arm in ("model_A", "model_B"):
                to = sim.turnover(arms[arm].loc[:d], rules.start_cash)
                probe = compare.draw_tickers(pl, store.U["group_mix"], np.random.default_rng(0))
                p = compare.calibrate_p(pm, probe, to, rules)
                rnd[arm] = compare.random_portfolios(pm, pl, store.U["group_mix"], p, rules, n=1000)
            card = compare.checkpoint({k: v.loc[:d] for k, v in arms.items()}, None, d)
            for arm, r in rnd.items():
                card.loc[arm, "random_beaten"] = compare.share_beaten(float(card.loc[arm, "value"]), r.iloc[-1])
            card.to_csv(card_p)
            summary[cp["label"]] = card.round(4).reset_index().to_dict("records")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summary["values"]))


STEPS = {"prices": update_prices, "fred": update_fred, "news": update_news, "filings": update_filings,
         "xrefs": update_xrefs, "gdelt": update_gdelt}

if __name__ == "__main__":
    now_et = pd.Timestamp.now(tz="America/New_York")
    for name, fn in STEPS.items():
        try:
            fn()
        except Exception:
            traceback.print_exc()
    if "--no-decide" not in sys.argv:
        try:
            decide(now_et)
        except Exception:
            traceback.print_exc()
    try:
        replay()
    except Exception:
        traceback.print_exc()
