"""Train arms A and B on everything known as of a cutoff (default: now).
Only labels whose 20-session forward window has closed by the cutoff are used."""

from __future__ import annotations

import json
import sys

import pandas as pd

from tenstock import features, models
from tenstock.ops import store
from tenstock.scoring import TEN


def feature_table(score_missing: bool, end=None) -> pd.DataFrame:
    sess = store.sessions("2015-06-01", end)
    px = store.load_prices(TEN + ["SPY"])
    return features.build(sess, px, store.scored_docs(score_missing), store.load_xrefs(), store.form4(),
                          store.load_fred(), store.load_gdelt())


def main(cutoff: str | None = None, score_missing: bool = True):
    cutoff = pd.Timestamp(cutoff or pd.Timestamp.today().normalize())
    feat = feature_table(score_missing)
    px = store.load_prices(TEN)
    sess = store.sessions("2015-06-01")
    opens = pd.DataFrame({t: px[t]["open"] for t in TEN}).reindex(sess)
    opens = opens[opens.index <= cutoff]
    tbill = store.load_fred()["DTB3"].reindex(sess).ffill()
    train_dates = [d for d in opens.index if d >= pd.Timestamp("2016-03-01")]
    X, keys = models.windows(feat, pd.DatetimeIndex(train_dates))
    y = models.labels(opens, tbill, keys)
    store.MODELS.mkdir(parents=True, exist_ok=True)
    info = {"cutoff": str(cutoff.date()), "samples": int((y == y).sum())}
    for arm in ("A", "B"):
        m, i = models.train(X, y, arm)
        m.save(store.MODELS / f"{arm}.npz")
        info[arm] = i
        print(arm, i)
    json.dump(info, open(store.MODELS / "train_info.json", "w"), indent=1)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or [None]))
