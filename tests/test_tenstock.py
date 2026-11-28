import numpy as np
import pandas as pd
import pytest

from tenstock import sim, compare


def flat_market(tickers, n=30, price=100.0, vol=1e7, drift=None, tbill=None):
    sess = pd.bdate_range("2026-12-07", periods=n)
    prices = {}
    for i, t in enumerate(tickers):
        g = 1.0 if drift is None else drift[i]
        px = price * g ** np.arange(n)
        prices[t] = pd.DataFrame({"open": px, "close": px, "volume": vol, "dividend": 0.0}, index=sess)
    tb = pd.Series(tbill, index=sess) if tbill is not None else None
    return sim.Market(prices, sess, tb), sess


def test_equal_start_and_costs():
    tick = [f"T{i}" for i in range(10)]
    m, sess = flat_market(tick)
    res = sim.run(m, tick, None)
    w = res.iloc[0][[f"w_{t}" for t in tick]]
    assert np.allclose(w, w.mean(), atol=1e-6)
    # flat prices: value lost only to entry costs, at least the 5 bp floor
    assert res["value"].iloc[0] < 10_000
    assert res["costs"].iloc[0] >= 10_000 * 0.0005 * 0.99


def test_threshold_blocks_small_trades():
    tick = ["A", "B"]
    m, sess = flat_market(tick)
    fn = lambda d, p: {"A": 0.51, "B": 0.49}  # 1 pp move from 50/50: below the 2 pp threshold
    res = sim.run(m, tick, fn, initial={"A": 0.5, "B": 0.5})
    assert res["traded"].iloc[-1] == pytest.approx(res["traded"].iloc[0])


def test_weight_cap_and_turnover_cap():
    tick = [f"T{i}" for i in range(4)]
    m, sess = flat_market(tick)
    fn = lambda d, p: {"T0": 1.0, "T1": 0.0, "T2": 0.0, "T3": 0.0}
    res = sim.run(m, tick, fn)
    # the cap binds at trade time; costs elsewhere can drift it a hair above 25%
    assert res["w_T0"].max() <= 0.255
    day2 = res["traded"].iloc[1] - res["traded"].iloc[0]
    assert day2 <= 0.20 * res["value"].iloc[0] + 1e-6


def test_t_plus_one_settlement():
    tick = ["A", "B"]
    m, sess = flat_market(tick)
    calls = {"n": 0}

    def fn(d, p):
        calls["n"] += 1
        if calls["n"] == 1:
            # sell all of A and buy B the same day: B's purchase must wait for settlement
            return {"A": 0.0, "B": 0.25}
        return None
    res = sim.run(m, tick, fn, initial={"A": 0.5, "B": 0.0})
    # on day 2 only settled cash (about 50%) can buy B; A's proceeds land unsettled
    assert res["cash"].iloc[1] > 0.5 * 10_000


def test_tbill_interest_on_cash():
    m, sess = flat_market(["A"], tbill=5.0)
    res = sim.run(m, ["A"], None, initial={"A": 0.0})
    assert res["value"].iloc[-1] > 10_000


def test_random_portfolios_and_checkpoint():
    tick = [f"T{i}" for i in range(12)]
    drift = [1.001 + 0.0005 * i for i in range(12)]
    m, sess = flat_market(tick + ["SPY"], drift=drift + [1.001])
    pools = {"a": tick[:6], "b": tick[6:]}
    mix = {"a": 3, "b": 2}
    rules = sim.Rules()
    rnd = compare.random_portfolios(m, pools, mix, 0.2, rules, n=20)
    assert rnd.shape[1] == 20
    arms = {"model_A": sim.run(m, tick[-5:], None), "sp500": sim.run(m, ["SPY"], None, initial={"SPY": 1.0})}
    card = compare.checkpoint(arms, rnd, sess[-1])
    assert card.loc["model_A", "random_beaten"] >= 0.5  # strongest drifters
    assert "above_sp500" in card.columns
