"""The learned technical model: on synthetic prices where trends persist, it should find momentum,
and its honest out-of-sample test should rank future winners above losers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import factors  # noqa: E402
from build_data import parse_extra  # noqa: E402


def _market(seed=1, n=700, k=80):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-06-01", periods=n)
    drift = rng.normal(0, 0.0008, k)  # persistent per-stock drift = momentum is real here
    r = rng.normal(0, 0.017, (n, k)) + drift
    C = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=idx, columns=[f"S{i}" for i in range(k)])
    V = pd.DataFrame(rng.lognormal(10, 0.3, (n, k)), index=idx, columns=C.columns)
    C["SPY"] = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    syms = [c for c in C.columns if c != "SPY"]
    return C, V, {s: "SPY" for s in syms}, {s: f"g{i % 4}" for i, s in enumerate(syms)}


def test_model_learns_momentum_and_validates_out_of_sample():
    C, V, bench, groups = _market()
    mk = factors.markets(C, V, bench, groups)
    m = factors.fit(mk)
    assert m["weights"]["mom_12_1"] > 0 and m["stats"]["mom_12_1"]["ic"] > 0
    o = m["oos"]
    assert o["ic"] > 0 and o["top20"]["x3m"] > o["bottom20"]["x3m"] and len(o["folds"]) >= 2
    assert 0 < m["trust"] <= 1 and m["horizon"] in ("x1m", "x3m")
    live = factors.live(m, mk)
    assert len(live) == 80
    one = next(iter(live.values()))
    assert -1 <= one["score"] <= 1 and one["parts"] and one["edge"]["n"] > 0


def test_scores_are_bounded_and_monotonic():
    br = {"mom_6m": list(np.linspace(-0.5, 0.5, factors.NQ))}
    sc = factors.score_values(pd.DataFrame({"mom_6m": [-2, -0.5, 0, 0.5, 2], "trend": [1, 0, -1, 3, None]}), br)
    assert list(sc["mom_6m"]) == [-1, -1, 0, 1, 1]
    assert sc["trend"].iloc[3] == 1 and np.isnan(sc["trend"].iloc[4])


def test_parse_extra():
    now = 1_800_000_000
    res = {"earningsTrend": {"trend": [
        {"period": "0y", "epsTrend": {"current": 5.5, "30daysAgo": 5.0, "90daysAgo": 4.8},
         "epsRevisions": {"upLast30days": 5, "downLast30days": 1}},
        {"period": "+1y", "epsTrend": {"current": 6.6, "30daysAgo": 6.0, "90daysAgo": 6.0},
         "epsRevisions": {"upLast30days": 4, "downLast30days": 0}, "earningsEstimate": {"growth": 0.2}}]},
        "recommendationTrend": {"trend": [{"period": "0m", "strongBuy": 10, "buy": 5, "hold": 1, "sell": 0, "strongSell": 0},
                                          {"period": "-3m", "strongBuy": 5, "buy": 5, "hold": 5, "sell": 1, "strongSell": 0}]},
        "upgradeDowngradeHistory": {"history": [
            {"epochGradeDate": now - 86400 * 10, "action": "up", "priceTargetAction": "Raises"},
            {"epochGradeDate": now - 86400 * 20, "action": "main", "priceTargetAction": "Raises"},
            {"epochGradeDate": now - 86400 * 200, "action": "down", "priceTargetAction": "Lowers"}]},
        "netSharePurchaseActivity": {"buyInfoCount": 3, "sellInfoCount": 1, "netPercentInsiderShares": 0.01}}
    x = parse_extra(res, now=now)
    assert abs(x["eps_rev_30d"] - 0.1) < 1e-9 and x["rev_up_30d"] == 9 and x["rev_down_30d"] == 1
    assert x["eps_growth_next_y"] == 0.2 and x["rec_change_3m"] < 0
    assert (x["upgrades_90d"], x["downgrades_90d"], x["pt_raises_90d"], x["pt_lowers_90d"]) == (1, 0, 2, 0)
    assert x["insider_buys"] == 3 and x["insider_net_pct"] == 0.01
    assert parse_extra({}) == {}
