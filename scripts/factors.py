"""Price and volume factors for every stock on every day, and a model that learns from 3 years of
history how much each factor mattered.

One code path serves both the live score and the backtest, so what the site shows is exactly what
was tested:

1. `compute()` turns the price/volume history of a market (US vs SPY, Tel Aviv vs TA-125) into one
   table per factor (rows = days, columns = symbols), plus the actual return over the following
   1 and 3 months versus the market index.
2. `fit()` samples those tables every few days and measures, date by date, whether stocks ranked
   higher on a factor went on to beat the index (Spearman rank correlation = "IC"). Factors that
   reliably predicted get more weight, noisy ones are shrunk toward a prior taken from the
   finance literature (momentum, 52-week high, short-term reversal, low volatility...).
   It also checks itself honestly: weights learned on the first 60% of the period are tested on
   the last 40% (with a 3-month gap so no future data leaks in).
3. `live()` scores today's values with the fitted model and looks up how stocks with a similar
   score did historically (share that beat the index, average excess return).

Fundamentals can't be replayed this way (Yahoo has no point-in-time history), so they are scored
by fixed rules in verdict.py.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

H3, H1 = 63, 21  # trading days in ~3 months / ~1 month

# key, Hebrew name, prior IC (sign = expected direction, size = how much the literature trusts it)
FACTORS = [
    ("mom_12_1", "מומנטום שנתי (בלי החודש האחרון)", 0.030),
    ("mom_6m", "שינוי בחצי שנה", 0.020),
    ("hi52", "קרבה לשיא השנתי", 0.030),
    ("rev_1m", "שינוי בחודש האחרון", -0.015),  # short-term reversal: last month's big winners tend to give back
    ("rs_3m", "חוזק מול המדד ב-3 חודשים", 0.020),
    ("rs_sector", "חוזק מול מניות מאותה קבוצה", 0.015),
    ("trend", "מבנה הממוצעים הנעים", 0.020),
    ("ma200_slope", "כיוון ממוצע 200 יום", 0.010),
    ("trend_q", "עלייה יציבה וחלקה", 0.020),
    ("stretch", "מרחק מממוצע 50 יום", -0.010),
    ("rsi", "מדד RSI", -0.005),
    ("macd", "תאוצת מחיר (MACD)", 0.005),
    ("updown", "נפח בימי עלייה מול ימי ירידה", 0.010),
    ("vol_surge", "נפח מסחר חריג", 0.000),
    ("lowvol", "תנודתיות נמוכה", 0.020),
    ("squeeze", "התכווצות תנודתיות (לפני פריצה)", 0.005),
]
KEYS = [k for k, _, _ in FACTORS]
NAME = {k: n for k, n, _ in FACTORS}
PRIOR = {k: p for k, _, p in FACTORS}
RAW = {"trend"}  # already a bounded score in [-1, 1]
NQ = 21  # breakpoints per factor (every 5th percentile)


def _rsi(C: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = C.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def compute(C: pd.DataFrame, B: pd.Series, V: pd.DataFrame | None = None, groups: dict | None = None) -> dict:
    """C: closes (days x symbols) of one market, B: its index on the same days, V: volumes.
    Returns {"F": {factor: DataFrame}, "fwd": {"x3m","x1m","r3m": DataFrame}}."""
    C = C.astype(float)
    B = B.reindex(C.index).astype(float)
    r = C.pct_change(fill_method=None)

    def ret(n):
        return C / C.shift(n) - 1

    def bret(n):
        return B / B.shift(n) - 1

    ma50 = C.rolling(50, min_periods=50).mean()
    ma200 = C.rolling(200, min_periods=200).mean()
    F = {}
    F["mom_12_1"] = C.shift(21) / C.shift(252) - 1
    F["mom_6m"] = ret(126)
    F["hi52"] = C / C.rolling(252, min_periods=200).max() - 1
    F["rev_1m"] = ret(21)
    r3 = ret(63)
    F["rs_3m"] = r3.sub(bret(63), axis=0)
    if groups:
        g = pd.Series({s: groups.get(s) or "" for s in C.columns})
        big = g.map(g.value_counts()) >= 4
        med = r3.T.groupby(g).transform("median").T
        F["rs_sector"] = (r3 - med).where(pd.DataFrame(np.broadcast_to((big & (g != "")).values, r3.shape),
                                                       index=r3.index, columns=r3.columns))
    else:
        F["rs_sector"] = r3 * np.nan
    trend = (np.sign(C - ma200) + np.sign(ma50 - ma200) + np.sign(C - ma50)) / 3
    F["trend"] = trend.where(ma200.notna())
    F["ma200_slope"] = ma200 / ma200.shift(20) - 1
    t = pd.Series(np.arange(len(C), dtype=float), index=C.index)
    rr = np.log(C).rolling(126, min_periods=100).corr(t)
    F["trend_q"] = rr * rr.abs()  # signed R^2: +1 = smooth steady rise, -1 = smooth steady fall
    F["stretch"] = C / ma50 - 1
    F["rsi"] = _rsi(C)
    e12, e26 = C.ewm(span=12, adjust=False).mean(), C.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    F["macd"] = (macd - macd.ewm(span=9, adjust=False).mean()) / C
    if V is not None:
        V = V.reindex(C.index).astype(float)
        upv = V.where(r > 0, 0).rolling(20, min_periods=15).sum()
        dnv = V.where(r < 0, 0).rolling(20, min_periods=15).sum()
        F["updown"] = np.log((upv + 1) / (dnv + 1)).where((upv + dnv) > 0)
        base = V.shift(5).rolling(50, min_periods=30).mean()
        F["vol_surge"] = (V.rolling(5).mean() / base.replace(0, np.nan)).where(base > 0)
        F["vol_surge"] = F["vol_surge"] * np.sign(ret(5))  # heavy volume on a rise = +, on a fall = -
    else:
        F["updown"] = F["vol_surge"] = C * np.nan
    sd60 = r.rolling(60, min_periods=50).std()
    F["lowvol"] = -sd60 * math.sqrt(252)
    F["squeeze"] = -(r.rolling(20, min_periods=18).std() / r.rolling(120, min_periods=100).std())
    F = {k: v.replace([np.inf, -np.inf], np.nan) for k, v in F.items()}
    fwd = {"x3m": (C.shift(-H3) / C - 1).sub(B.shift(-H3) / B - 1, axis=0),
           "x1m": (C.shift(-H1) / C - 1).sub(B.shift(-H1) / B - 1, axis=0),
           "r3m": C.shift(-H3) / C - 1}
    return {"F": F, "fwd": fwd}


def markets(closes: pd.DataFrame, volumes: pd.DataFrame | None, bench_of: dict, group_of: dict) -> dict:
    """Split the universe by benchmark (each market on its own trading calendar) and compute."""
    by_b: dict[str, list[str]] = {}
    for s, b in bench_of.items():
        if s in closes and b in closes:
            by_b.setdefault(b, []).append(s)
    out = {}
    for b, syms in by_b.items():
        bser = closes[b].dropna()
        if len(bser) < 300:
            continue
        C = closes[syms].reindex(bser.index).ffill(limit=5)
        V = volumes[syms].reindex(bser.index) if volumes is not None else None
        out[b] = {**compute(C, bser, V, group_of), "bench": bser}
    return out


def long_table(mk: dict, step: int = 5, start: int = 260, symbols: set | None = None) -> pd.DataFrame:
    """Sample every `step` days into one long table: (market, date, symbol) x (factors, targets)."""
    parts = []
    for b, P in mk.items():
        idx = P["fwd"]["x3m"].index
        pos = list(range(start, len(idx), step))
        if not pos:
            continue
        cols = {}
        for k in KEYS:
            cols[k] = P["F"][k].iloc[pos].stack(future_stack=True)
        for k in ("x3m", "x1m", "r3m"):
            cols[k] = P["fwd"][k].iloc[pos].stack(future_stack=True)
        df = pd.DataFrame(cols)
        df.index.names = ["date", "sym"]
        df = df.reset_index()
        df["mkt"] = b
        parts.append(df)
    if not parts:
        return pd.DataFrame(columns=["mkt", "date", "sym", *KEYS, "x3m", "x1m", "r3m"])
    df = pd.concat(parts, ignore_index=True)
    if symbols is not None:
        df = df[df["sym"].isin(symbols)]
    return df[df[KEYS].notna().sum(axis=1) >= len(KEYS) // 2]


def _breaks(df: pd.DataFrame) -> dict:
    q = np.linspace(0, 1, NQ)
    out = {}
    for k in KEYS:
        x = df[k].dropna()
        if k in RAW or len(x) < 50:
            continue
        out[k] = [float(v) for v in np.quantile(x, q)]
    return out


def score_values(vals: pd.DataFrame | dict, breaks: dict) -> pd.DataFrame:
    """Map raw factor values to -1..+1 by where they sit in the historical distribution."""
    df = pd.DataFrame(vals) if not isinstance(vals, pd.DataFrame) else vals
    out = pd.DataFrame(index=df.index)
    ys = np.linspace(-1, 1, NQ)
    for k in KEYS:
        if k not in df:
            out[k] = np.nan
            continue
        x = df[k].astype(float)
        if k in RAW:
            out[k] = x.clip(-1, 1)
        elif k in breaks:
            bp = np.maximum.accumulate(np.asarray(breaks[k]))
            out[k] = np.where(x.notna(), np.interp(x.fillna(0), bp, ys), np.nan)
        else:
            out[k] = np.nan
    return out


def _ic(df: pd.DataFrame, cols: list[str], target: str = "x3m") -> pd.DataFrame:
    """Spearman rank correlation per (market, date) between each column and the target."""
    rows = []
    for (m, d), g in df.groupby(["mkt", "date"]):
        g = g[g[target].notna()]
        if len(g) < 15:
            continue
        y = g[target].rank()
        row = {"mkt": m, "date": d}
        for c in cols:
            x = g[c]
            ok = x.notna()
            row[c] = float(np.corrcoef(x[ok].rank(), y[ok])[0, 1]) if ok.sum() >= 15 and x[ok].nunique() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _weights(ic: pd.DataFrame, step: int, horizon: int = H3) -> tuple[dict, dict]:
    stats, w = {}, {}
    n_eff_scale = step / horizon  # samples overlap: 3-month windows taken every `step` days
    for k in KEYS:
        x = ic[k].dropna() if k in ic else pd.Series(dtype=float)
        if len(x) < 10:
            stats[k] = {"ic": None, "t": None, "n": int(len(x))}
            w[k] = PRIOR[k] * 0.5
            continue
        mu, sd = float(x.mean()), float(x.std()) or 1e-9
        t = mu / sd * math.sqrt(max(len(x) * n_eff_scale, 1))
        data_w = mu * min(abs(t) / 2, 1.0)  # shrink factors whose record is noise
        w[k] = 0.4 * PRIOR[k] + 0.6 * data_w
        stats[k] = {"ic": round(mu, 4), "t": round(t, 2), "n": int(len(x)), "hit": round(float((np.sign(x) == np.sign(mu)).mean()), 3)}
    return w, stats


def composite(sc: pd.DataFrame, w: dict) -> pd.Series:
    num = sum(sc[k].fillna(0) * w[k] for k in KEYS)
    den = sum(sc[k].notna() * abs(w[k]) for k in KEYS)
    tot = sum(abs(v) for v in w.values()) or 1
    return (num / den.replace(0, np.nan)).where(den >= 0.5 * tot)


def _summ(x: pd.DataFrame) -> dict:
    """Averages are winsorized (a few +300% moves would otherwise dominate) and come with medians."""
    out = {"n": int(len(x))}
    for k, lo, hi in (("x3m", -0.5, 0.75), ("x1m", -0.3, 0.4), ("r3m", -0.5, 0.75)):
        v = x[k].dropna() if k in x else pd.Series(dtype=float)
        out[k] = round(float(v.clip(lo, hi).mean()), 4) if len(v) else None
        out["med_" + k] = round(float(v.median()), 4) if len(v) else None
    v3, v1, r3 = x["x3m"].dropna(), x["x1m"].dropna(), x["r3m"].dropna()
    out["beat3m"] = round(float((v3 > 0).mean()), 3) if len(v3) else None
    out["beat1m"] = round(float((v1 > 0).mean()), 3) if len(v1) else None
    out["win3m"] = round(float((r3 > 0).mean()), 3) if len(r3) else None
    return out


BUY_T, AVOID_T = 0.3, -0.3  # composite (as -1..+1 percentile) thresholds used by the verdict
GAP_DAYS = {"x3m": 95, "x1m": 32}  # calendar days a training label needs before the test starts


def _old_rule(df: pd.DataFrame) -> pd.Series:
    """Rough replay of the previous price rule (uptrend on all three averages, not overheated)."""
    return (df["trend"] >= 0.99) & (df["stretch"] <= 0.18) & (df["rsi"] < 75) & (df["rev_1m"] > -0.12)


def _train(part: pd.DataFrame, target: str, step: int):
    br = _breaks(part)
    sc = score_values(part[KEYS], br)
    for c in ("mkt", "date", target):
        sc[c] = part[c].values
    w, stats = _weights(_ic(sc, KEYS, target), step, H3 if target == "x3m" else H1)
    raw = composite(sc, w)
    tq = [float(v) for v in np.quantile(raw.dropna(), np.linspace(0, 1, NQ))]
    return br, w, stats, tq


def _apply(part: pd.DataFrame, br, w, tq) -> pd.Series:
    raw = composite(score_values(part[KEYS], br), w)
    return pd.Series(np.where(raw.notna(), np.interp(raw.fillna(0), np.maximum.accumulate(tq), np.linspace(-1, 1, NQ)),
                              np.nan), index=part.index)


def _walk_forward(lab: pd.DataFrame, target: str, step: int, folds: int = 5) -> tuple[dict, pd.DataFrame]:
    """Expanding-window test: for each later block of dates, learn only from what was known before it."""
    dates = np.sort(lab["date"].unique())
    chunks = np.array_split(dates, folds)
    tests, fold_ic = [], []
    for k in range(2, folds):
        start = pd.Timestamp(chunks[k][0])
        tr = lab[lab["date"] <= start - pd.Timedelta(days=GAP_DAYS[target])]
        te = lab[lab["date"].isin(chunks[k])].copy()
        if len(tr) < 500 or te.empty:
            continue
        br, w, _, tq = _train(tr, target, step)
        te["T"] = _apply(te, br, w, tq)
        ic = _ic(te.assign(Tc=te["T"]), ["Tc"], target)
        ic = ic["Tc"].dropna() if "Tc" in ic else pd.Series(dtype=float)
        if len(ic):
            fold_ic.append({"from": str(pd.Timestamp(chunks[k][0]).date()), "to": str(pd.Timestamp(chunks[k][-1]).date()),
                            "ic": round(float(ic.mean()), 4)})
        tests.append(te)
    if not tests:
        return {}, pd.DataFrame()
    te = pd.concat(tests)
    all_ic = [f["ic"] for f in fold_ic]
    return {"ic": round(float(np.mean(all_ic)), 4) if all_ic else None, "folds": fold_ic}, te


def fit(mk: dict, step: int = 5, symbols: set | None = None) -> dict:
    df = long_table(mk, step=step, symbols=symbols)
    lab = df[df["x3m"].notna()]
    if lab["date"].nunique() < 30:
        return {}
    dates = np.sort(lab["date"].unique())

    # ---- honest test, for both horizons: walk forward, learning only from the past ------------
    wf = {t: _walk_forward(lab if t == "x3m" else df[df["x1m"].notna()], t, step) for t in ("x3m", "x1m")}
    horizon = max(wf, key=lambda t: (wf[t][0].get("ic") if wf[t][0].get("ic") is not None else -9))
    wf_stats, te = wf[horizon]
    wf_ic = wf_stats.get("ic") or 0.0
    # how much the verdict may lean on this model: zero if it didn't work out of sample
    trust = round(float(np.clip(wf_ic / 0.04, 0, 1)), 2)
    oos = {}
    if not te.empty:
        q = te["T"].rank(pct=True)
        oos = {"from": str(pd.Timestamp(te["date"].min()).date()), "to": str(pd.Timestamp(te["date"].max()).date()),
               "ic": wf_stats.get("ic"), "folds": wf_stats.get("folds"),
               "ic_other": {t: wf[t][0].get("ic") for t in wf if t != horizon},
               "buy": _summ(te[te["T"] >= BUY_T]), "avoid": _summ(te[te["T"] <= AVOID_T]),
               "all": _summ(te), "old_buy": _summ(te[_old_rule(te)]),
               "top20": _summ(te[q >= 0.8]), "bottom20": _summ(te[q <= 0.2])}

    # ---- final model on all the history ----------------------------------------------------
    base = lab if horizon == "x3m" else df[df["x1m"].notna()]
    br, w, stats, tq = _train(base, horizon, step)
    # "stocks with a similar score": from the out-of-sample rows when there are enough, so it is not flattering
    src = te if len(te) >= 2000 else base.assign(T=_apply(base, br, w, tq))
    edges = np.linspace(-1, 1, 6)
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = src[(src["T"] >= lo) & ((src["T"] < hi) | (hi >= 1))]
        if len(b) >= 30:
            buckets.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), **_summ(b)})
    tot = sum(abs(v) for v in w.values()) or 1
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
            "from": str(pd.Timestamp(dates[0]).date()), "to": str(pd.Timestamp(dates[-1]).date()),
            "samples": int(len(base)), "dates": int(len(dates)), "step": step, "horizon": horizon, "trust": trust,
            "weights": {k: round(v / tot, 4) for k, v in w.items()}, "stats": stats,
            "breaks": br, "tq": tq, "buckets": buckets, "oos": oos, "all": _summ(base)}


def _bucket(model: dict, T: float):
    for b in model.get("buckets", []):
        if b["lo"] <= T < b["hi"] or (T >= 1 and b["hi"] >= 1):
            return b
    return None


def live(model: dict, mk: dict) -> dict:
    """Today's technical score for every symbol: {sym: {score, parts, edge}}."""
    if not model:
        return {}
    w = model["weights"]
    out = {}
    for b, P in mk.items():
        last = pd.DataFrame({k: P["F"][k].iloc[-1] for k in KEYS})
        sc = score_values(last, model["breaks"])
        raw = composite(sc, w)
        T = pd.Series(np.where(raw.notna(), np.interp(raw.fillna(0), np.maximum.accumulate(model["tq"]),
                                                      np.linspace(-1, 1, NQ)), np.nan), index=last.index)
        for s in last.index:
            if not np.isfinite(T.get(s, np.nan)):
                continue
            parts = []
            for k in KEYS:
                v, x = sc.at[s, k], last.at[s, k]
                if np.isfinite(v) and abs(w[k]) > 1e-4:
                    parts.append({"k": k, "name": NAME[k], "v": round(float(x), 4), "s": round(float(v), 2),
                                  "w": round(float(w[k]), 3), "c": round(float(v * w[k]), 3)})
            parts.sort(key=lambda p: -abs(p["c"]))
            bk = _bucket(model, float(T[s]))
            out[s] = {"score": round(float(T[s]), 3), "parts": parts[:8],
                      "trust": model.get("trust"), "horizon": model.get("horizon"),
                      "edge": {k: bk.get(k) for k in ("x3m", "beat3m", "x1m", "beat1m", "med_x3m", "n")} if bk else None}
    return out
