"""Per-stock consultation: run a battery of checks and give a verdict.

Verdicts:
  buy   = "לקנות עכשיו"   good business + healthy uptrend + no timing red flags
  wait  = "לחכות"         the stock is worth owning but the timing is wrong right now
                           (earnings in a few days, overheated after a run-up, trend not confirmed,
                           market under stress), or the picture is mixed
  avoid = "לא לקנות"      weak fundamentals and/or a broken trend, or serious red flags

Every check uses ABSOLUTE thresholds (not ranks within the list), so a stock gets the same verdict
whatever else is in tickers.txt. Each check returns a status (good / ok / bad / na), a short Hebrew
title and an explanation with the actual numbers, so the verdict can always be traced back.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

GOOD, OK, BAD, NA = "good", "ok", "bad", "na"
VAL = {GOOD: 1.0, OK: 0.0, BAD: -1.0}


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _pct(x, d=0):
    # LRI/PDI isolates keep "+12%" readable inside right-to-left Hebrew text
    return f"\u2066{x * 100:+.{d}f}%\u2069"


def _chk(key, group, title, status, text, weight=1.0):
    return {"key": key, "group": group, "title": title, "status": status, "text": text, "weight": weight}


# --------------------------------------------------------------------------------------------
# Individual checks. Each takes (m, f, ctx) and returns a check dict.
#   m   = price metrics from build_data.price_metrics
#   f   = Yahoo fundamentals dict
#   ctx = extra context: risk level, news score, earnings info, market regime


def check_trend(m, f, ctx):
    p, ma50, ma200 = m.get("price"), m.get("ma50"), m.get("ma200")
    r3 = m.get("ret_3m")
    if not p or not ma50:
        return _chk("trend", "tech", "מגמת מחיר", NA, "אין מספיק היסטוריית מחירים", 2.0)
    pts = 0
    parts = []
    if ma200:
        if p > ma200:
            pts += 1; parts.append("מעל ממוצע 200 יום")
        else:
            pts -= 1; parts.append("מתחת לממוצע 200 יום")
        if ma50 > ma200:
            pts += 1; parts.append("ממוצע 50 מעל ממוצע 200 (מגמה עולה ארוכה)")
        else:
            pts -= 1; parts.append("ממוצע 50 מתחת לממוצע 200 (מגמה יורדת ארוכה)")
    if p > ma50:
        pts += 1; parts.append("מעל ממוצע 50 יום")
    else:
        pts -= 1; parts.append("מתחת לממוצע 50 יום")
    if r3 is not None:
        parts.append(f"{_pct(r3)} ב-3 חודשים")
        pts += 0.5 if r3 > 0.03 else -0.5 if r3 < -0.05 else 0
    status = GOOD if pts >= 2.5 else BAD if pts <= -1.5 else OK
    title = {GOOD: "מגמה עולה", OK: "מגמה לא ברורה", BAD: "מגמה יורדת"}[status]
    return _chk("trend", "tech", title, status, ", ".join(parts), 2.0)


def check_timing(m, f, ctx):
    """Is it a good moment to enter, or is the stock overheated / in free fall?"""
    rsi, p, ma50 = m.get("rsi14"), m.get("price"), m.get("ma50")
    r1 = m.get("ret_1m")
    if rsi is None or not ma50:
        return _chk("timing", "tech", "נקודת כניסה", NA, "אין מספיק נתונים", 1.5)
    stretch = p / ma50 - 1
    txt = f"RSI {rsi:.0f}, המחיר {_pct(stretch)} מממוצע 50 יום"
    if rsi >= 75 or stretch > 0.18:
        return _chk("timing", "tech", "מתוחה אחרי עלייה חדה", BAD,
                    txt + ". אחרי ריצה כזו תיקון קצר שכיח. עדיף לחכות להתקררות או להיכנס בחלקים", 1.5)
    if rsi <= 28 and (r1 or 0) < -0.12:
        return _chk("timing", "tech", "בנפילה חדה", BAD,
                    txt + f", {_pct(r1)} בחודש. קשה לתפוס תחתית, עדיף לחכות לייצוב", 1.5)
    if 40 <= rsi <= 68 and -0.03 <= stretch <= 0.10:
        return _chk("timing", "tech", "נקודת כניסה סבירה", GOOD, txt + ", לא מתוחה ולא בנפילה", 1.5)
    return _chk("timing", "tech", "נקודת כניסה ניטרלית", OK, txt, 1.5)


def check_entry(m, f, ctx):
    """Is the price a good place to buy: a pullback to support inside an uptrend, not a chase."""
    p, ma20, ma50, ma200 = m.get("price"), m.get("ma20"), m.get("ma50"), m.get("ma200")
    rsi, fh20 = m.get("rsi14"), m.get("from_hi20")
    if not p or not ma50 or rsi is None:
        return _chk("entry", "tech", "מחיר כניסה", NA, "אין מספיק נתונים", 1.5)
    up_long = (p > ma200 and ma50 > ma200) if ma200 else p > ma50
    d50 = p / ma50 - 1
    d20 = p / ma20 - 1 if ma20 else None
    near50 = -0.03 <= d50 <= 0.04
    near20 = d20 is not None and -0.02 <= d20 <= 0.03
    txt = f"המחיר {_pct(d50)} מממוצע 50 יום"
    if fh20 is not None:
        txt += f", {_pct(fh20)} מהשיא של החודש האחרון"
    if up_long and fh20 is not None and -0.15 <= fh20 <= -0.03 and (near50 or near20) and rsi <= 60:
        line = "ממוצע 50 יום" if near50 else "ממוצע 20 יום"
        return _chk("entry", "tech", "ירידה קטנה בתוך מגמה עולה, ליד קו תמיכה", GOOD,
                    txt + f". המחיר ירד קצת ונח ליד {line}, שבמגמה עולה משמש לרוב רצפה", 1.5)
    if up_long and near50 and rsi <= 55:
        return _chk("entry", "tech", "ליד קו תמיכה במגמה עולה", GOOD, txt, 1.5)
    if d50 > 0.15 or rsi >= 72:
        return _chk("entry", "tech", "רחוקה מקו התמיכה", BAD,
                    txt + f". מחיר כניסה טוב יותר: בערך {ma50:.2f} (ממוצע 50 יום)", 1.5)
    if ma200 and p < ma200 * 0.97 and not m.get("ma20_rising"):
        return _chk("entry", "tech", "אין קו תמיכה קרוב", BAD,
                    txt + ". המחיר מתחת לממוצע 200 יום ועדיין יורד, אין רצפה ברורה", 1.5)
    return _chk("entry", "tech", "מחיר כניסה רגיל", OK, txt, 1.5)


def check_catalysts(m, f, ctx):
    """Signs that a rise may be coming: expected ones (earnings with a beat record, analysts, momentum
    turning up) and less predictable ones (unusual volume, accumulation, sector rotation, short squeeze)."""
    pos, neg = [], []
    p, ma50 = m.get("price"), m.get("ma50")
    vr, ud, r5 = m.get("vol_ratio"), m.get("updown_vol"), m.get("ret_5d")
    rsi, rsi0 = m.get("rsi14"), m.get("rsi_5ago")
    if vr and vr >= 1.5 and (r5 or 0) > 0:
        pos.append(f"נפח מסחר חריג (פי {vr:.1f} מהרגיל) בימים של עלייה: כנראה קונים גדולים נכנסים")
    elif vr and vr >= 1.5 and (r5 or 0) < 0:
        neg.append(f"נפח מסחר חריג (פי {vr:.1f} מהרגיל) בירידות: כנראה מוכרים גדולים יוצאים")
    if ud and ud >= 1.4:
        pos.append("בחודש האחרון נסחר הרבה יותר בימי עלייה מאשר בימי ירידה (איסוף מניות)")
    elif ud and ud <= 0.7:
        neg.append("בחודש האחרון נסחר הרבה יותר בימי ירידה (מוכרים יוצאים)")
    if m.get("crossed_ma20") or (rsi0 is not None and rsi is not None and rsi0 < 45 <= rsi - 5):
        pos.append("המומנטום מתחיל להתהפך למעלה (המחיר חזר מעל ממוצע 20 יום)")
    rs = m.get("rs_3m")
    if rs is not None and rs >= 0.05:
        pos.append(f"חזקה מהשוק: {_pct(rs)} יותר מהמדד בשלושה חודשים")
    elif rs is not None and rs <= -0.10:
        neg.append(f"חלשה מהשוק: {_pct(rs)} מול המדד בשלושה חודשים")
    if m.get("from_high") is not None and m["from_high"] > -0.02 and (vr or 0) >= 1.2:
        pos.append("פורצת לשיא שנתי חדש עם נפח מסחר גבוה")
    sr = ctx.get("sector_rank")
    if sr is not None and sr >= 0.75:
        pos.append("הסקטור שלה בין החזקים החודש: כסף זורם אליו")
    elif sr is not None and sr <= 0.2:
        neg.append("הסקטור שלה בין החלשים החודש")
    d, hist = ctx.get("days_to_earnings"), ctx.get("surprises") or []
    beats = sum(1 for x in hist if x > 0)
    if d is not None and 8 <= d <= 35 and len(hist) >= 3 and beats >= len(hist) - 1:
        pos.append(f"דוח רבעוני בעוד {d} ימים, והחברה עקפה את התחזיות ב-{beats} מתוך {len(hist)} הדוחות האחרונים")
    up, rec = ctx.get("upside"), _f(f.get("recommendationMean"))
    if up is not None and up >= 0.2 and rec is not None and rec <= 2.3:
        pos.append(f"האנליסטים צופים {_pct(up)} עד מחיר היעד הממוצע")
    short = _f(f.get("shortPercentOfFloat"))
    if short and short >= 0.08 and p and ma50 and p > ma50:
        pos.append(f"{short * 100:.0f}% מהמניות מושאלות בשורט. אם המחיר ממשיך לעלות, הם ייאלצו לקנות, וזה יכול להקפיץ אותו")
    if (ctx.get("news_score") or 0) > 0.2 and ctx.get("news_count", 0) >= 3:
        pos.append("החדשות האחרונות חיוביות")
    net = len(pos) - len(neg)
    if len(pos) >= 3 and net >= 2:
        st, title = GOOD, "יש כמה סימנים לעלייה קרובה"
    elif (len(neg) >= 2 and net < 0) or (not pos and neg):
        st, title = BAD, "יש סימנים של מכירה"
    else:
        st, title = OK, "מעט סימנים מיוחדים" if pos or neg else "אין סימנים מיוחדים"
    txt = "; ".join(pos + neg) or "אין כרגע נפח חריג, שינוי מומנטום, או אירוע קרוב"
    c = _chk("catalyst", "event", title, st, txt, 1.2)
    c["signals"], c["neg_signals"] = pos, neg
    return c


def check_earnings_date(m, f, ctx):
    d = ctx.get("days_to_earnings")
    if d is None:
        return _chk("earn_date", "event", "תאריך הדוח הבא", NA, "לא ידוע מתי הדוח הבא", 0)
    when = ctx.get("next_earnings")
    if 0 <= d <= 7:
        return _chk("earn_date", "event", "דוח רבעוני בעוד ימים ספורים", BAD,
                    f"הדוח צפוי ב-{when} (בעוד {d} ימים). סביב דוחות המניה יכולה לזוז 5%–15% ביום, לכאן או לכאן", 0)
    if 0 <= d <= 21:
        return _chk("earn_date", "event", "דוח רבעוני מתקרב", OK, f"הדוח צפוי ב-{when} (בעוד {d} ימים)", 0)
    return _chk("earn_date", "event", "אין דוח קרוב", GOOD, f"הדוח הבא צפוי ב-{when}" if when else "אין דוח בשלושת השבועות הקרובים", 0)


def check_last_earnings(m, f, ctx):
    s = ctx.get("last_surprise")
    hist = ctx.get("surprises") or []
    if s is None:
        return _chk("earn_last", "fund", "הדוח האחרון", NA, "אין נתוני הפתעה ברווח", 0.8)
    beats = sum(1 for x in hist if x > 0)
    tail = f" (עקפה תחזיות ב-{beats} מתוך {len(hist)} הדוחות האחרונים)" if len(hist) >= 2 else ""
    if s > 0.02:
        return _chk("earn_last", "fund", "הדוח האחרון עקף תחזיות", GOOD, f"רווח למניה גבוה ב-{s * 100:.0f}% מהצפי" + tail, 0.8)
    if s < -0.02:
        return _chk("earn_last", "fund", "הדוח האחרון החטיא תחזיות", BAD, f"רווח למניה נמוך ב-{abs(s) * 100:.0f}% מהצפי" + tail, 0.8)
    return _chk("earn_last", "fund", "הדוח האחרון בקו התחזיות", OK, "הרווח היה קרוב לצפי" + tail, 0.8)


def check_valuation(m, f, ctx):
    fpe, tpe = _f(f.get("forwardPE")), _f(f.get("trailingPE"))
    peg = _f(f.get("trailingPegRatio")) or _f(f.get("pegRatio"))
    eg = _f(f.get("earningsGrowth"))
    sector = f.get("sector") or ""
    pe = fpe if fpe and fpe > 0 else tpe if tpe and tpe > 0 else None
    if pe is None:
        if (tpe is not None and tpe < 0) or (_f(f.get("profitMargins")) or 0) < 0:
            ps, rg = _f(f.get("priceToSalesTrailing12Months")), _f(f.get("revenueGrowth"))
            if ps is not None and ps <= 2.5 and (rg or 0) > 0:
                return _chk("value", "fund", "מפסידה, אבל זולה ביחס למכירות", OK,
                            f"אין מכפיל רווח, אבל המחיר רק פי {ps:.1f} מהמכירות השנתיות והמכירות גדלות", 1.2)
            return _chk("value", "fund", "החברה מפסידה, אין מכפיל רווח", BAD,
                        "המחיר נשען על ציפייה לרווחים עתידיים, לא על רווח קיים"
                        + (f" (המחיר פי {ps:.1f} מהמכירות השנתיות)" if ps else ""), 1.2)
        return _chk("value", "fund", "תמחור", NA, "אין נתוני מכפיל", 1.2)
    # Rough "fair" P/E band by sector (long-run norms)
    cheap, rich = {"Financial Services": (10, 18), "Energy": (9, 16), "Utilities": (14, 22),
                   "Real Estate": (14, 30), "Basic Materials": (11, 20), "Consumer Defensive": (17, 26),
                   "Technology": (20, 38), "Communication Services": (16, 30), "Healthcare": (15, 28)
                   }.get(sector, (14, 26))
    txt = f"מכפיל רווח {'עתידי' if pe == fpe else 'נוכחי'} {pe:.1f}"
    if peg:
        txt += f", PEG {peg:.1f}"
    evm = _f(f.get("enterpriseToEbitda"))
    fin = sector in ("Financial Services", "Real Estate")
    if evm and evm > 0 and not fin:
        txt += f", שווי/EBITDA {evm:.1f}"
    fy = _fcf_yield(f)
    if fy is not None and not fin:
        txt += f", תשואת תזרים {fy * 100:.1f}%"
    cheap_cash = not fin and ((evm and 0 < evm < 9) or (fy is not None and fy >= 0.06))
    if peg and 0 < peg < 1.2 or pe < cheap or (cheap_cash and pe < rich):
        return _chk("value", "fund", "תמחור אטרקטיבי", GOOD, txt + " (זול ביחס לסקטור או לצמיחה)", 1.2)
    growth_ok = (eg or 0) > 0.25 or (peg and peg < 2)
    if pe > rich * 1.6 and not growth_ok:
        return _chk("value", "fund", "תמחור יקר מאוד", BAD, txt + ". כמעט אין מקום לאכזבה", 1.2)
    if pe > rich and not growth_ok:
        return _chk("value", "fund", "תמחור יקר", BAD, txt + " (גבוה מהמקובל בסקטור בלי צמיחה שמצדיקה)", 1.2)
    if pe > rich:
        return _chk("value", "fund", "יקרה אבל עם צמיחה", OK, txt + ". המכפיל גבוה, אבל הצמיחה מצדיקה חלק ממנו", 1.2)
    return _chk("value", "fund", "תמחור סביר", OK, txt, 1.2)


def check_profitability(m, f, ctx):
    pm, roe, om = _f(f.get("profitMargins")), _f(f.get("returnOnEquity")), _f(f.get("operatingMargins"))
    gm, roa = _f(f.get("grossMargins")), _f(f.get("returnOnAssets"))
    if pm is None and roe is None:
        return _chk("quality", "fund", "רווחיות", NA, "אין נתונים", 1.2)
    parts = []
    if pm is not None:
        parts.append(f"שולי רווח נקי {pm * 100:.0f}%")
    if roe is not None:
        parts.append(f"תשואה על ההון {roe * 100:.0f}%")
    if om is not None:
        parts.append(f"שולי רווח תפעולי {om * 100:.0f}%")
    if gm is not None and gm > 0:
        parts.append(f"שולי רווח גולמי {gm * 100:.0f}%")
    if roa is not None:
        parts.append(f"תשואה על הנכסים {roa * 100:.0f}%")
    txt = ", ".join(parts)
    if (pm is not None and pm < 0) or (roe is not None and roe < 0):
        return _chk("quality", "fund", "החברה מפסידה כסף", BAD, txt, 1.2)
    if (pm or 0) >= 0.15 or (roe or 0) >= 0.18 or ((gm or 0) >= 0.55 and (pm or 0) >= 0.08) or (roa or 0) >= 0.10:
        return _chk("quality", "fund", "עסק רווחי מאוד", GOOD, txt, 1.2)
    if (pm is not None and pm < 0.04) and (roe is None or roe < 0.08):
        return _chk("quality", "fund", "רווחיות נמוכה", BAD, txt, 1.2)
    return _chk("quality", "fund", "רווחיות סבירה", OK, txt, 1.2)


def check_balance(m, f, ctx):
    de, cr = _f(f.get("debtToEquity")), _f(f.get("currentRatio"))
    cash, debt = _f(f.get("totalCash")), _f(f.get("totalDebt"))
    fin = (f.get("sector") or "") in ("Financial Services", "Real Estate", "Utilities")
    parts, bad, good = [], 0, 0
    if de is not None:
        parts.append(f"חוב/הון {de:.0f}%")
        if not fin:
            bad += de > 200
            good += de < 60
    if cash is not None and debt is not None and debt > 0:
        parts.append("מזומן " + ("גדול מ" if cash > debt else "קטן מ") + "החוב")
        good += cash > debt
    if cr is not None and not fin:
        parts.append(f"יחס שוטף {cr:.1f}")
        bad += cr < 0.8
    if not parts:
        return _chk("balance", "fund", "איתנות פיננסית", NA, "אין נתונים", 1.0)
    txt = ", ".join(parts)
    if fin:
        txt += " (בבנקים, ביטוח ונדל\"ן מינוף גבוה הוא חלק מהמודל העסקי)"
    if bad >= 2:
        return _chk("balance", "fund", "מאזן חלש", BAD, txt, 1.0)
    if bad == 0 and good >= 2:
        return _chk("balance", "fund", "מאזן חזק", GOOD, txt, 1.0)
    return _chk("balance", "fund", "מאזן סביר", OK if bad == 0 else BAD if good == 0 else OK, txt, 1.0)


def check_growth(m, f, ctx):
    rg, eg = _f(f.get("revenueGrowth")), _f(f.get("earningsGrowth"))
    x = ctx.get("extra") or {}
    fe, fr = _f(x.get("eps_growth_next_y")), _f(x.get("rev_growth_next_y"))
    if rg is None and eg is None and fe is None:
        return _chk("growth", "fund", "צמיחה", NA, "אין נתונים", 1.0)
    parts = []
    if rg is not None:
        parts.append(f"הכנסות {_pct(rg)} בשנה")
    if eg is not None:
        parts.append(f"רווח {_pct(eg)} בשנה")
    if fe is not None:
        parts.append(f"תחזית לרווח בשנה הבאה {_pct(fe)}")
    if fr is not None:
        parts.append(f"תחזית להכנסות בשנה הבאה {_pct(fr)}")
    txt = ", ".join(parts)
    if (rg or 0) >= 0.12 or ((rg or 0) >= 0.05 and (eg or 0) >= 0.15) or ((fe or 0) >= 0.15 and (rg or fr or 0) >= 0.05):
        return _chk("growth", "fund", "צמיחה חזקה", GOOD, txt, 1.0)
    if (rg is not None and rg < -0.03) or (eg is not None and eg < -0.20) or (fe is not None and fe < -0.10):
        return _chk("growth", "fund", "העסק מתכווץ", BAD, txt, 1.0)
    return _chk("growth", "fund", "צמיחה מתונה", OK, txt, 1.0)


def _fcf_yield(f):
    fcf, cap = _f(f.get("freeCashflow")), _f(f.get("marketCap"))
    return fcf / cap if fcf is not None and cap and cap > 0 else None


def check_cashflow(m, f, ctx):
    """Cash actually left after running and investing in the business. Harder to dress up than profit."""
    fcf, rev = _f(f.get("freeCashflow")), _f(f.get("totalRevenue"))
    if fcf is None or (f.get("sector") or "") == "Financial Services":
        return _chk("cashflow", "fund", "תזרים מזומנים", NA, "אין נתונים (או בנק/ביטוח, שם התזרים לא משקף)", 1.0)
    fy = _fcf_yield(f)
    fm = fcf / rev if rev else None
    parts = ["תזרים מזומנים חופשי " + ("חיובי" if fcf > 0 else "שלילי")]
    if fy is not None:
        parts.append(f"{fy * 100:.1f}% משווי החברה בשנה")
    if fm is not None:
        parts.append(f"{fm * 100:.0f}% מהמכירות")
    txt = ", ".join(parts)
    if fcf < 0:
        return _chk("cashflow", "fund", "החברה שורפת מזומנים", BAD, txt, 1.0)
    if (fy or 0) >= 0.045 or ((fm or 0) >= 0.18 and (fy or 0) >= 0.02):
        return _chk("cashflow", "fund", "מייצרת הרבה מזומנים", GOOD, txt, 1.0)
    return _chk("cashflow", "fund", "מייצרת מזומנים", OK, txt, 1.0)


def check_revisions(m, f, ctx):
    """Are analysts raising or cutting their profit forecasts? One of the better-documented
    predictors of the next months (forecasts tend to keep moving the same way)."""
    x = ctx.get("extra") or {}
    r30, r90 = _f(x.get("eps_rev_30d")), _f(x.get("eps_rev_90d"))
    up, dn = x.get("rev_up_30d"), x.get("rev_down_30d")
    if r30 is None and up is None:
        return _chk("revisions", "sent", "שינויים בתחזיות הרווח", NA, "אין נתונים על תחזיות האנליסטים", 1.3)
    pts, parts = 0.0, []
    if r30 is not None:
        parts.append(f"תחזית הרווח {_pct(r30, 1)} בחודש האחרון")
        pts += 1 if r30 > 0.01 else -1 if r30 < -0.01 else 0
    if r90 is not None:
        parts.append(f"{_pct(r90, 1)} בשלושה חודשים")
        pts += 0.5 if r90 > 0.03 else -0.5 if r90 < -0.03 else 0
    if up is not None and dn is not None and (up or dn):
        parts.append(f"{up} אנליסטים העלו תחזית ו-{dn} הורידו בחודש האחרון")
        pts += 1 if up >= dn + 2 else -1 if dn >= up + 2 else 0
    txt = ", ".join(parts)
    if pts >= 1.5:
        return _chk("revisions", "sent", "האנליסטים מעלים את תחזיות הרווח", GOOD, txt, 1.3)
    if pts <= -1.5:
        return _chk("revisions", "sent", "האנליסטים מורידים את תחזיות הרווח", BAD, txt, 1.3)
    return _chk("revisions", "sent", "תחזיות הרווח יציבות", OK, txt, 1.3)


def check_analyst_moves(m, f, ctx):
    """Recent rating upgrades/downgrades and price-target changes (last 90 days)."""
    x = ctx.get("extra") or {}
    keys = ("upgrades_90d", "downgrades_90d", "pt_raises_90d", "pt_lowers_90d")
    rc = _f(x.get("rec_change_3m"))
    if all(x.get(k) is None for k in keys) and rc is None:
        return _chk("moves", "sent", "שדרוגים והורדות דירוג", NA, "אין נתונים", 0.8)
    u, d, r, lo = (x.get(k) or 0 for k in keys)
    net = (u - d) + 0.5 * (r - lo)
    parts = [f"ב-3 החודשים האחרונים: {u} שדרוגים, {d} הורדות דירוג, {r} העלאות ו-{lo} הורדות של מחיר היעד"]
    if rc is not None:
        if rc <= -0.15:
            net += 1; parts.append("ההמלצה הממוצעת השתפרה")
        elif rc >= 0.15:
            net -= 1; parts.append("ההמלצה הממוצעת הורעה")
    txt = ", ".join(parts)
    if net >= 2:
        return _chk("moves", "sent", "אנליסטים משדרגים", GOOD, txt, 0.8)
    if net <= -2:
        return _chk("moves", "sent", "אנליסטים מורידים דירוג", BAD, txt, 0.8)
    return _chk("moves", "sent", "בלי שינוי בולט בדירוגים", OK, txt, 0.8)


def check_insiders(m, f, ctx):
    """Insiders sell for many reasons, but buy for one: they think the price will rise."""
    x = ctx.get("extra") or {}
    b, sl, npct = x.get("insider_buys"), x.get("insider_sells"), _f(x.get("insider_net_pct"))
    if b is None and sl is None:
        return _chk("insiders", "sent", "קניות של מנהלי החברה", NA, "אין נתונים", 0.5)
    b, sl = b or 0, sl or 0
    txt = f"ב-6 החודשים האחרונים: {b} קניות ו-{sl} מכירות של מנהלים ובעלי עניין"
    if npct is not None:
        txt += f", שינוי נטו {_pct(npct, 1)} מהמניות שבידיהם"
    if b >= 2 and b > sl and (npct is None or npct > 0):
        return _chk("insiders", "sent", "המנהלים קונים מניות", GOOD, txt, 0.5)
    if npct is not None and npct <= -0.05 and sl >= 5 and b == 0:
        return _chk("insiders", "sent", "המנהלים מוכרים הרבה", BAD, txt, 0.5)
    return _chk("insiders", "sent", "בלי קניות בולטות של המנהלים", OK, txt, 0.5)


def check_short(m, f, ctx):
    sp, sr = _f(f.get("shortPercentOfFloat")), _f(f.get("shortRatio"))
    if sp is None:
        return _chk("short", "sent", "הימורים נגד המניה (שורט)", NA, "אין נתונים", 0.4)
    txt = f"{sp * 100:.1f}% מהמניות הזמינות מושאלות בשורט"
    if sr is not None:
        txt += f" ({sr:.1f} ימי מסחר לכסות)"
    if sp >= 0.15:
        return _chk("short", "sent", "הרבה משקיעים מהמרים נגד המניה", BAD, txt, 0.4)
    if sp <= 0.02:
        return _chk("short", "sent", "כמעט אין הימורים נגד המניה", GOOD, txt, 0.4)
    return _chk("short", "sent", "מעט הימורים נגד המניה", OK, txt, 0.4)


def check_model(m, f, ctx):
    """The learned technical score (factors.py): 16 price/volume signals weighted by how well each
    predicted the next 3 months over the last 3 years."""
    tm = ctx.get("tech_model")
    if not tm or tm.get("score") is None:
        return _chk("model", "tech", "בדיקה מול העבר", NA, "אין מספיק היסטוריה", 0)
    T, e = tm["score"], _edge(tm)
    pos = [p["name"] for p in tm.get("parts", []) if p["c"] > 0.004][:3]
    neg = [p["name"] for p in tm.get("parts", []) if p["c"] < -0.004][:3]
    txt = f"ציון טכני {T * 100:+.0f} (מ-100- עד 100+)"
    if e.get("beat") is not None:
        txt += (f". מניות עם ציון דומה בעבר: {e['beat'] * 100:.0f}% עשו יותר מהמדד ב{e['when']} הבאים"
                f", בממוצע {_pct(e['x'], 1)} מול המדד")
    tr = tm.get("trust")
    if tr is not None and tr < 0.5:
        txt += ". בבדיקה על התקופה האחרונה הגרף לבדו לא חזה טוב, ולכן המשקל שלו בהמלצה נמוך"
    if pos:
        txt += ". מחזק: " + ", ".join(pos)
    if neg:
        txt += ". מחליש: " + ", ".join(neg)
    st = GOOD if T >= 0.3 else BAD if T <= -0.3 else OK
    title = {GOOD: "התמונה הטכנית חזקה לפי נתוני העבר", OK: "תמונה טכנית בינונית", BAD: "תמונה טכנית חלשה לפי נתוני העבר"}[st]
    return _chk("model", "tech", title, st, txt, 0)


def _edge(tm):
    e = (tm or {}).get("edge") or {}
    if (tm or {}).get("horizon") == "x1m":
        return {"beat": e.get("beat1m"), "x": e.get("x1m"), "when": "חודש"}
    return {"beat": e.get("beat3m"), "x": e.get("x3m"), "when": "שלושת החודשים"}


def check_momentum(m, f, ctx):
    mo, fh = m.get("mom_12_1"), m.get("from_high")
    if mo is None or fh is None:
        return _chk("momentum", "tech", "מומנטום שנתי", NA, "אין מספיק היסטוריה", 0)
    txt = f"{_pct(mo)} בשנה (בלי החודש האחרון), {_pct(fh)} מהשיא השנתי"
    if mo > 0.15 and fh > -0.10:
        return _chk("momentum", "tech", "מומנטום שנתי חזק, קרובה לשיא", GOOD, txt, 0)
    if mo < -0.10 and fh < -0.25:
        return _chk("momentum", "tech", "מומנטום שנתי חלש, רחוקה מהשיא", BAD, txt, 0)
    return _chk("momentum", "tech", "מומנטום שנתי בינוני", OK, txt, 0)


def check_rel_strength(m, f, ctx):
    rs = m.get("rs_3m")
    sec = next((p["v"] for p in ((ctx.get("tech_model") or {}).get("parts") or []) if p["k"] == "rs_sector"), None)
    if rs is None:
        return _chk("relstr", "tech", "חוזק יחסי", NA, "אין נתונים", 0)
    txt = f"{_pct(rs)} מול המדד ב-3 חודשים"
    if sec is not None:
        txt += f", {_pct(sec)} מול מניות מאותו תחום"
    if rs >= 0.05 and (sec is None or sec >= 0):
        return _chk("relstr", "tech", "חזקה מהשוק ומהמתחרות", GOOD, txt, 0)
    if rs <= -0.08 and (sec is None or sec <= 0):
        return _chk("relstr", "tech", "חלשה מהשוק ומהמתחרות", BAD, txt, 0)
    return _chk("relstr", "tech", "חוזק יחסי בינוני", OK, txt, 0)


def check_analysts(m, f, ctx):
    rec, n = _f(f.get("recommendationMean")), _f(f.get("numberOfAnalystOpinions"))
    up = ctx.get("upside")
    if not n or n < 3 or rec is None:
        return _chk("analysts", "sent", "אנליסטים", NA, "מעט מדי אנליסטים מכסים את המניה", 0.8)
    word = "קנייה חזקה" if rec <= 1.6 else "קנייה" if rec <= 2.3 else "החזק" if rec <= 3.0 else "מכירה"
    txt = f"{n:.0f} אנליסטים, המלצה ממוצעת: {word} ({rec:.1f} מתוך 5, נמוך = חיובי)"
    if up is not None:
        txt += f", מחיר יעד ממוצע {_pct(up)} מהמחיר"
    if rec <= 2.2 and (up is None or up > 0.08):
        return _chk("analysts", "sent", "אנליסטים חיוביים", GOOD, txt, 0.8)
    if rec > 3.0 or (up is not None and up < -0.05):
        return _chk("analysts", "sent", "אנליסטים שליליים או שהמחיר עבר את היעד", BAD, txt, 0.8)
    return _chk("analysts", "sent", "אנליסטים ניטרליים", OK, txt, 0.8)


def check_news(m, f, ctx):
    s, n = ctx.get("news_score"), ctx.get("news_count", 0)
    if s is None or n < 3:
        return _chk("news", "sent", "חדשות", NA, "מעט כותרות בשבועיים האחרונים", 0.6)
    neg = ctx.get("neg_headlines") or []
    if s > 0.2:
        return _chk("news", "sent", "חדשות חיוביות", GOOD, f"{n} כותרות בשבועיים האחרונים, הטון חיובי", 0.6)
    if s < -0.15:
        t = f"{n} כותרות בשבועיים האחרונים, הטון שלילי"
        if neg:
            t += ". לדוגמה: “" + neg[0] + "”"
        return _chk("news", "sent", "חדשות שליליות", BAD, t, 0.6)
    return _chk("news", "sent", "חדשות מעורבות", OK, f"{n} כותרות בשבועיים האחרונים, בלי טון ברור", 0.6)


def check_risk(m, f, ctx):
    lvl = ctx.get("risk_level")
    dd, vol = m.get("max_dd"), m.get("vol")
    txt = f"רמת סיכון {lvl} מתוך 5"
    if vol is not None:
        txt += f", תנודתיות שנתית {vol * 100:.0f}%"
    if dd is not None:
        txt += f", ירידה מקסימלית בשנה {abs(dd) * 100:.0f}%"
    st = GOOD if lvl <= 2 else OK if lvl == 3 else BAD
    title = {GOOD: "סיכון נמוך", OK: "סיכון בינוני", BAD: "סיכון גבוה"}[st]
    return _chk("risk", "risk", title, st, txt, 0.8)


def check_market(m, f, ctx):
    mk = ctx.get("market") or {}
    state = mk.get("state")
    if not state:
        return _chk("market", "risk", "מצב השוק", NA, "אין נתונים", 0)
    notes = "; ".join((mk.get("notes") or [])[:2])
    if state == "negative":
        return _chk("market", "risk", "השוק הכללי בלחץ", BAD, notes + ". כשהשוק יורד, רוב המניות יורדות איתו", 0)
    if state == "positive":
        return _chk("market", "risk", "השוק הכללי תומך", GOOD, notes, 0)
    return _chk("market", "risk", "השוק הכללי מעורב", OK, notes, 0)


CHECKS = [check_model, check_trend, check_momentum, check_rel_strength, check_timing, check_entry, check_catalysts,
          check_earnings_date, check_last_earnings, check_valuation, check_profitability, check_cashflow, check_balance,
          check_growth, check_revisions, check_analyst_moves, check_analysts, check_insiders, check_short, check_news,
          check_risk, check_market]

GROUPS = {"tech": "מגמה ותזמון", "fund": "העסק עצמו", "sent": "אנליסטים וחדשות", "event": "אירועים קרובים",
          "risk": "סיכון ושוק"}


def _score(checks, group=None):
    num = den = 0.0
    for c in checks:
        if c["status"] == NA or c["weight"] == 0 or (group and c["group"] != group):
            continue
        num += VAL[c["status"]] * c["weight"]
        den += c["weight"]
    return (num / den if den else None), den


def exit_plan(m: dict, f: dict, upside) -> dict:
    """Stop-loss from recent volatility, target from analysts or a 2:1 reward/risk."""
    p, dv = m.get("price"), m.get("dvol20")
    if not p:
        return {}
    dv = dv if dv else (m.get("vol") or 0.3) / 15.9
    atr = p * dv * 1.25  # close-to-close proxy for the average true range
    stop = min(max(p - 2.5 * atr, p * 0.85), p * 0.95)
    basis_stop = "2.5 פעמים התנודה היומית הממוצעת מתחת למחיר"
    ma50 = m.get("ma50")
    if ma50 and stop < ma50 * 0.98 < p * 0.96:
        stop, basis_stop = ma50 * 0.98, "קצת מתחת לממוצע 50 יום (שבירה שלו מחלישה את המגמה)"
    risk = p - stop
    target, basis_t = p + 2 * risk, "פי 2 מהסיכון (יחס סיכוי/סיכון 1:2)"
    if upside is not None and 1.5 * risk / p <= upside <= 0.6:
        target, basis_t = p * (1 + upside), "מחיר היעד הממוצע של האנליסטים"
    return {"target": round(target, 2), "stop": round(stop, 2), "target_pct": round(target / p - 1, 4),
            "stop_pct": round(stop / p - 1, 4), "rr": round((target - p) / risk, 1),
            "basis_target": basis_t, "basis_stop": basis_stop}


RANK = {"model": 2.2, "momentum": 0.9, "relstr": 0.9, "earn_date": 0.5, "market": 0.5}  # importance of info-only checks


def _r(c):
    return {"status": c["status"], "title": c["title"], "text": c["text"], "plain": c.get("plain"), "key": c["key"]}


SIMPLE_NAME = {"trend": "כיוון המחיר", "timing": "האם זה זמן טוב להיכנס", "entry": "האם המחיר טוב לקנייה",
               "catalyst": "סימנים לעלייה קרובה", "earn_date": "דוח רווחים קרוב",
               "earn_last": "הדוח האחרון", "value": "האם המחיר הוגן", "quality": "האם החברה מרוויחה",
               "balance": "חובות ומזומן", "growth": "האם החברה גדלה", "analysts": "מה חושבים המומחים",
               "news": "מה כותבים בחדשות", "risk": "כמה המניה קופצת", "market": "מצב הבורסה כולה",
               "model": "מה קרה בעבר למניות עם גרף דומה", "momentum": "עלייה לאורך השנה",
               "relstr": "חזקה יותר מהשוק?", "cashflow": "כמה כסף נשאר בקופה", "revisions": "האם התחזיות לרווח עולות",
               "moves": "שדרוגים והורדות של אנליסטים", "insiders": "האם המנהלים קונים", "short": "כמה מהמרים נגדה"}


def plain(c, m, f, ctx) -> str:
    """The same finding, in words for someone who has never invested."""
    k, st, t = c["key"], c["status"], c["title"]
    pc = lambda x: _pct(x) if x is not None else ""  # noqa: E731
    if st == NA:
        return "אין מספיק מידע לבדיקה הזו"
    if k == "trend":
        r3 = m.get("ret_3m")
        tail = f" ({pc(r3)} בשלושה חודשים)" if r3 is not None else ""
        return {GOOD: "המחיר עולה בחודשים האחרונים" + tail, OK: "המחיר לא בכיוון ברור, לא עולה ולא יורד בעקביות" + tail,
                BAD: "המחיר יורד בחודשים האחרונים" + tail}[st]
    if k == "timing":
        if st == GOOD:
            return "המחיר לא קפץ ולא צנח לאחרונה. זו נקודה סבירה לקנות"
        if st == OK:
            return "אין סימן מיוחד לגבי התזמון"
        if t.startswith("מתוחה"):
            return "המניה עלתה מהר מאוד לאחרונה. אחרי קפיצה כזו היא לרוב יורדת קצת"
        return f"המניה צונחת עכשיו ({pc(m.get('ret_1m'))} בחודש). קשה לדעת איפה היא תעצור"
    if k == "entry":
        if st == GOOD:
            return "המחיר ירד קצת בתוך מגמה עולה ונח ליד קו תמיכה. זה בדרך כלל מחיר טוב יותר מלקנות בשיא"
        if st == OK:
            return "המחיר לא במבצע וגם לא יקר במיוחד ביחס לממוצעים"
        if t.startswith("רחוקה"):
            return f"המחיר עלה הרבה מעל הממוצע. עדיף לחכות לירידה לבערך {m['ma50']:.2f}"
        return "המחיר יורד ואין רצפה ברורה שבה הוא עוצר"
    if k == "catalyst":
        sig, ng = c.get("signals") or [], c.get("neg_signals") or []
        if st == GOOD:
            return f"נמצאו {len(sig)} סימנים שמקדימים לעיתים קרובות עלייה: " + sig[0]
        if st == BAD:
            return ng[0] if ng else "יש סימנים שמוכרים גדולים יוצאים מהמניה"
        return sig[0] if sig else "אין כרגע סימן מיוחד לעלייה קרובה"
    if k == "earn_date":
        d = ctx.get("days_to_earnings")
        return {GOOD: "אין דוח רווחים בשבועות הקרובים",
                OK: f"החברה תפרסם דוח רווחים בעוד {d} ימים",
                BAD: f"בעוד {d} ימים החברה מפרסמת דוח רווחים, ואז המחיר יכול לקפוץ חזק לכל כיוון"}[st]
    if k == "earn_last":
        return {GOOD: "בדוח האחרון החברה הרוויחה יותר ממה שציפו", OK: "בדוח האחרון החברה הרוויחה בערך כמו שציפו",
                BAD: "בדוח האחרון החברה הרוויחה פחות ממה שציפו"}[st]
    if k == "value":
        if st == GOOD:
            return "המחיר זול יחסית לכמה שהחברה מרוויחה"
        if st == OK:
            return "המניה יקרה, אבל החברה גדלה מהר וזה מצדיק חלק מהמחיר" if t.startswith("יקרה") else "המחיר סביר ביחס לרווחים"
        if "מפסידה" in t:
            return "החברה עדיין מפסידה כסף, אז מי שקונה משלם בעיקר על תקווה לעתיד"
        return "המניה יקרה ביחס לכמה שהחברה מרוויחה. אם החברה תאכזב, המחיר עלול לרדת חזק"
    if k == "quality":
        pm = _f(f.get("profitMargins"))
        if st == GOOD:
            return "החברה מרוויחה יפה" + (f": מכל 100 ₪ של מכירות נשארים לה בערך {pm * 100:.0f} ₪ רווח" if pm and pm > 0 else "")
        return {OK: "החברה רווחית במידה סבירה", BAD: "החברה מרוויחה מעט מאוד או מפסידה כסף"}[st]
    if k == "balance":
        return {GOOD: "לחברה יש מספיק מזומן, והחובות שלה לא מסוכנים", OK: "מצב החובות של החברה סביר",
                BAD: "לחברה הרבה חובות, או שיוצא ממנה יותר כסף ממה שנכנס"}[st]
    if k == "growth":
        rg = _f(f.get("revenueGrowth"))
        tail = f" ({pc(rg)} בשנה)" if rg is not None else ""
        return {GOOD: "המכירות של החברה גדלות מהר" + tail, OK: "המכירות של החברה גדלות בקצב מתון" + tail,
                BAD: "המכירות או הרווחים של החברה יורדים" + tail}[st]
    if k == "analysts":
        return {GOOD: "רוב המומחים שעוקבים אחרי החברה ממליצים לקנות", OK: "המומחים חלוקים בדעתם",
                BAD: "המומחים לא ממליצים, או שהמחיר כבר גבוה ממה שהם צופים"}[st]
    if k == "news":
        return {GOOD: "רוב הכותרות מהשבועיים האחרונים חיוביות", OK: "בחדשות האחרונות אין כיוון ברור",
                BAD: "הרבה כותרות שליליות בשבועיים האחרונים"}[st]
    if k == "risk":
        dd = m.get("max_dd")
        return {GOOD: "מניה רגועה יחסית, בדרך כלל בלי קפיצות חזקות", OK: "המניה קופצת בצורה בינונית",
                BAD: "מניה שקופצת חזק" + (f": בשנה האחרונה היא ירדה בשלב מסוים {abs(dd) * 100:.0f}% מהשיא" if dd else "")}[st]
    if k == "market":
        return {GOOD: "הבורסה כולה בעלייה, וזה עוזר לרוב המניות", OK: "לבורסה כולה אין כרגע כיוון ברור",
                BAD: "הבורסה כולה בירידה. בתקופה כזו גם מניות טובות יורדות"}[st]
    if k == "model":
        e = _edge(ctx.get("tech_model"))
        b = e["beat"]
        tail = (f" בדקנו אחורה: מניות עם גרף דומה עשו יותר מהבורסה ב-{b * 100:.0f}% מהמקרים ב{e['when']} הבאים."
                if b is not None else "")
        return {GOOD: "הגרף של המניה נראה כמו גרפים שבעבר המשיכו לעלות." + tail,
                OK: "הגרף של המניה לא חזק ולא חלש במיוחד." + tail,
                BAD: "הגרף של המניה נראה כמו גרפים שבעבר המשיכו לחלוש." + tail}[st]
    if k == "momentum":
        return {GOOD: "המניה עלתה יפה בשנה האחרונה והיא קרובה לשיא. מניות כאלה נוטות להמשיך לעלות",
                OK: "בשנה האחרונה המניה לא בלטה לטובה או לרעה",
                BAD: "המניה ירדה בשנה האחרונה ורחוקה מהשיא"}[st]
    if k == "relstr":
        return {GOOD: "המניה עולה יותר מהבורסה ויותר ממניות דומות לה", OK: "המניה זזה בערך כמו הבורסה",
                BAD: "המניה חלשה יותר מהבורסה וממניות דומות לה"}[st]
    if k == "cashflow":
        return {GOOD: "אחרי כל ההוצאות וההשקעות נשאר לחברה הרבה כסף מזומן", OK: "לחברה נשאר כסף מזומן אחרי ההוצאות",
                BAD: "החברה מוציאה יותר כסף ממה שנכנס לה"}[st]
    if k == "revisions":
        return {GOOD: "האנליסטים מעלים לאחרונה את התחזית לרווח של החברה. זה סימן טוב שמקדים לעיתים קרובות עלייה",
                OK: "האנליסטים לא שינו הרבה את התחזית לרווח",
                BAD: "האנליסטים מורידים לאחרונה את התחזית לרווח של החברה. זה סימן אזהרה"}[st]
    if k == "moves":
        return {GOOD: "לאחרונה יותר אנליסטים משדרגים את המניה או מעלים את מחיר היעד", OK: "לא היו לאחרונה שינויים בולטים בהמלצות",
                BAD: "לאחרונה יותר אנליסטים מורידים את ההמלצה או את מחיר היעד"}[st]
    if k == "insiders":
        return {GOOD: "מנהלים בחברה קנו מניות בכסף שלהם. הם מכירים את החברה הכי טוב",
                OK: "המנהלים לא קנו מניות לאחרונה (מכירות של מנהלים הן דבר רגיל)",
                BAD: "מנהלים בחברה מכרו הרבה מניות לאחרונה"}[st]
    if k == "short":
        return {GOOD: "כמעט אף אחד לא מהמר על ירידה של המניה", OK: "מעט משקיעים מהמרים על ירידה של המניה",
                BAD: "הרבה משקיעים מהמרים שהמניה תרד. זה סימן אזהרה, וגם גורם לקפיצות חדות"}[st]
    return c["text"]


def consult(m: dict, f: dict, ctx: dict) -> dict:
    checks = [fn(m, f, ctx) for fn in CHECKS]
    for c in checks:
        c["name"] = SIMPLE_NAME.get(c["key"], c["title"])
        c["plain"] = plain(c, m, f, ctx)
    by = {c["key"]: c for c in checks}
    _, w_all = _score(checks)
    # ---- four parts, each -1..+1 ---------------------------------------------------------
    # price & timing: the learned model (tested on 3 years of prices) blended with the rule checks
    #   that encode the goal: an uptrend, bought at a good entry price, with signs of a coming rise
    rules = [c for c in checks if c["key"] in ("trend", "timing", "entry", "catalyst")]
    rules_t, _ = _score(rules)
    mt = (ctx.get("tech_model") or {}).get("score")
    trust = (ctx.get("tech_model") or {}).get("trust", 1.0)
    trust = 1.0 if trust is None else trust
    wm = 0.55 * trust  # the model only gets weight in proportion to how well it did out of sample
    tech = rules_t if mt is None else (mt if rules_t is None else wm * mt + (1 - wm) * rules_t)
    fund, _ = _score(checks, "fund")          # the business: value, profits, cash, debt, growth, last report
    sent, _ = _score(checks, "sent")          # expectations: forecast revisions, ratings, insiders, short, news
    risk_s, _ = _score(checks, "risk")
    parts = [(tech, 0.42), (fund, 0.33), (sent, 0.17), (risk_s, 0.08)]
    den = sum(w for v, w in parts if v is not None)
    overall = sum(v * w for v, w in parts if v is not None) / den if den else None
    trend = by["trend"]["status"]
    timing = by["timing"]["status"]
    earn_soon = by["earn_date"]["status"] == BAD
    market_bad = by["market"]["status"] == BAD
    risk_lvl = ctx.get("risk_level") or 3
    entry = by["entry"]["status"]
    cat = by["catalyst"]
    reds = [c for c in checks if c["status"] == BAD]
    greens = [c for c in checks if c["status"] == GOOD]
    possible = sum(c["weight"] for c in checks if c["weight"] > 0)
    coverage = w_all / possible if possible else 0

    is_fund_data = fund is not None
    fund = fund if fund is not None else 0.0
    tech = tech if tech is not None else 0.0
    overall = overall if overall is not None else 0.0
    revis = by["revisions"]["status"]
    p = m.get("price")

    # ---- decision tree -----------------------------------------------------------------
    waits = []  # concrete things to wait for
    if earn_soon:
        waits.append(f"לחכות לדוח הרווחים ב-{ctx.get('next_earnings')}. סביב הדוח המחיר יכול לקפוץ חזק לכל כיוון")
    if timing == BAD and by["timing"]["title"].startswith("מתוחה") and m.get("ma50"):
        waits.append(f"המניה עלתה מהר לאחרונה. עדיף לחכות שתרד קצת, לבערך {m['ma50']:.2f}, או לקנות בכמה פעמים קטנות")
    if timing == BAD and by["timing"]["title"].startswith("בנפילה"):
        waits.append("לחכות שהמחיר יפסיק לרדת" + (f" ויחזור מעל {m['ma20']:.2f}" if m.get("ma20") else ""))
    if trend != GOOD and m.get("ma200") and p and p < m["ma200"]:
        waits.append(f"לחכות שהמחיר יעלה מעל {m['ma200']:.2f}. זה יהיה סימן שהירידה הארוכה נגמרה")
    elif trend != GOOD and m.get("ma50") and p and p < m["ma50"]:
        waits.append(f"לחכות שהמחיר יעלה מעל {m['ma50']:.2f}. זה יהיה סימן שהמניה חזרה לעלות")
    if market_bad:
        waits.append("הבורסה כולה בירידה. אם קונים, עדיף בכמה פעמים קטנות ולא בבת אחת")

    clear = not earn_soon and timing != BAD and not (market_bad and risk_lvl >= 4)
    if fund <= -0.35 or (trend == BAD and fund < 0.1 and tech < 0) or (tech <= -0.45 and fund < 0.3) or overall <= -0.25:
        verdict = "avoid"
    elif fund >= -0.05 and trend == GOOD and tech >= 0.2 and overall >= 0.22 and clear:
        verdict = "buy"
    elif fund >= 0.0 and trend != BAD and entry == GOOD and cat["status"] == GOOD and tech >= 0.05 \
            and overall >= 0.15 and clear:
        verdict = "buy"  # good price inside an uptrend, with signs of a coming rise
    elif fund >= -0.15 and overall >= -0.08:
        verdict = "wait"
    else:
        verdict = "avoid"

    if verdict == "buy" and cat["status"] == BAD:
        verdict = "wait"
        waits.append("יש סימנים שמוכרים גדולים יוצאים (" + (cat["neg_signals"] or ["חולשה"])[0] + "). לחכות שזה יתהפך")
    if verdict == "buy" and entry == BAD and by["entry"]["title"].startswith("רחוקה"):
        verdict = "wait"
        waits.append(f"המחיר רחוק מקו התמיכה. מחיר כניסה טוב יותר: בערך {m['ma50']:.2f}, או לקנות בחלקים")
    if verdict == "buy" and revis == BAD:
        verdict = "wait"
        waits.append("האנליסטים מורידים עכשיו את תחזיות הרווח. לחכות שהתחזיות יתייצבו")
    if verdict == "buy" and mt is not None and mt <= -0.2 and trust >= 0.5:
        verdict = "wait"
        waits.append("לפי 3 השנים האחרונות, מניות עם גרף כזה לרוב לא עשו יותר מהשוק. לחכות לשיפור בגרף")

    # how attractive is buying right now: business + trend, plus entry price and early signs of a rise
    opp = 50 + 22 * overall + 8 * (mt or 0) + {GOOD: 12, OK: 0, BAD: -12, NA: 0}[entry] \
        + min(4 * len(cat["signals"]), 16) - min(5 * len(cat["neg_signals"]), 15)
    opp = int(max(0, min(100, round(opp))))

    # confidence: enough data, a clear score, and the parts pointing the same way
    signs = [v for v in (tech, fund if is_fund_data else None, sent) if v is not None and abs(v) > 0.1]
    agree = len(signs) <= 1 or all(x > 0 for x in signs) or all(x < 0 for x in signs)
    confidence = "גבוהה" if coverage > 0.7 and abs(overall) > 0.3 and agree \
        else "בינונית" if coverage > 0.5 and (agree or abs(overall) > 0.3) else "נמוכה"
    edge = _edge(ctx.get("tech_model")) if ctx.get("tech_model") else None

    # ---- headline reasons ---------------------------------------------------------------
    def top(lst, n):
        return sorted(lst, key=lambda c: -RANK.get(c["key"], c["weight"]))[:n]

    if verdict == "buy":
        summary = "חברה במצב טוב, והמחיר בעלייה. אין כרגע סיבה מיוחדת לחכות."
        if entry == GOOD:
            summary = "חברה במצב טוב, והמחיר ירד קצת לקו תמיכה בתוך מגמה עולה. זה מחיר כניסה טוב."
        if cat["status"] == GOOD:
            summary += " יש גם סימנים לעלייה קרובה."
        reasons = [_r(c) for c in top(greens, 4)]
        cautions = [c["title"] for c in reds]
    elif verdict == "wait":
        if fund >= 0.2 and (earn_soon or timing == BAD or trend != GOOD or market_bad):
            summary = "חברה טובה, אבל זה לא הרגע הכי טוב לקנות."
        else:
            summary = "יש דברים טובים ויש דברים פחות טובים. עדיף לחכות שהתמונה תתבהר."
        reasons = [_r(c) for c in top(reds, 3)] + [_r(c) for c in top(greens, 2)]
        cautions = []
    else:
        summary = "יותר מדי סימני אזהרה כרגע. יש היום מניות במצב טוב יותר."
        reasons = [_r(c) for c in top(reds, 4)]
        cautions = [c["title"] for c in greens]

    ex = exit_plan(m, f, ctx.get("upside")) if verdict != "avoid" else {}
    return {"verdict": verdict, "summary": summary, "exit": ex, "reasons": reasons, "cautions": cautions,
            "waits": waits if verdict != "avoid" else [w for w in waits if "200" in w][:1],
            "score": round(overall * 100), "fund_score": round(fund * 100), "opp": opp,
            "parts": {"tech": round(tech * 100), "fund": round(fund * 100) if is_fund_data else None,
                      "sent": round(sent * 100) if sent is not None else None,
                      "model": round(mt * 100) if mt is not None else None},
            "edge": edge,
            "entry": entry, "signals": cat["signals"][:5], "neg_signals": cat["neg_signals"][:3],
            "confidence": confidence, "checks": checks,
            "counts": {"good": len(greens), "bad": len(reds),
                       "ok": sum(1 for c in checks if c["status"] == OK)}}


def earnings_context(info: dict, edates: list[dict] | None, today: datetime | None = None) -> dict:
    """Days to next earnings + recent EPS surprises (fractions)."""
    today = today or datetime.now(timezone.utc)
    nxt = None
    for k in ("earningsTimestampStart", "earningsTimestamp"):
        ts = _f(info.get(k))
        if ts:
            d = datetime.fromtimestamp(ts, timezone.utc)
            if d.date() >= today.date():
                nxt = d
                break
    surprises = []
    for e in edates or []:
        if e.get("date") and datetime.fromisoformat(e["date"]).date() >= today.date() and e.get("surprise") is None:
            d = datetime.fromisoformat(e["date"])
            if nxt is None or d < nxt:
                nxt = d
        elif e.get("surprise") is not None:
            surprises.append(e["surprise"])
    out = {"surprises": surprises[:4], "last_surprise": surprises[0] if surprises else None}
    if nxt:
        out["days_to_earnings"] = (nxt.date() - today.date()).days
        out["next_earnings"] = nxt.strftime("%d/%m/%Y")
    return out
