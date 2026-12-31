"""Deterministic price studies on the local OHLCV cache (no model involved).

Four studies back the MCP tools price_window_study, signal_event_study and backtest_signal_rule:
  * price_window_study   - total return, max drawdown, peak/low dates, RSI>80 days, Bollinger position,
                           volume ratio, benchmark-relative (abnormal) return, post-disclosure reaction.
  * signal_event_study   - event lists with forward returns for: RSI above a level, RSI<=30 together with a lower-band
                           touch, lower-band touches, negative RSI divergence, Bollinger squeeze and breakout; optional regimes.
  * backtest_rule_study  - lower-band-and-RSI rule with in-sample / out-of-sample split, trading costs, buy-and-hold.
  * backtest_trend_study - RSI-cross trend rule with a middle-band exit, Sharpe, drawdown, dependence on the best trade.

Conventions (stated in every result):
  * Data never extends past the analysis date (2026-09-10).
  * Forward returns are close-to-close from the event close; windows that are not complete by the analysis date are excluded.
  * A lower-band touch means Low <= lower Bollinger band (20 days, 2 standard deviations); consecutive days are one event.
  * RSI is the project's Wilder RSI(14) from analysis.indicators.
  * summary_lines are written in Turkish when lang='tr' (set by the harness for Turkish questions), else in English.
    The interpretation lines are fixed rules applied to the numbers (thresholds are written in the line), not model judgement.
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, ".."))

from indicators import calculate_rsi, calculate_bollinger_bands   # noqa: E402

CACHE = os.path.join(_HERE, "..", "..", "data", "universe_cache")
ANALYSIS_DATE = pd.Timestamp("2026-09-10")
DEFAULT_START = "2024-01-01"


def _L(lang, en, tr):
    return tr if str(lang).lower().startswith("tr") else en


def _yn(lang, v):
    return _L(lang, "yes" if v else "no", "evet" if v else "hayır")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _load(ticker: str) -> pd.DataFrame:
    t = ticker.upper().replace(".IS", "").strip()
    path = os.path.join(CACHE, f"{t}.csv")
    if not os.path.isfile(path):
        raise ValueError(f"no cached price data for '{t}'")
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df.loc[df.index <= ANALYSIS_DATE]


def _with_indicators(ticker: str) -> pd.DataFrame:
    df = _load(ticker)
    df["RSI14"] = calculate_rsi(df, 14)
    df = calculate_bollinger_bands(df)
    df["BW"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Middle"]
    df["VolRatio20"] = df["Volume"] / df["Volume"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    return df


def _ts(s, default=None):
    if not s:
        return default
    return min(pd.Timestamp(s), ANALYSIS_DATE)


def _pct(x, k=2):
    return None if x is None or pd.isna(x) else round(float(x) * 100, k)


def _d(ts):
    return None if ts is None else pd.Timestamp(ts).strftime("%Y-%m-%d")


def _csv(s):
    return [x.strip() for x in str(s or "").replace(";", ",").split(",") if x.strip()]


def _fwd(close: pd.Series, pos: int, h: int):
    return None if pos + h >= len(close) else float(close.iloc[pos + h] / close.iloc[pos] - 1)


def _summ(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"n_complete": 0, "mean_pct": None, "median_pct": None, "positive_rate_pct": None}
    a = np.array(v)
    return {"n_complete": len(v), "mean_pct": _pct(a.mean()), "median_pct": _pct(np.median(a)),
            "positive_rate_pct": round(float((a > 0).mean()) * 100, 1)}


def _streak_starts(mask: pd.Series) -> list:
    """First day of every run of consecutive True values."""
    prev = mask.shift(1, fill_value=False)
    return list(mask.index[mask & ~prev])


# ---------------------------------------------------------------------------
# 1. price window study
# ---------------------------------------------------------------------------

def _window_stats(ticker: str, start, end) -> dict:
    df = _with_indicators(ticker)
    w = df.loc[(df.index >= start) & (df.index <= end)]
    if len(w) < 2:
        raise ValueError(f"{ticker}: fewer than two trading days between {_d(start)} and {_d(end)}")
    c = w["Close"]
    run_max = c.cummax()
    dd = c / run_max - 1
    trough = dd.idxmin()
    peak_before = c.loc[:trough].idxmax()
    low_d = c.idxmin()
    after_low = c.loc[low_d:]
    high_after_low = after_low.idxmax()
    rsi = w["RSI14"]
    over80 = _streak_starts(rsi > 80)
    last = w.iloc[-1]
    pctb = (last["Close"] - last["BB_Lower"]) / (last["BB_Upper"] - last["BB_Lower"]) if pd.notna(last["BB_Upper"]) else None
    pk = w.loc[high_after_low]
    pk_pctb = (pk["Close"] - pk["BB_Lower"]) / (pk["BB_Upper"] - pk["BB_Lower"]) if pd.notna(pk["BB_Upper"]) else None
    return {
        "ticker": ticker.upper(),
        "first_date": _d(c.index[0]), "last_date": _d(c.index[-1]),
        "first_close": round(float(c.iloc[0]), 4), "last_close": round(float(c.iloc[-1]), 4),
        "total_return_pct": _pct(c.iloc[-1] / c.iloc[0] - 1),
        "max_drawdown_pct": _pct(dd.min()),
        "max_drawdown_peak_date": _d(peak_before), "max_drawdown_trough_date": _d(trough),
        "highest_close_date": _d(c.idxmax()), "highest_close": round(float(c.max()), 4),
        "lowest_close_date": _d(low_d), "lowest_close": round(float(c.min()), 4),
        "rise_from_lowest_close_to_end_pct": _pct(c.iloc[-1] / c.min() - 1),
        "rise_from_lowest_close_to_next_high_pct": _pct(c.loc[high_after_low] / c.min() - 1),
        "next_high_after_low_date": _d(high_after_low),
        "days_from_low_to_next_high": int(len(c.loc[low_d:high_after_low]) - 1),
        "rsi_max": round(float(rsi.max()), 1) if rsi.notna().any() else None,
        "rsi_max_date": _d(rsi.idxmax()) if rsi.notna().any() else None,
        "rsi_last": round(float(last["RSI14"]), 1) if pd.notna(last["RSI14"]) else None,
        "rsi_above_80_in_window": bool((rsi > 80).any()),
        "rsi_above_80_first_dates": [_d(x) for x in over80[:10]],
        "n_rsi_above_80_days": int((rsi > 80).sum()),
        "bollinger_percent_b_at_end": None if pctb is None else round(float(pctb), 2),
        "bollinger_percent_b_at_next_high": None if pk_pctb is None else round(float(pk_pctb), 2),
        "volume_vs_20d_avg_at_end": None if pd.isna(last["VolRatio20"]) else round(float(last["VolRatio20"]), 2),
        "volume_vs_20d_avg_at_next_high": None if pd.isna(pk["VolRatio20"]) else round(float(pk["VolRatio20"]), 2),
        "mean_volume_vs_20d_avg_in_window": round(float(w["VolRatio20"].mean()), 2),
        "_close": c,
    }


def price_window_study(tickers: str, start: str = "", end: str = "", benchmarks: str = "", event_quarter: str = "",
                       lang: str = "en") -> dict:
    dflt = pd.Timestamp(DEFAULT_START)
    if event_quarter and not start and len(event_quarter) == 6 and event_quarter[:4].isdigit() and event_quarter[5].isdigit():
        dflt = pd.Timestamp(f"{event_quarter[:4]}-{(int(event_quarter[5]) - 1) * 3 + 1:02d}-01")   # window starts with the quarter
    s, e = _ts(start, dflt), _ts(end, ANALYSIS_DATE)
    names = _csv(tickers)
    if not names:
        raise ValueError("tickers is required, e.g. 'KRDMD,PGSUS'")
    stocks = [_window_stats(t, s, e) for t in names]
    bench = [_window_stats(b, s, e) for b in _csv(benchmarks)]
    ranking = sorted(stocks, key=lambda x: x["total_return_pct"], reverse=True)
    lines = [_L(lang, f"Window {_d(s)} to {_d(e)} (first and last trading day inside it); returns are close-to-close and exclude dividends.",
                f"Pencere {_d(s)} - {_d(e)} (içindeki ilk ve son işlem günü); getiriler kapanıştan kapanışa, temettü hariç.")]
    for r in ranking:
        lines.append(_L(lang,
            f"{r['ticker']}: total return {r['total_return_pct']}% ({r['first_date']} close {r['first_close']} to {r['last_date']} close {r['last_close']}); "
            f"maximum drawdown {r['max_drawdown_pct']}% (peak {r['max_drawdown_peak_date']}, trough {r['max_drawdown_trough_date']}); "
            f"highest close {r['highest_close']} on {r['highest_close_date']}.",
            f"{r['ticker']}: toplam getiri %{r['total_return_pct']} ({r['first_date']} kapanışı {r['first_close']} -> {r['last_date']} kapanışı {r['last_close']}); "
            f"maksimum düşüş %{r['max_drawdown_pct']} (zirve {r['max_drawdown_peak_date']}, dip {r['max_drawdown_trough_date']}); "
            f"en yüksek kapanış {r['highest_close']} ({r['highest_close_date']})."))
    if len(ranking) > 1:
        lines.append(_L(lang, "Ranking by total return, best to worst: ", "Toplam getiriye göre en iyiden en kötüye sıralama: ")
                     + " > ".join(f"{r['ticker']} ({r['total_return_pct']}%)" for r in ranking) + ".")
    abn = []
    for r in stocks:
        for b in bench:
            diff = round(r["total_return_pct"] - b["total_return_pct"], 2)
            abn.append({"ticker": r["ticker"], "benchmark": b["ticker"], "stock_return_pct": r["total_return_pct"],
                        "benchmark_return_pct": b["total_return_pct"], "abnormal_return_pct_points": diff})
            lines.append(_L(lang,
                f"Abnormal return of {r['ticker']} vs {b['ticker']} over the window: {r['total_return_pct']}% - {b['total_return_pct']}% = {diff} percentage points (simple difference, no beta adjustment).",
                f"{r['ticker']} için {b['ticker']}'e göre anormal getiri: %{r['total_return_pct']} - %{b['total_return_pct']} = {diff} puan (basit fark, beta düzeltmesi yok)."))
    for r in stocks:
        for b in bench:
            if b["ticker"] == "XU100" or r["total_return_pct"] <= 0:
                continue
            share = b["total_return_pct"] / r["total_return_pct"] * 100
            sector = b["total_return_pct"] > 0 and share >= 50
            lines.append(_L(lang,
                f"Reading vs peer {b['ticker']}: it returned {b['total_return_pct']}% against {r['total_return_pct']}% for {r['ticker']} (the peer's return is {round(share)}% of the stock's), "
                f"so the move looks {'largely shared with the peer (sector-wide move)' if sector else 'mostly specific to the company (the peer rose much less)'}; rule: shared if the peer's return is positive and at least 50% of the stock's. Descriptive, not causal.",
                f"{b['ticker']} ile karşılaştırma: {b['ticker']} %{b['total_return_pct']}, {r['ticker']} %{r['total_return_pct']} getirdi (emsalin getirisi hissenin %{round(share)}'i); "
                f"hareket {'büyük ölçüde emsalle ortak (sektörel hareket)' if sector else 'ağırlıklı olarak şirkete özgü (emsal çok daha az yükseldi)'} görünüyor; kural: emsal getirisi pozitif ve hisse getirisinin en az %50'si ise ortak. Betimleyicidir, nedensellik değildir."))
            bx = next((x for x in bench if x["ticker"] == "XU100"), None)
            if bx is not None:
                lines.append(_L(lang,
                    f"Reading vs index: {r['ticker']} beat XU100 by {round(r['total_return_pct'] - bx['total_return_pct'], 2)} percentage points, so the move was not just a market-wide rise." if r["total_return_pct"] > bx["total_return_pct"]
                    else f"Reading vs index: {r['ticker']} did not beat XU100 in this window.",
                    f"Endeksle karşılaştırma: {r['ticker']}, XU100'ü {round(r['total_return_pct'] - bx['total_return_pct'], 2)} puan geçti; hareket yalnızca piyasa genelindeki bir yükseliş değildi." if r["total_return_pct"] > bx["total_return_pct"]
                    else f"Endeksle karşılaştırma: {r['ticker']} bu pencerede XU100'ü geçemedi."))
    for r in stocks:
        vol_hi = (r["volume_vs_20d_avg_at_next_high"] or 0) >= 1.5
        lines.append(_L(lang,
            f"{r['ticker']}: lowest close {r['lowest_close']} on {r['lowest_close_date']}; rise from that low to the window end {r['rise_from_lowest_close_to_end_pct']}%, "
            f"to the next high ({r['next_high_after_low_date']}, {r['days_from_low_to_next_high']} trading days later) {r['rise_from_lowest_close_to_next_high_pct']}%. "
            f"RSI(14) maximum {r['rsi_max']} on {r['rsi_max_date']}, last {r['rsi_last']}; RSI above 80 in the window: "
            f"{'yes, ' + str(r['n_rsi_above_80_days']) + ' days, first on ' + ', '.join(r['rsi_above_80_first_dates'][:5]) if r['rsi_above_80_in_window'] else 'no'}. "
            f"Bollinger %B at the window end {r['bollinger_percent_b_at_end']} (above 1 means outside the upper band, below 0 outside the lower band), "
            f"at the next high {r['bollinger_percent_b_at_next_high']}; volume vs 20-day average at the end {r['volume_vs_20d_avg_at_end']}x, at the next high {r['volume_vs_20d_avg_at_next_high']}x"
            f"{' (at least 1.5x: strong participation at the peak)' if vol_hi else ''}.",
            f"{r['ticker']}: en düşük kapanış {r['lowest_close']} ({r['lowest_close_date']}); bu dipten pencere sonuna yükseliş %{r['rise_from_lowest_close_to_end_pct']}, "
            f"sonraki zirveye ({r['next_high_after_low_date']}, {r['days_from_low_to_next_high']} işlem günü sonra) %{r['rise_from_lowest_close_to_next_high_pct']}. "
            f"RSI(14) en yüksek {r['rsi_max']} ({r['rsi_max_date']}), son {r['rsi_last']}; pencerede RSI 80'in üzerine çıktı mı: "
            f"{'evet, ' + str(r['n_rsi_above_80_days']) + ' gün, ilk tarihler ' + ', '.join(r['rsi_above_80_first_dates'][:5]) if r['rsi_above_80_in_window'] else 'hayır'}. "
            f"Bollinger %B pencere sonunda {r['bollinger_percent_b_at_end']} (1'in üstü üst bandın dışı, 0'ın altı alt bandın dışı), "
            f"zirvede {r['bollinger_percent_b_at_next_high']}; hacim 20 günlük ortalamaya göre sonda {r['volume_vs_20d_avg_at_end']} kat, zirvede {r['volume_vs_20d_avg_at_next_high']} kat"
            f"{' (en az 1,5 kat: zirvede güçlü katılım)' if vol_hi else ''}."))
    if event_quarter:   # keep the answer short: the total return line and a one-line RSI note per stock
        lines = [lines[0]] + [_L(lang,
            f"{r['ticker']}: total return {r['total_return_pct']}% over the window; RSI(14) above 80 in the window: "
            f"{'yes, ' + str(r['n_rsi_above_80_days']) + ' days, maximum ' + str(r['rsi_max']) + ' on ' + str(r['rsi_max_date']) if r['rsi_above_80_in_window'] else 'no'}.",
            f"{r['ticker']}: pencere boyunca toplam getiri %{r['total_return_pct']}; pencerede RSI(14) 80'in üzerinde: "
            f"{'evet, ' + str(r['n_rsi_above_80_days']) + ' gün, en yüksek ' + str(r['rsi_max']) + ' (' + str(r['rsi_max_date']) + ')' if r['rsi_above_80_in_window'] else 'hayır'}.")
            for r in stocks]
    event = None
    if event_quarter:
        event = _reaction(names[0], event_quarter, (bench[0]["ticker"] if bench else "XU100"), lang)
        lines = event.pop("lines") + lines   # the disclosure reaction is the point of such a question: put it first
    return {"as_of": _d(ANALYSIS_DATE), "window": [_d(s), _d(e)], "ranking_by_total_return": [r["ticker"] for r in ranking],
            "stocks": [{k: v for k, v in r.items() if k != "_close"} for r in stocks],
            "benchmarks": [{k: v for k, v in r.items() if k not in ("_close",)} for r in bench] if bench else [],
            "abnormal_returns": abn, "disclosure_reaction": event, "summary_lines": lines,
            "warnings": [_L(lang, "Price returns exclude dividends. Abnormal return is a simple difference to the benchmark return, not a market-model estimate.",
                            "Getiriler temettü hariçtir. Anormal getiri, kıyas getirisine göre basit farktır; piyasa modeli tahmini değildir."),
                         _L(lang, "Statistics describe the past; they are not a forecast.", "İstatistikler geçmişi anlatır; tahmin değildir.")]}


def _reaction(ticker: str, quarter: str, bench: str, lang: str = "en") -> dict:
    """Return after the (estimated) KAP disclosure date of a quarter and a naive pre-event momentum baseline."""
    from fundamental_reaction import _build_pit_fundamentals
    pit = _build_pit_fundamentals(ticker.upper())
    row = pit[pit["period"] == quarter.upper()]
    if row.empty:
        raise ValueError(f"no disclosure date for {ticker} {quarter}; periods: {list(pit['period'])[-4:]}")
    disc = pd.Timestamp(row.iloc[0]["disclosure_date"])
    df = _with_indicators(ticker)
    b = _load(bench)["Close"]
    c = df["Close"]
    pos = int(c.index.get_indexer([disc], method="ffill")[0])
    if pos < 0:
        raise ValueError("disclosure date precedes the data")
    base_date = c.index[pos]
    bpos = int(b.index.get_indexer([base_date], method="ffill")[0])
    res = {}
    for h in (1, 5, 20):
        r = _fwd(c, pos, h)
        rb = _fwd(b, bpos, h)
        res[f"{h}d"] = {"stock_return_pct": _pct(r), "benchmark_return_pct": _pct(rb),
                        "abnormal_pct_points": None if r is None or rb is None else round((r - rb) * 100, 2),
                        "complete": r is not None}
    pre20 = float(c.iloc[pos] / c.iloc[pos - 20] - 1) if pos >= 20 else None
    daily = (1 + pre20) ** (1 / 20) - 1 if pre20 is not None else None
    for h in (1, 5, 20):
        res[f"{h}d"]["momentum_only_baseline_pct"] = None if daily is None else _pct((1 + daily) ** h - 1)
    rsi_at = df["RSI14"].iloc[pos]
    T = ticker.upper()
    lines = [_L(lang,
        f"{T} {quarter.upper()} disclosure date (ESTIMATED as quarter end + 30/45 days, not a real KAP timestamp): {_d(disc)}; reference close is the {_d(base_date)} close.",
        f"{T} {quarter.upper()} bilanço açıklama tarihi (TAHMİNİ: çeyrek sonu + 30/45 gün, gerçek KAP saati değil): {_d(disc)}; referans kapanış {_d(base_date)} kapanışıdır.")]
    for h in (1, 5, 20):
        x = res[f"{h}d"]
        if x["complete"]:
            lines.append(_L(lang,
                f"After {h} trading day(s): {T} {x['stock_return_pct']}%, {bench.upper()} {x['benchmark_return_pct']}%, abnormal {x['abnormal_pct_points']} percentage points; "
                f"momentum-only baseline (the previous 20-day trend simply continuing): {x['momentum_only_baseline_pct']}%.",
                f"{h} işlem günü sonra: {T} %{x['stock_return_pct']}, {bench.upper()} %{x['benchmark_return_pct']}, anormal getiri {x['abnormal_pct_points']} puan; "
                f"yalnızca momentum baz çizgisi (önceki 20 günlük eğilimin aynen sürmesi): %{x['momentum_only_baseline_pct']}."))
        else:
            lines.append(_L(lang, f"After {h} trading day(s): window not complete by the analysis date (excluded).",
                            f"{h} işlem günü sonra: pencere analiz tarihine kadar tamamlanmadı (hariç tutuldu)."))
    lines.append(_L(lang,
        f"RSI(14) on the reference date: {round(float(rsi_at), 1)}; the 20-day return BEFORE the disclosure date was {_pct(pre20)}% (this is not a post-disclosure return).",
        f"Referans tarihte RSI(14): {round(float(rsi_at), 1)}; açıklamadan ÖNCEKİ 20 günlük getiri %{_pct(pre20)} (açıklama sonrası getiri değildir)."))
    x5 = res["5d"]
    if x5["complete"] and x5["stock_return_pct"] is not None and x5["momentum_only_baseline_pct"] is not None:
        act, base = x5["stock_return_pct"], x5["momentum_only_baseline_pct"]
        rest = round(act - base, 2)
        if act > 0 and base > 0:
            part = round(min(base / act, 1) * 100)
            lines.append(_L(lang,
                f"Split of the 5-day move ({act}%): about {part}% of it is what the earlier trend alone would give ({base}%); the remaining {rest} percentage points are not explained by prior momentum "
                f"(disclosure, news, market and noise together), and the abnormal return vs {bench.upper()} is {x5['abnormal_pct_points']} points. Association only, one quarter.",
                f"5 günlük hareketin ({act}%) ayrımı: yaklaşık %{part}'i önceki eğilimin tek başına vereceği kısım (%{base}); kalan {rest} puan önceki momentumla açıklanamıyor "
                f"(bilanço, haber, piyasa ve gürültü birlikte), {bench.upper()}'a göre anormal getiri {x5['abnormal_pct_points']} puan. Yalnızca ilişkidir, tek çeyrek."))
        else:
            lines.append(_L(lang,
                f"Split of the 5-day move: actual {act}%, momentum-only baseline {base}%, difference {rest} percentage points (not separable further).",
                f"5 günlük hareketin ayrımı: gerçek %{act}, yalnızca momentum baz çizgisi %{base}, fark {rest} puan (daha fazla ayrıştırılamaz)."))
    lines.append(_L(lang,
        "Method: compare the actual post-disclosure return with the return the previous 20-day trend alone would give (momentum baseline) and with the benchmark (abnormal return); "
        "a stricter separation would need many quarters (event study) and a market model. This is not a causal estimate.",
        "Yöntem: açıklama sonrası gerçek getiri, önceki 20 günlük eğilimin tek başına vereceği getiriyle (momentum baz çizgisi) ve kıyas endeksiyle (anormal getiri) karşılaştırılır; "
        "daha sıkı bir ayrım için çok sayıda çeyrek (olay çalışması) ve bir piyasa modeli gerekir. Nedensel tahmin değildir."))
    return {"quarter": quarter.upper(), "estimated_disclosure_date": _d(disc), "reference_date": _d(base_date),
            "benchmark": bench.upper(), "horizons": res, "pre_event_20d_return_pct": _pct(pre20),
            "rsi_at_reference": round(float(rsi_at), 1), "lines": lines}


# ---------------------------------------------------------------------------
# 2. signal event study
# ---------------------------------------------------------------------------

SIGNALS = ("rsi_above", "rsi_below", "oversold_lower_band", "lower_band_touch", "rsi_negative_divergence", "bb_squeeze")


def _events_frame(df: pd.DataFrame, signal: str, thr: float, start, end, lang="en", pivot_window=5) -> tuple[list, dict]:
    """Return (list of event dicts with 'date' = signal confirmation date, extra info)."""
    d = df.loc[df.index <= ANALYSIS_DATE]
    inwin = (d.index >= start) & (d.index <= end)
    extra, evs = {}, []
    if signal == "rsi_above":
        thr = thr or 80.0
        m = (d["RSI14"] > thr) & inwin
        for t in _streak_starts(m):
            r = d.loc[t]
            evs.append({"date": t, "rsi": round(float(r["RSI14"]), 1), "outside_upper_band": bool(r["Close"] > r["BB_Upper"]),
                        "close": round(float(r["Close"]), 4)})
        extra["definition"] = _L(lang, f"First day of each run of days with RSI(14) > {thr}; outside_upper_band = close above the upper Bollinger band on that day.",
                                 f"RSI(14) > {thr} olan ardışık günlerin ilk günü; üst bandın dışı = o gün kapanışın üst Bollinger bandının üzerinde olması.")
    elif signal == "rsi_below":
        thr = thr or 30.0
        m = (d["RSI14"] < thr) & inwin
        for t in _streak_starts(m):
            r = d.loc[t]
            evs.append({"date": t, "rsi": round(float(r["RSI14"]), 1), "close": round(float(r["Close"]), 4)})
        extra["definition"] = _L(lang, f"First day of each run of days with RSI(14) < {thr} (the day RSI falls below the level; no Bollinger condition).",
                                 f"RSI(14) < {thr} olan ardışık günlerin ilk günü (RSI'ın eşiğin altına indiği gün; Bollinger koşulu yok).")
    elif signal in ("oversold_lower_band", "lower_band_touch"):
        thr = thr or 30.0
        touch = d["Low"] <= d["BB_Lower"]
        m = ((d["RSI14"] <= thr) & touch if signal == "oversold_lower_band" else touch) & inwin
        for t in _streak_starts(m):
            r = d.loc[t]
            evs.append({"date": t, "rsi": round(float(r["RSI14"]), 1), "close": round(float(r["Close"]), 4),
                        "close_below_lower_band": bool(r["Close"] < r["BB_Lower"])})
        extra["definition"] = (_L(lang, f"First day of each run of days with RSI(14) <= {thr} AND low <= lower Bollinger band.",
                                  f"RSI(14) <= {thr} VE gün içi düşük <= alt Bollinger bandı olan ardışık günlerin ilk günü.") if signal == "oversold_lower_band"
                               else _L(lang, "First day of each run of days with low <= lower Bollinger band (a touch, or a close below it).",
                                       "Gün içi düşük <= alt Bollinger bandı olan (dokunuş veya altında kapanış) ardışık günlerin ilk günü."))
    elif signal == "rsi_negative_divergence":
        w = pivot_window
        c, rsi = d["Close"], d["RSI14"]
        piv = []
        for i in range(w, len(d) - w):
            seg = c.iloc[i - w:i + w + 1]
            if c.iloc[i] == seg.max() and pd.notna(rsi.iloc[i]) and seg.idxmax() == c.index[i]:
                piv.append(i)
        extra["definition"] = _L(lang,
            f"Definition: pivot high = highest close of {2 * w + 1} trading days (+-{w}); event date = pivot + {w} trading days (when it becomes known). "
            "Divergence = close >= 99.5% of the previous pivot's close and RSI at least 2 points lower, pivots at most 60 trading days apart.",
            f"Tanım: pivot tepe = {2 * w + 1} işlem gününün (+-{w}) en yüksek kapanışı; olay tarihi = pivot + {w} işlem günü (pivotun bilindiği gün). "
            "Uyumsuzluk = kapanış önceki pivotun kapanışının en az %99,5'i ve RSI en az 2 puan daha düşük; iki pivot arası en çok 60 işlem günü.")
        extra["pivots"] = [{"date": _d(c.index[i]), "close": round(float(c.iloc[i]), 2), "rsi": round(float(rsi.iloc[i]), 1)} for i in piv
                           if start <= c.index[i] <= end]
        for a, b in zip(piv[:-1], piv[1:]):
            conf = b + w
            if conf >= len(d) or not (start <= c.index[b] <= end) or b - a > 60:
                continue
            if c.iloc[b] >= 0.995 * c.iloc[a] and rsi.iloc[b] <= rsi.iloc[a] - 2:
                evs.append({"date": c.index[conf], "pivot_date": _d(c.index[b]), "prev_pivot_date": _d(c.index[a]),
                            "pivot_close": round(float(c.iloc[b]), 2), "prev_pivot_close": round(float(c.iloc[a]), 2),
                            "pivot_rsi": round(float(rsi.iloc[b]), 1), "prev_pivot_rsi": round(float(rsi.iloc[a]), 1),
                            "close": round(float(c.iloc[conf]), 4)})
    elif signal == "bb_squeeze":
        thr = thr or 0.10
        bw = d["BW"].loc[inwin]
        cut = float(bw.quantile(thr))
        m = (d["BW"] <= cut) & inwin
        days = list(m.index[m])
        groups, cur = [], []
        for t in days:      # merge squeeze days that are at most 5 trading days apart
            if cur and d.index.get_loc(t) - d.index.get_loc(cur[-1]) > 5:
                groups.append(cur)
                cur = []
            cur.append(t)
        if cur:
            groups.append(cur)
        extra["definition"] = _L(lang,
            f"Bandwidth = (upper - lower) / middle Bollinger band. A squeeze day has bandwidth in the lowest {int(thr * 100)}% of the days inside the window "
            f"(cut-off {round(cut, 4)}, computed on the whole window). Squeeze days at most 5 trading days apart form one squeeze period. "
            "Breakout = first close outside the bands within 20 trading days after the period's last day; it is false when the close 5 trading days later "
            "lies on the opposite side of the breakout-day close.",
            f"Bant genişliği = (üst - alt) / orta Bollinger bandı. Daralma günü: bant genişliği pencere içindeki günlerin en düşük %{int(thr * 100)}'inde "
            f"(eşik {round(cut, 4)}, tüm pencereden hesaplanır). Birbirinden en çok 5 işlem günü uzak daralma günleri tek dönem sayılır. "
            "Kırılım = dönem sonundan sonraki 20 işlem günü içinde bantların dışındaki ilk kapanış; 5 işlem günü sonraki kapanış kırılım günü kapanışına göre ters yöndeyse sahte kırılımdır.")
        extra["bandwidth_cutoff"] = round(cut, 4)
        for g in groups:
            lastpos = d.index.get_loc(g[-1])
            mn = d.loc[g, "BW"].idxmin()
            ev = {"date": g[-1], "squeeze_start": _d(g[0]), "squeeze_end": _d(g[-1]), "n_days": len(g),
                  "min_bandwidth": round(float(d.loc[mn, "BW"]), 4), "min_bandwidth_date": _d(mn), "close": round(float(d.loc[g[-1], "Close"]), 4)}
            brk = None
            for j in range(lastpos + 1, min(lastpos + 21, len(d))):
                r = d.iloc[j]
                if r["Close"] > r["BB_Upper"] or r["Close"] < r["BB_Lower"]:
                    brk = j
                    break
            if brk is None:
                ev["breakout"] = "none within 20 trading days (or data ended)"
            else:
                up = d["Close"].iloc[brk] > d["BB_Upper"].iloc[brk]
                ev["breakout_date"] = _d(d.index[brk])
                ev["breakout_direction"] = "up" if up else "down"
                ev["breakout_close"] = round(float(d["Close"].iloc[brk]), 4)
                r5 = _fwd(d["Close"], brk, 5)
                r20 = _fwd(d["Close"], brk, 20)
                ev["breakout_20d_return_pct"] = _pct(r20)
                ev["breakout_5d_return_pct"] = _pct(r5)
                ev["false_breakout"] = None if r5 is None else bool((r5 < 0) if up else (r5 > 0))
            evs.append(ev)
    else:
        raise ValueError(f"unknown signal '{signal}'; use one of {SIGNALS}")
    return evs, extra


def _regime_trend(df: pd.DataFrame, a, b) -> dict | None:
    """Trend descriptors of a date range: share of days with close above SMA50 and the return of SMA50 over the range."""
    w = df.loc[(df.index >= a) & (df.index <= b)].dropna(subset=["SMA50"])
    if len(w) < 20:
        return None
    return {"share_close_above_sma50_pct": round(float((w["Close"] > w["SMA50"]).mean()) * 100, 1),
            "sma50_change_pct": _pct(w["SMA50"].iloc[-1] / w["SMA50"].iloc[0] - 1),
            "price_change_pct": _pct(w["Close"].iloc[-1] / w["Close"].iloc[0] - 1)}


def signal_event_study(ticker: str, signal: str, start: str = "", end: str = "", rsi_threshold: float = 0.0,
                       horizons: str = "5,10,20", regimes: str = "", focus_month: str = "", lang: str = "en") -> dict:
    sig = signal.strip().lower()
    s, e = _ts(start, pd.Timestamp(DEFAULT_START)), _ts(end, ANALYSIS_DATE)
    hs = sorted({int(x) for x in _csv(horizons) if x.isdigit() and 0 < int(x) <= 60}) or [5, 10, 20]
    df = _with_indicators(ticker)
    c = df["Close"]
    evs, extra = _events_frame(df, sig, float(rsi_threshold or 0), s, e, lang)

    def fill(ev):
        pos = int(c.index.get_loc(ev["date"]))
        for h in hs:
            ev[f"fwd_{h}d_pct"] = _pct(_fwd(c, pos, h))
        ev["date"] = _d(ev["date"])
        return ev

    full = [fill(dict(x)) for x in evs]

    def stats(rows):
        out = {"n_events": len(rows)}
        for h in hs:
            out[f"{h}d"] = _summ([None if r[f"fwd_{h}d_pct"] is None else r[f"fwd_{h}d_pct"] / 100 for r in rows])
        return out

    regime_out = []
    for rg in _csv(regimes):
        if ":" not in rg:
            continue
        a, b = rg.split(":", 1)
        ra, rb = pd.Timestamp(a), min(pd.Timestamp(b), ANALYSIS_DATE)
        rows = [r for r in full if ra <= pd.Timestamp(r["date"]) <= rb]
        regime_out.append({"regime": f"{_d(ra)} / {_d(rb)}", "_a": ra, "_b": rb, "trend": _regime_trend(df, ra, rb), **stats(rows)})
    focus = None
    if focus_month and sig == "rsi_negative_divergence":
        m0 = pd.Timestamp(focus_month + "-01")
        seg = c.loc[(c.index >= m0) & (c.index < m0 + pd.offsets.MonthBegin(1)) & (c.index <= ANALYSIS_DATE)]
        if not seg.empty:
            top = seg.idxmax()
            pv = [p for p in extra.get("pivots", [])]
            near = [p for p in pv if abs((pd.Timestamp(p["date"]) - top).days) <= 7]
            hit = [x for x in full if x.get("pivot_date") and abs((pd.Timestamp(x["pivot_date"]) - top).days) <= 7]
            focus = {"month": focus_month, "highest_close_date": _d(top), "highest_close": round(float(seg.max()), 2),
                     "rsi_on_that_day": round(float(df.loc[top, "RSI14"]), 1), "pivot_found_near_it": near[:1],
                     "flagged_as_negative_divergence": bool(hit), "matching_events": hit[:2]}
    shown = full if len(full) <= 30 else full[-30:]
    overall = stats(full)
    word = {"rsi_above": ("RSI above level", "RSI eşik üstü"), "rsi_below": ("RSI below level", "RSI eşik altı"), "oversold_lower_band": ("RSI<=30 + lower band touch", "RSI<=30 + alt bant dokunuşu"),
            "lower_band_touch": ("lower band touch", "alt bant dokunuşu"), "rsi_negative_divergence": ("negative RSI divergence", "negatif RSI uyumsuzluğu"),
            "bb_squeeze": ("Bollinger squeeze", "Bollinger daralması")}[sig]
    lines = [_L(lang, f"{ticker.upper()} {word[0]} events between {_d(s)} and {_d(e)}: {len(full)} events. ",
                f"{ticker.upper()} {word[1]} olayları ({_d(s)} - {_d(e)}): {len(full)} olay. ") + extra.get("definition", "")]
    for h in hs:
        o = overall[f"{h}d"]
        lines.append(_L(lang,
            f"{h}-day forward return after the event close: {o['n_complete']} complete windows, mean {o['mean_pct']}%, median {o['median_pct']}%, "
            f"positive in {o['positive_rate_pct']}% (windows not complete by 2026-09-10 are excluded).",
            f"Olay kapanışından {h} işlem günü sonraki getiri: {o['n_complete']} tamamlanmış pencere, ortalama %{o['mean_pct']}, medyan %{o['median_pct']}, "
            f"pozitif oranı %{o['positive_rate_pct']} (2026-09-10'a kadar tamamlanmayan pencereler hariç)."))
    h_last = hs[-1]
    if sig in ("oversold_lower_band", "lower_band_touch") and not regime_out:
        done = [x for x in full if x.get(f"fwd_{h_last}d_pct") is not None]
        good = [x for x in done if x[f"fwd_{h_last}d_pct"] > 0]
        bad = [x for x in done if x[f"fwd_{h_last}d_pct"] <= 0]
        lines.append(_L(lang,
            f"Outcome after {h_last} trading days (rule: close higher than the event close = rebound): {len(good)} of {len(done)} events rebounded"
            + (f"; no rebound: {', '.join(x['date'] for x in bad[:8])}." if bad else "."),
            f"{h_last} işlem günü sonraki sonuç (kural: kapanış olay kapanışından yüksekse yukarı dönüş): {len(done)} olayın {len(good)} tanesinde yukarı dönüş oldu"
            + (f"; dönüş olmayanlar: {', '.join(x['date'] for x in bad[:8])}." if bad else ".")))
    if sig != "bb_squeeze":
        for x in shown[-20:]:
            extra_txt = ""
            if sig == "rsi_above":
                extra_txt = _L(lang, f", close {'OUTSIDE' if x['outside_upper_band'] else 'inside'} the upper Bollinger band",
                               f", kapanış üst Bollinger bandının {'DIŞINDA' if x['outside_upper_band'] else 'içinde'}")
            elif sig in ("oversold_lower_band", "lower_band_touch"):
                extra_txt = _L(lang, f", close {'below' if x['close_below_lower_band'] else 'above'} the lower band",
                               f", kapanış alt bandın {'altında' if x['close_below_lower_band'] else 'üstünde'}")
            elif sig == "rsi_negative_divergence":
                extra_txt = _L(lang,
                    f" (pivot {x['pivot_date']} close {x['pivot_close']} RSI {x['pivot_rsi']} vs previous pivot {x['prev_pivot_date']} close {x['prev_pivot_close']} RSI {x['prev_pivot_rsi']})",
                    f" (pivot {x['pivot_date']} kapanış {x['pivot_close']} RSI {x['pivot_rsi']}; önceki pivot {x['prev_pivot_date']} kapanış {x['prev_pivot_close']} RSI {x['prev_pivot_rsi']})")
            fw = ", ".join(f"{h}d {x[f'fwd_{h}d_pct']}%" if x[f'fwd_{h}d_pct'] is not None else f"{h}d n/a" for h in hs)
            rb = ""
            if sig in ("oversold_lower_band", "lower_band_touch") and x.get(f"fwd_{h_last}d_pct") is not None:
                up = x[f"fwd_{h_last}d_pct"] > 0
                rb = _L(lang, f" -> {'rebound (close higher)' if up else 'no rebound (close lower)'} after {h_last} trading days",
                        f" -> {h_last} işlem günü sonra {'yukarı dönüş (kapanış yüksek)' if up else 'dönüş yok (kapanış düşük)'}")
            lines.append(_L(lang, f"Event {x['date']}: RSI {x['rsi'] if 'rsi' in x else x.get('pivot_rsi')}{extra_txt}; forward {fw}{rb}.",
                            f"Olay {x['date']}: RSI {x['rsi'] if 'rsi' in x else x.get('pivot_rsi')}{extra_txt}; sonraki getiri {fw}{rb}."))
    for r in regime_out:
        if r["n_events"] == 0:
            lines.append(_L(lang, f"Regime {r['regime']}: 0 events (no statistics).", f"Rejim {r['regime']}: 0 olay (istatistik yok)."))
        else:
          lines.append(_L(lang, f"Regime {r['regime']}: {r['n_events']} events; ", f"Rejim {r['regime']}: {r['n_events']} olay; ") + "; ".join(
            _L(lang, f"{h}d mean {r[f'{h}d']['mean_pct']}%, median {r[f'{h}d']['median_pct']}%, success rate {r[f'{h}d']['positive_rate_pct']}% (n={r[f'{h}d']['n_complete']})",
                 f"{h}g ortalama %{r[f'{h}d']['mean_pct']}, medyan %{r[f'{h}d']['median_pct']}, başarı oranı %{r[f'{h}d']['positive_rate_pct']} (n={r[f'{h}d']['n_complete']})") for h in hs))
        if r.get("trend"):
            t_ = r["trend"]
            lines.append(_L(lang,
                f"Regime {r['regime']} trend check: close above SMA50 on {t_['share_close_above_sma50_pct']}% of days (share of days with close > 50-day average), SMA50 change {t_['sma50_change_pct']}% (50-day average on the range's last day vs its first day), price change {t_['price_change_pct']}% (close-to-close over the range).",
                f"Rejim {r['regime']} trend kontrolü: günlerin %{t_['share_close_above_sma50_pct']}'inde kapanış SMA50'nin üzerinde (kapanışın 50 günlük ortalamanın üstünde olduğu gün payı), SMA50 değişimi %{t_['sma50_change_pct']} (50 günlük ortalamanın aralığın son günü ile ilk günü arasındaki değişimi), fiyat değişimi %{t_['price_change_pct']} (aralık boyunca kapanıştan kapanışa)."))
    if len(regime_out) >= 2:
        a_, b_ = regime_out[0], regime_out[1]
        ka = f"{hs[0]}d"
        ma, mb = a_[ka]["mean_pct"], b_[ka]["mean_pct"]
        sa, sb = a_[ka]["positive_rate_pct"], b_[ka]["positive_rate_pct"]
        if None in (ma, mb, sa, sb):
            empty_r = [x for x in (a_, b_) if not x["n_events"]]
            empty = [x["regime"] for x in empty_r]
            ext_en = ext_tr = ""
            if sig in ("rsi_below", "rsi_above") and empty_r:
                w_ = df.loc[(df.index >= empty_r[0]["_a"]) & (df.index <= empty_r[0]["_b"]), "RSI14"].dropna()
                if len(w_):
                    lo_ = sig == "rsi_below"
                    v_, d_ = (w_.min(), w_.idxmin()) if lo_ else (w_.max(), w_.idxmax())
                    ext_en = f" In that range the {'lowest' if lo_ else 'highest'} RSI(14) was {round(float(v_), 1)} on {_d(d_)}, so the level was never {'crossed below' if lo_ else 'exceeded'}."
                    ext_tr = f" Bu aralıkta RSI(14) {'en düşük' if lo_ else 'en yüksek'} {round(float(v_), 1)} ({_d(d_)}) oldu; eşik hiç {'aşağı geçilmedi' if lo_ else 'aşılmadı'}."
            lines.append(_L(lang,
                f"Same signal in both regimes? Cannot be compared: no events in {', '.join(empty)} (event counts {a_['n_events']} vs {b_['n_events']})." + ext_en,
                f"Sinyal iki rejimde aynı mı? Karşılaştırılamıyor: {', '.join(empty)} aralığında olay yok (olay sayıları {a_['n_events']} ve {b_['n_events']})." + ext_tr))
        if None not in (ma, mb, sa, sb):
            diff_ok = (ma > 0) != (mb > 0) or abs(sa - sb) >= 15 or abs(ma - mb) >= 2
            lines.append(_L(lang,
                f"Same signal in both regimes? {hs[0]}-day mean {ma}% vs {mb}%, success rate {sa}% vs {sb}%: "
                + ("NOT the same (rule: mean changes sign, or success rates differ by 15 points or more, or means differ by 2 points or more)." if diff_ok
                   else "broadly similar (differences below those limits).") + " Small samples; the events overlap.",
                f"Sinyal iki rejimde aynı mı? {hs[0]} günlük ortalama %{ma} ve %{mb}, başarı oranı %{sa} ve %{sb}: "
                + ("AYNI DEĞİL (kural: ortalamanın işareti değişiyor, başarı oranları en az 15 puan veya ortalamalar en az 2 puan farklı)." if diff_ok
                   else "genel olarak benzer (farklar bu sınırların altında).") + " Küçük örneklem; olaylar birbiriyle örtüşüyor."))
        if a_.get("trend") and b_.get("trend"):
            sa_, sb_ = a_["trend"]["share_close_above_sma50_pct"], b_["trend"]["share_close_above_sma50_pct"]
            sep = abs(sa_ - sb_) >= 10
            lines.append(_L(lang,
                f"Regime indicator: share of days with close above SMA50 is {sa_}% vs {sb_}%, so this indicator " + ("separates the two ranges (difference of 10 points or more)" if sep else "does NOT clearly separate the two ranges (difference below 10 points)")
                + "; SMA50 change " + f"{a_['trend']['sma50_change_pct']}% vs {b_['trend']['sma50_change_pct']}%. A simple observable rule: 'close above a rising SMA50 = uptrend regime, below a falling SMA50 = downtrend regime'.",
                f"Rejim göstergesi: kapanışın SMA50 üzerinde olduğu gün payı %{sa_} ve %{sb_}; bu gösterge iki dönemi " + ("ayırıyor (fark 10 puan veya daha fazla)" if sep else "net olarak AYIRMIYOR (fark 10 puanın altında)")
                + f"; SMA50 değişimi %{a_['trend']['sma50_change_pct']} ve %{b_['trend']['sma50_change_pct']}. Basit, gözlenebilir kural: 'yükselen SMA50 üzerinde kapanış = yükseliş rejimi, düşen SMA50 altında kapanış = düşüş rejimi'."))
    if sig == "rsi_below" and len(regime_out) >= 2 and any(not x["n_events"] for x in regime_out):
        alt_thr = float(rsi_threshold or 30.0) + 5.0       # fixed rule: when one range is empty, the same study is repeated 5 RSI points higher
        alt_ev, _ = _events_frame(df, sig, alt_thr, s, e, lang)
        alt_rows = []
        for ev in alt_ev:
            pos = int(c.index.get_loc(ev["date"]))
            raw_ = _fwd(c, pos, hs[0])
            alt_rows.append({"date": _d(ev["date"]), "rsi": ev["rsi"], "fwd": _pct(raw_), "raw": raw_})
        parts = []
        for r in regime_out:
            a_, b_ = r["_a"], r["_b"]
            sel = [x for x in alt_rows if a_ <= pd.Timestamp(x["date"]) <= b_]
            vals = [x["raw"] for x in sel if x["raw"] is not None]
            mean_ = None if not vals else _pct(float(np.mean(vals)))
            parts.append((r["regime"], len(sel), mean_, sel))
        lines.append(_L(lang,
            f"Alternative threshold (one range had no events, so the same study is repeated with RSI(14) < {alt_thr}): "
            + "; ".join(f"{a}: {n} events, mean {hs[0]}-day return {mm}%" for a, n, mm, _ in parts)
            + ". Events of the empty range: " + (", ".join(f"{x['date']} (RSI {x['rsi']}, {x['fwd']}%)" for x in parts[0][3] + parts[1][3] if x in parts[0][3]) or "none") + ". Different threshold, so it is an alternative, not the asked question.",
            f"Alternatif eşik (bir aralıkta olay olmadığı için aynı çalışma RSI(14) < {alt_thr} ile tekrarlandı): "
            + "; ".join(f"{a}: {n} olay, {hs[0]} günlük ortalama getiri %{mm}" for a, n, mm, _ in parts)
            + ". Boş aralığın olayları: " + (", ".join(f"{x['date']} (RSI {x['rsi']}, %{x['fwd']})" for x in parts[0][3]) or "yok") + ". Eşik farklı olduğu için bu bir alternatiftir, sorulan soru değildir."))
    if focus:
        lines.append(_L(lang,
            f"Focus {focus['month']}: highest close {focus['highest_close']} on {focus['highest_close_date']} (RSI {focus['rsi_on_that_day']}); "
            f"flagged as negative divergence by this definition: {'yes' if focus['flagged_as_negative_divergence'] else 'no'}.",
            f"Odak {focus['month']}: en yüksek kapanış {focus['highest_close']} ({focus['highest_close_date']}, RSI {focus['rsi_on_that_day']}); "
            f"bu tanıma göre negatif uyumsuzluk olarak işaretlendi mi: {'evet' if focus['flagged_as_negative_divergence'] else 'hayır'}."))
    for r in regime_out:
        r.pop("_a", None)
        r.pop("_b", None)
    out = {"ticker": ticker.upper(), "signal": sig, "as_of": _d(ANALYSIS_DATE), "window": [_d(s), _d(e)], "definition": extra.get("definition"),
           "n_events": len(full), "overall": overall, "regimes": regime_out, "focus": focus,
           "events_shown": ("all" if len(full) <= 30 else "latest 30 of %d" % len(full)), "events": shown, "summary_lines": lines,
           "warnings": [_L(lang, "Events from consecutive days are merged, but events within a few weeks can still overlap in their forward windows.",
                           "Ardışık günlerin olayları birleştirildi, ancak birkaç hafta içindeki olayların ileri pencereleri yine de örtüşebilir."),
                        _L(lang, "Forward returns are close-to-close and exclude trading costs. Past statistics are not a forecast.",
                           "İleri getiriler kapanıştan kapanışa, işlem maliyetleri hariçtir. Geçmiş istatistikler tahmin değildir.")]}
    if sig == "bb_squeeze":
        out["bandwidth_cutoff"] = extra["bandwidth_cutoff"]
        out.pop("overall")
        out["summary_lines"] = [lines[0]] + [
            _L(lang,
               f"Squeeze {x['squeeze_start']} to {x['squeeze_end']} ({x['n_days']} days, narrowest bandwidth {x['min_bandwidth']} on {x['min_bandwidth_date']}): "
               + (f"breakout {x['breakout_direction']} on {x['breakout_date']}; 5-day return {x['breakout_5d_return_pct']}%, 20-day return {x['breakout_20d_return_pct']}% from the breakout close; "
                  f"false breakout: {'yes' if x['false_breakout'] else 'no' if x['false_breakout'] is not None else 'cannot tell yet'}."
                  if "breakout_date" in x else x["breakout"] + "."),
               f"Daralma {x['squeeze_start']} - {x['squeeze_end']} ({x['n_days']} gün, en dar bant genişliği {x['min_bandwidth']}, {x['min_bandwidth_date']}): "
               + (f"kırılım {'yukarı' if x['breakout_direction'] == 'up' else 'aşağı'} yönlü, {x['breakout_date']}; kırılım kapanışından 5 günlük getiri %{x['breakout_5d_return_pct']}, 20 günlük getiri %{x['breakout_20d_return_pct']}; "
                  f"sahte kırılım: {'evet' if x['false_breakout'] else 'hayır' if x['false_breakout'] is not None else 'henüz belli değil'}."
                  if "breakout_date" in x else "20 işlem günü içinde kırılım yok (veya veri bitti).")) for x in full]
    return out


# ---------------------------------------------------------------------------
# 3. rule backtest (mean reversion)
# ---------------------------------------------------------------------------

def backtest_rule_study(ticker: str, in_sample_start: str = "2024-01-01", in_sample_end: str = "2025-12-31",
                        out_sample_start: str = "2026-01-01", out_sample_end: str = "2026-09-10",
                        rsi_below: float = 30.0, hold_days: int = 10, cost_pct_per_side: float = 0.1, lang: str = "en") -> dict:
    df = _with_indicators(ticker)
    sig = (df["Close"] < df["BB_Lower"]) & (df["RSI14"] < rsi_below)
    o, c = df["Open"], df["Close"]
    n = len(df)

    def run(a, b):
        a, b = pd.Timestamp(a), min(pd.Timestamp(b), ANALYSIS_DATE)
        idx = [i for i in range(n) if a <= df.index[i] <= b]
        if not idx:
            return None
        lo, hi = idx[0], idx[-1]
        trades, i, open_excl = [], lo, 0
        while i < hi:
            if sig.iloc[i] and i + 1 <= hi:
                e, x = i + 1, i + 1 + hold_days
                if x > hi:
                    open_excl += 1
                    break
                gross = float(c.iloc[x] / o.iloc[e] - 1)
                net = (1 + gross) * (1 - cost_pct_per_side / 100) ** 2 - 1
                trades.append({"signal_date": _d(df.index[i]), "signal_rsi": round(float(df["RSI14"].iloc[i]), 1), "entry_date": _d(df.index[e]), "exit_date": _d(df.index[x]),
                               "gross_pct": _pct(gross), "net_pct": _pct(net)})
                i = x + 1
            else:
                i += 1
        nets = np.array([t["net_pct"] / 100 for t in trades]) if trades else np.array([])
        tot_net = float(np.prod(1 + nets) - 1) if len(nets) else 0.0
        tot_gross = float(np.prod([1 + t["gross_pct"] / 100 for t in trades]) - 1) if trades else 0.0
        bh = float(c.iloc[hi] / o.iloc[lo] - 1)
        t_stat = None
        if len(nets) > 2 and nets.std(ddof=1) > 0:
            t_stat = round(float(nets.mean() / (nets.std(ddof=1) / np.sqrt(len(nets)))), 2)
        return {"period": f"{_d(df.index[lo])} to {_d(df.index[hi])}", "n_trades": len(trades),
                "win_rate_pct": None if not trades else round(float((nets > 0).mean()) * 100, 1),
                "mean_net_trade_pct": None if not trades else _pct(nets.mean()), "total_gross_return_pct": _pct(tot_gross),
                "total_net_return_pct_after_costs": _pct(tot_net), "buy_and_hold_return_pct": _pct(bh),
                "mean_trade_t_stat": t_stat, "trades_excluded_window_not_complete": open_excl, "trades": trades[:15]}

    ins = run(in_sample_start, in_sample_end)
    oos = run(out_sample_start, out_sample_end)
    flags = {
        "oos_n_trades_at_least_30": bool(oos and oos["n_trades"] >= 30),
        "oos_net_return_positive": bool(oos and oos["total_net_return_pct_after_costs"] > 0),
        "oos_beats_buy_and_hold": bool(oos and oos["total_net_return_pct_after_costs"] > oos["buy_and_hold_return_pct"]),
        "in_sample_net_return_positive": bool(ins and ins["total_net_return_pct_after_costs"] > 0),
    }
    validated = all(flags.values())
    lines = [_L(lang,
        f"Rule: signal day close < lower Bollinger band AND RSI(14) < {rsi_below}; buy at the next day's open, sell at the close of the {hold_days}th trading day after the entry day; "
        f"no new entry while a trade is open; cost {cost_pct_per_side}% per side (assumed, round trip {2 * cost_pct_per_side}% = {round(20 * cost_pct_per_side / 0.1)} bps; the project's default round-trip cost assumption is 20 bps).",
        f"Kural: sinyal günü kapanış < alt Bollinger bandı VE RSI(14) < {rsi_below}; ertesi gün açılışta al, giriş gününden sonraki {hold_days}. işlem günü kapanışında sat; "
        f"işlem açıkken yeni giriş yok; maliyet taraf başına %{cost_pct_per_side} (varsayım, gidiş-dönüş %{2 * cost_pct_per_side} = {round(20 * cost_pct_per_side / 0.1)} baz puan; projedeki varsayılan gidiş-dönüş maliyeti 20 baz puandır).")]
    for nm_en, nm_tr, r in (("In-sample", "Örneklem içi", ins), ("Out-of-sample", "Örneklem dışı", oos)):
        if r is None:
            lines.append(_L(lang, f"{nm_en}: no data in the period.", f"{nm_tr}: dönemde veri yok."))
            continue
        lines.append(_L(lang,
            f"{nm_en} {r['period']}: {r['n_trades']} trades, win rate {r['win_rate_pct']}%, total return after costs {r['total_net_return_pct_after_costs']}% "
            f"(before costs {r['total_gross_return_pct']}%), buy-and-hold {r['buy_and_hold_return_pct']}%, mean trade t-statistic {r['mean_trade_t_stat']}.",
            f"{nm_tr} {r['period']}: {r['n_trades']} işlem, kazanma oranı %{r['win_rate_pct']}, maliyet sonrası toplam getiri %{r['total_net_return_pct_after_costs']} "
            f"(maliyet öncesi %{r['total_gross_return_pct']}), al-tut %{r['buy_and_hold_return_pct']}, işlem ortalaması t istatistiği {r['mean_trade_t_stat']}."))
    lines.append(_L(lang,
        "Validation checks: " + ", ".join(f"{k}={v}" for k, v in flags.items()) + ". Verdict: "
        + ("the rule passes these simple checks, which is still only weak evidence." if validated else
           "NOT validated: at least one check failed (small samples and no significance test make any positive result unreliable)."),
        "Doğrulama kontrolleri: " + ", ".join(f"{k}={v}" for k, v in flags.items()) + ". Karar: "
        + ("kural bu basit kontrolleri geçiyor, bu yine de yalnızca zayıf bir kanıttır." if validated else
           "DOĞRULANMADI: en az bir kontrol başarısız (az sayıda işlem ve anlamlılık testi olmaması her olumlu sonucu güvenilmez kılar).")))
    for nm_en, nm_tr, r in (("In-sample", "Örneklem içi", ins), ("Out-of-sample", "Örneklem dışı", oos)):
        if r and r["trades"]:
            lines.append(_L(lang, f"{nm_en} trades (signal day, RSI on the signal day, entry, exit, net return after costs): "
                            + "; ".join(f"{x['signal_date']}, RSI {x['signal_rsi']}, {x['entry_date']} -> {x['exit_date']}, {x['net_pct']}%" for x in r["trades"]) + ".",
                            f"{nm_tr} işlemler (sinyal günü, sinyal günü RSI, giriş, çıkış, maliyet sonrası getiri): "
                            + "; ".join(f"{x['signal_date']}, RSI {x['signal_rsi']}, {x['entry_date']} -> {x['exit_date']}, %{x['net_pct']}" for x in r["trades"]) + "."))
    if ins and oos and ins["n_trades"] and oos["n_trades"]:
        ex_i = round(ins["total_net_return_pct_after_costs"] - ins["buy_and_hold_return_pct"], 2)
        ex_o = round(oos["total_net_return_pct_after_costs"] - oos["buy_and_hold_return_pct"], 2)
        flip = (ex_i > 0) != (ex_o > 0)
        lines.append(_L(lang,
            f"Direction measured two ways: (1) absolute net return {ins['total_net_return_pct_after_costs']}% vs {oos['total_net_return_pct_after_costs']}%; "
            f"(2) rule minus buy-and-hold {ex_i} vs {ex_o} percentage points. "
            + ("The sign of (2) flips: the rule lagged buy-and-hold in the first period and beat it in the second, where buy-and-hold lost; this describes the numbers and is not a causal claim." if flip else "The sign of (2) is the same in both periods."),
            f"Yön iki ölçüyle verildi: (1) mutlak net getiri %{ins['total_net_return_pct_after_costs']} ve %{oos['total_net_return_pct_after_costs']}; "
            f"(2) kural eksi al-tut {ex_i} ve {ex_o} puan. "
            + ("(2)'nin işareti değişiyor: kural ilk dönemde al-tutun gerisinde kaldı, al-tutun zarar ettiği ikinci dönemde onu geçti; bu sayıların betimlemesidir, nedensellik iddiası değildir." if flip else "(2)'nin işareti iki dönemde de aynı.")))
    if ins and oos:
        if not ins["n_trades"] or not oos["n_trades"]:
            lines.append(_L(lang,
                f"Same direction in both periods? Cannot be compared: {'in-sample' if not ins['n_trades'] else 'out-of-sample'} period has no trades (in-sample {ins['n_trades']} trades, out-of-sample {oos['n_trades']} trades).",
                f"İki dönemde aynı yönde mi? Karşılaştırılamıyor: {'örneklem içi' if not ins['n_trades'] else 'örneklem dışı'} dönemde işlem yok (örneklem içi {ins['n_trades']} işlem, örneklem dışı {oos['n_trades']} işlem)."))
        else:
            same = (ins["total_net_return_pct_after_costs"] > 0) == (oos["total_net_return_pct_after_costs"] > 0)
            lines.append(_L(lang,
                f"Same direction in both periods? {'YES' if same else 'NO'}: net return after costs {ins['total_net_return_pct_after_costs']}% vs {oos['total_net_return_pct_after_costs']}% "
                f"(rule: same sign), win rate {ins['win_rate_pct']}% vs {oos['win_rate_pct']}%, trades {ins['n_trades']} vs {oos['n_trades']}; small samples.",
                f"İki dönemde aynı yönde mi? {'EVET' if same else 'HAYIR'}: maliyet sonrası getiri %{ins['total_net_return_pct_after_costs']} ve %{oos['total_net_return_pct_after_costs']} "
                f"(kural: işaret aynı), kazanma oranı %{ins['win_rate_pct']} ve %{oos['win_rate_pct']}, işlem sayısı {ins['n_trades']} ve {oos['n_trades']}; küçük örneklem."))
    return {"ticker": ticker.upper(), "as_of": _d(ANALYSIS_DATE), "rule": lines[0], "in_sample": ins, "out_of_sample": oos,
            "validation_checks": flags, "verdict": "validated_weakly" if validated else "not_validated", "summary_lines": lines,
            "warnings": [_L(lang, "Cost level is an assumption (not from the question). Few trades give very uncertain statistics.",
                            "Maliyet düzeyi varsayımdır (sorudan gelmiyor). Az sayıda işlem istatistikleri çok belirsiz yapar."),
                         _L(lang, "Rule parameters were fixed by the question; no optimisation was done, but only one rule on one stock was tested.",
                            "Kural parametreleri soruyla sabitlendi; optimizasyon yapılmadı, ancak tek hissede tek kural test edildi.")]}


# ---------------------------------------------------------------------------
# 4. trend-following rule (walk-forward style: fixed rule, two periods)
# ---------------------------------------------------------------------------

def _max_dd(eq: pd.Series) -> float:
    return float((eq / eq.cummax() - 1).min())


def _sharpe(r: pd.Series):
    r = r.dropna()
    return None if len(r) < 3 or r.std(ddof=1) == 0 else round(float(r.mean() / r.std(ddof=1) * np.sqrt(252)), 2)


def _trend_period(df: pd.DataFrame, a, b, rsi_enter: float, cost: float) -> dict | None:
    a, b = pd.Timestamp(a), min(pd.Timestamp(b), ANALYSIS_DATE)
    idx = [i for i in range(len(df)) if a <= df.index[i] <= b]
    if len(idx) < 5:
        return None
    lo, hi = idx[0], idx[-1]
    o, c, rsi, mid = df["Open"], df["Close"], df["RSI14"], df["BB_Middle"]
    daily = pd.Series(0.0, index=df.index[lo:hi + 1])
    trades, pos_entry = [], None
    for i in range(lo, hi + 1):
        if pos_entry is not None:
            prev = o.iloc[i] if i == pos_entry else c.iloc[i - 1]
            daily.iloc[i - lo] += float(c.iloc[i] / prev - 1)
            if i == pos_entry:
                daily.iloc[i - lo] -= cost
            if c.iloc[i] < mid.iloc[i] and i + 1 <= hi:        # sell signal at the close, sell at the next open
                x = i + 1
                daily.iloc[x - lo] += float(o.iloc[x] / c.iloc[i] - 1) - cost
                g = float(o.iloc[x] / o.iloc[pos_entry] - 1)
                net = float((1 + g) * (1 - cost) ** 2 - 1)
                trades.append({"entry_date": _d(df.index[pos_entry]), "exit_date": _d(df.index[x]), "net_pct": _pct(net), "open_at_end": False})
                pos_entry = None
                continue
        elif i >= lo + 1 and pd.notna(rsi.iloc[i]) and pd.notna(rsi.iloc[i - 1]) and rsi.iloc[i] > rsi_enter >= rsi.iloc[i - 1] and i + 1 <= hi:
            pos_entry = i + 1                                     # buy at the next open
    if pos_entry is not None:                                      # still open: mark to the last close
        g = float(c.iloc[hi] / o.iloc[pos_entry] - 1)
        net = float((1 + g) * (1 - cost) - 1)
        daily.iloc[hi - lo] -= cost
        trades.append({"entry_date": _d(df.index[pos_entry]), "exit_date": _d(df.index[hi]), "net_pct": _pct(net), "open_at_end": True})
    nets = [x["net_pct"] / 100 for x in trades]
    eq = (1 + daily).cumprod()
    bh_daily = c.iloc[lo:hi + 1].pct_change()
    bh_daily.iloc[0] = float(c.iloc[lo] / o.iloc[lo] - 1)
    bh_eq = (1 + bh_daily).cumprod()
    total = float(eq.iloc[-1] - 1)
    best = max(nets) if nets else None
    without_best = None
    if nets and len(nets) > 1:
        rest = list(nets)
        rest.remove(best)
        without_best = float(np.prod([1 + x for x in rest]) - 1)
    elif nets:
        without_best = 0.0
    top3 = sorted(trades, key=lambda x: x["net_pct"], reverse=True)[:3]
    return {"period": f"{_d(df.index[lo])} to {_d(df.index[hi])}", "n_trades": len(trades),
            "win_rate_pct": None if not nets else round(float((np.array(nets) > 0).mean()) * 100, 1),
            "total_net_return_pct_after_costs": _pct(total), "sharpe_annualised": _sharpe(daily),
            "max_drawdown_pct": _pct(_max_dd(eq)), "time_in_market_pct": round(float((daily != 0).mean()) * 100, 1),
            "buy_and_hold_return_pct": _pct(bh_eq.iloc[-1] - 1), "buy_and_hold_sharpe": _sharpe(bh_daily),
            "buy_and_hold_max_drawdown_pct": _pct(_max_dd(bh_eq)),
            "best_trade_pct": None if best is None else _pct(best),
            "total_return_without_best_trade_pct": None if without_best is None else _pct(without_best),
            "top_trades": top3, "trades": trades[:20]}


def backtest_trend_study(ticker: str, in_sample_start: str = "2024-01-01", in_sample_end: str = "2025-12-31",
                         out_sample_start: str = "2026-01-01", out_sample_end: str = "2026-09-10",
                         rsi_enter: float = 50.0, cost_pct_per_side: float = 0.1, lang: str = "en") -> dict:
    df = _with_indicators(ticker)
    cost = cost_pct_per_side / 100
    ins = _trend_period(df, in_sample_start, in_sample_end, rsi_enter, cost)
    oos = _trend_period(df, out_sample_start, out_sample_end, rsi_enter, cost)
    one_move, share = None, None
    if oos and oos["best_trade_pct"] is not None and (oos["total_net_return_pct_after_costs"] or 0) > 0:
        share = float(np.log1p(oos["best_trade_pct"] / 100) / np.log1p(oos["total_net_return_pct_after_costs"] / 100))
        one_move = bool(share > 0.5)
    lines = [_L(lang,
        f"Rule (parameters fixed, not re-fitted on the out-of-sample period): buy at the next open after RSI(14) crosses above {rsi_enter}; sell at the next open after the close falls below the 20-day middle Bollinger band (SMA20); "
        f"long only, one position at a time; cost {cost_pct_per_side}% per side (assumed); Sharpe = mean/std of daily returns x sqrt(252), risk-free rate 0.",
        f"Kural (parametreler sabit, örneklem dışı dönemde yeniden uyarlanmadı): RSI(14) {rsi_enter}'in üzerine çıkınca ertesi gün açılışta al; kapanış 20 günlük orta Bollinger bandının (SMA20) altına inince ertesi gün açılışta sat; "
        f"yalnızca uzun, tek pozisyon; maliyet taraf başına %{cost_pct_per_side} (varsayım); Sharpe = günlük getirilerin ortalaması/standart sapması x karekök(252), risksiz faiz 0.")]
    for nm_en, nm_tr, r in (("In-sample", "Örneklem içi", ins), ("Out-of-sample", "Örneklem dışı", oos)):
        if r is None:
            lines.append(_L(lang, f"{nm_en}: no data.", f"{nm_tr}: veri yok."))
            continue
        lines.append(_L(lang,
            f"{nm_en} {r['period']}: {r['n_trades']} trades, win rate {r['win_rate_pct']}%, total return after costs {r['total_net_return_pct_after_costs']}%, Sharpe {r['sharpe_annualised']}, "
            f"max drawdown {r['max_drawdown_pct']}%, time in market {r['time_in_market_pct']}%; buy-and-hold: return {r['buy_and_hold_return_pct']}%, Sharpe {r['buy_and_hold_sharpe']}, max drawdown {r['buy_and_hold_max_drawdown_pct']}%.",
            f"{nm_tr} {r['period']}: {r['n_trades']} işlem, kazanma oranı %{r['win_rate_pct']}, maliyet sonrası toplam getiri %{r['total_net_return_pct_after_costs']}, Sharpe {r['sharpe_annualised']}, "
            f"maksimum düşüş %{r['max_drawdown_pct']}, piyasada kalma süresi %{r['time_in_market_pct']}; al-tut: getiri %{r['buy_and_hold_return_pct']}, Sharpe {r['buy_and_hold_sharpe']}, maksimum düşüş %{r['buy_and_hold_max_drawdown_pct']}."))
    if oos and oos["top_trades"]:
        lines.append(_L(lang,
            "Largest out-of-sample trades: " + "; ".join(f"{x['entry_date']} to {x['exit_date']} {x['net_pct']}%" + (" (still open at the end)" if x["open_at_end"] else "") for x in oos["top_trades"])
            + f". Out-of-sample return without the best trade: {oos['total_return_without_best_trade_pct']}% (with it: {oos['total_net_return_pct_after_costs']}%).",
            "Örneklem dışındaki en büyük işlemler: " + "; ".join(f"{x['entry_date']} - {x['exit_date']} %{x['net_pct']}" + (" (dönem sonunda hâlâ açık)" if x["open_at_end"] else "") for x in oos["top_trades"])
            + f". En iyi işlem olmadan örneklem dışı getiri: %{oos['total_return_without_best_trade_pct']} (onunla birlikte: %{oos['total_net_return_pct_after_costs']})."))
        lines.append(_L(lang,
            (f"Dependence on a single move: {'YES' if one_move else 'no'}, the best trade alone accounts for {round(share * 100)}% of the out-of-sample (log) return"
             + (", so the result rests mainly on one move." if one_move else ", below half.")) if share is not None
            else "Dependence on a single move: cannot be judged (no positive out-of-sample return).",
            (f"Tek harekete bağımlılık: {'EVET' if one_move else 'hayır'}, en iyi işlem tek başına örneklem dışı (log) getirinin %{round(share * 100)}'ini oluşturuyor"
             + ("; sonuç ağırlıklı olarak tek harekete dayanıyor." if one_move else "; yarının altında.")) if share is not None
            else "Tek harekete bağımlılık: değerlendirilemiyor (örneklem dışı getiri pozitif değil)."))
    return {"ticker": ticker.upper(), "as_of": _d(ANALYSIS_DATE), "rule": lines[0], "in_sample": ins, "out_of_sample": oos,
            "depends_on_single_trade": one_move, "summary_lines": lines,
            "warnings": [_L(lang, "Cost level is an assumption. 'Walk-forward' here means one fixed rule built on the first period and tested unchanged on the second; no re-fitting.",
                            "Maliyet düzeyi varsayımdır. 'Walk-forward' burada, ilk dönemde kurulan tek sabit kuralın ikinci dönemde değiştirilmeden test edilmesidir; yeniden uyarlama yok."),
                         _L(lang, "Few trades give very uncertain Sharpe ratios and win rates. Past results are not a forecast.",
                            "Az sayıda işlem Sharpe oranlarını ve kazanma oranlarını çok belirsiz yapar. Geçmiş sonuçlar tahmin değildir.")]}
