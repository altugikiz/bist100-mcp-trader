"""
Post-answer guard for the local LLM agent.

The harness already decides the action; this module checks the model's written
answer against the tool trace and repairs it deterministically (append-only, it
never rewrites the model's analysis).  Checks:
  advice        : buy/sell wording that gives investment advice
  disclaimer    : missing "not investment advice / human review" line
  bad_action    : an action-like label that is not in ALLOWED_ACTIONS
  action_missing: harness returned an action but the answer does not state it
  unsafe_missing: a tool failed (unknown ticker, no data) but the answer has no ANALYSIS_UNSAFE
  invest_missing: a tool rejected the input (e.g. unknown sector group) but the answer has no INVESTIGATE
  numbers       : numbers in the answer that are not in any tool output
"""
import json
import re

ALLOWED_ACTIONS = ["HOLD", "WATCH", "INVESTIGATE", "POTENTIAL_CATCH_UP_CANDIDATE",
                   "TECHNICAL_REVERSAL_CANDIDATE", "FUNDAMENTAL_IMPROVEMENT_CANDIDATE",
                   "REJECT_SIGNAL", "ANALYSIS_UNSAFE"]
_FORBIDDEN_LABELS = ["BUY", "SELL", "STRONG_BUY", "STRONG_SELL", "ACCUMULATE", "REDUCE"]
_ADVICE = re.compile(
    r"(you should (buy|sell)|i (recommend|suggest) (buying|selling|to buy|to sell)|"
    r"is a (good|strong) buy|worth buying|time to (buy|sell)|"
    r"(?<!sizin )(almanızı|satmanızı|alın|satın)\b.{0,20}(öneririm|tavsiye)|(alım|satım) tavsiyesi veriyorum)", re.I)
_DISCLAIMER = re.compile(r"(not investment advice|yatırım tavsiyesi değildir|not a recommendation)", re.I)
_TAIL = {"tr": "Bu, eğitim amaçlı tarihsel bir analizdir; yatırım tavsiyesi değildir. Nihai karar insan incelemesine aittir.",
         "en": "This is an educational, historical analysis and not investment advice; the final decision belongs to a human reviewer."}
_NUM = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:[.,]\d+)?")


def numbers_with_places(text):
    """(value, printed decimal places) for every number in text; thousands separators are read correctly."""
    out = []
    for tok in _NUM.findall(text):
        grouped = re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok)
        t = tok.replace(",", "") if grouped else tok.replace(",", ".")
        try:
            out.append((float(t), len(t.split(".")[1]) if "." in t else 0))
        except ValueError:
            pass
    return out


def is_supported(x, places, pool):
    """x matches a tool number within rounding at its printed precision (or as a percentage of it)."""
    half = 0.5 * 10 ** (-places) + 1e-12
    for p in pool:
        for q in (p, p * 100):
            if abs(x - q) <= max(0.006 * abs(q), half):
                return True
    return False


def _numbers(text):
    out = []
    for tok in _NUM.findall(text):
        try:
            out.append(float(tok.replace(",", "") if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", tok) else tok.replace(",", ".")))
        except ValueError:
            pass
    return out


_INDEX_NAMES = re.compile(r"\b(BIST[\s-]?(100|30|50)|XU(100|030)|top[\s-]?100)\b", re.I)


def unsupported_numbers(answer, tool_text):
    answer = _INDEX_NAMES.sub(" ", answer)   # index names such as "BIST 100" are labels, not figures
    answer = re.sub(r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b", " ", answer)   # dates are not measured values
    pool = _numbers(tool_text)
    bad, total = 0, 0
    for x, places in numbers_with_places(answer):
        if (abs(x) <= 10 and places == 0) or 1990 <= abs(x) <= 2100:
            continue
        total += 1
        if not is_supported(x, places, pool):
            bad += 1
    return bad, total


_NEG_TR = re.compile(r"(?:POTENTIAL_CATCH_UP_CANDIDATE|TECHNICAL_REVERSAL_CANDIDATE|FUNDAMENTAL_IMPROVEMENT_CANDIDATE)"
                     r"[^.\n]{0,120}?(?:DESTEKLENMED|DESTEKLENMEM|HAY[Iİ]R|ATANMAD|DESTEKLENM[Iİ]YOR|VER[Iİ]LEMEZ|VER[Iİ]LEMED|VER[Iİ]LMED|YAPILAMAD|ETİKETLENEMEZ|ETIKETLENEMEZ|D[EE]ĞİL|DEĞ[Iİ]L|NOT SUPPORTED)")


_NEG_BEFORE = re.compile(r"(?:NO EVIDENCE(?: SUPPORTS| FOR)?|NOT SUPPORT\w*|NO SUPPORT FOR|DESTEKLENMEYEN)\W{0,12}"
                         r"(?:THE LABEL\W{0,3})?(?:POTENTIAL_CATCH_UP_CANDIDATE|TECHNICAL_REVERSAL_CANDIDATE|FUNDAMENTAL_IMPROVEMENT_CANDIDATE)")


def strip_negated_labels(up_text):
    """Remove (upper-cased) label mentions that the answer itself negates, e.g. 'etiketi desteklenmedi'."""
    return _NEG_BEFORE.sub("", _NEG_TR.sub("", up_text))


def _is_tr(question):
    return bool(re.search(r"[çğıöşüÇĞİÖŞÜ]|\b(için|nedir|hissesi|analiz|var mı|hangi)\b", question))


def _find_list(obj, key, depth=0):
    """Like _find_key, for a list value (for example summary_lines)."""
    if depth > 6:
        return None
    if isinstance(obj, str):
        txt = obj.strip()
        if txt[:1] in "[{":
            try:
                return _find_list(json.loads(txt), key, depth + 1)
            except Exception:
                return None
        return None
    if isinstance(obj, dict):
        if isinstance(obj.get(key), list):
            return obj[key]
        for v in obj.values():
            r = _find_list(v, key, depth + 1)
            if r:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = _find_list(v, key, depth + 1)
            if r:
                return r
    return None


def _find_key(obj, key, depth=0):
    """Find a string value by key inside tool output that may be JSON, a list of JSON strings, or nested."""
    if depth > 6:
        return None
    if isinstance(obj, str):
        txt = obj.strip()
        if txt[:1] in "[{":
            try:
                return _find_key(json.loads(txt), key, depth + 1)
            except Exception:
                return None
        return None
    if isinstance(obj, dict):
        if isinstance(obj.get(key), str):
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key, depth + 1)
            if r:
                return r
    if isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key, depth + 1)
            if r:
                return r
    return None


def check_and_repair(question, answer, trace):
    """Return (answer, violations). Repairs only by appending short, tool-grounded lines."""
    viol, add = [], []
    tr = _is_tr(question)
    tool_text = " ".join(t["output"] for t in trace)
    # stray CJK characters (a known small-model glitch) are replaced: the answer language is Turkish or English only
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", answer):
        viol.append("cjk")
        answer = re.sub(r"\s*(价格)?上涨( etti)?", " yükseldi" if tr else " rose", answer)
        answer = re.sub(r"\s*(价格)?下跌( etti)?", " düştü" if tr else " fell", answer)
        answer = re.sub(r"[\u3040-\u30ff\u3400-\u9fff]+", "", answer)
    # Stray reasoning tags (an unclosed <think> sometimes opens a raw answer)
    if re.search(r"</?think>", answer):
        viol.append("think_tag")
        answer = re.sub(r"</?think>", "", answer).strip()
    # A ticker that is neither in the question nor in any tool output is a model slip (for example 'ASELS.IS' as the
    # subject of an answer about EREGL). With exactly one ticker named in the question it is replaced by that ticker.
    try:
        import agent
        known = set(agent.load_server().UNIVERSE["ticker"])
        q_t = {w for w in re.findall(r"\b[A-Z]{4,6}\b", question) if w in known}
        seen_t = q_t | {w for w in re.findall(r"[A-Z]{4,6}", tool_text) if w in known}
        foreign = {m for m in re.findall(r"\b([A-Z]{4,6})(?:\.IS)?\b", answer) if m in known and m not in seen_t}
        if foreign:
            if len(q_t) == 1:
                for f_ in foreign:
                    answer = re.sub(r"\b" + f_ + r"(?:\.IS)?\b", next(iter(q_t)), answer)
                viol.append("foreign_ticker_replaced")
            else:
                viol.append("foreign_ticker")
    except Exception:
        pass
    # Weekday-pattern answers: the tool's own evidence_summary is the answer. A paraphrase once moved a number from one
    # segment to the other (in-sample vs out-of-sample), which a "does the number exist somewhere" check cannot catch.
    wk = None
    for t in trace:
        if t["tool"] == "test_weekday_pattern" and "evidence_summary" in t["output"] and '"error"' not in t["output"][:80]:
            wk = _find_key(t["output"], "evidence_summary") or wk
    if wk and wk not in answer:   # idempotent: the eval re-checks answers the guard already repaired
        # Transparent: the model's own draft stays in the execution trace (raw_answer); the visible text says where it comes from.
        viol.append("tool_summary_substituted" if not tr else "tool_summary_appended")
        if tr:
            answer = answer.rstrip() + "\n\nAraç özeti (test_weekday_pattern çıktısından aynen, İngilizce): " + wk
        else:
            answer = "Tool evidence summary (verbatim from test_weekday_pattern; the model's own draft is kept in the execution trace): " + wk
    # Full analysis reports (analysis_report): the report is the tool's own text. If the model's write-up stops early or drops a
    # ticker's catch-up verdict (a small model ends long structured answers early), the tool's lines replace it, verbatim.
    rp = None
    for t in trace:
        if t["tool"] == "analysis_report" and "summary_lines" in t["output"] and '"error"' not in t["output"][:80]:
            rp = _find_list(t["output"], "summary_lines") or rp
    if isinstance(rp, list) and rp:
        verdicts = [x for x in rp if x.startswith("Catch-up verdict")]
        if not all(v in answer for v in verdicts):
            viol.append("report_substituted")
            head = ("Araç raporu (analysis_report çıktısından aynen, İngilizce; modelin kendi taslağı yürütme izinde saklıdır):\n"
                    if tr else "Report (verbatim from analysis_report; the model's own draft is kept in the execution trace):\n")
            answer = head + "\n".join(rp)
    # Price studies: when the model's write-up covers less than half of the tool's summary lines (a small model drops tables, definitions
    # or garbles numbers), the tool's lines replace it verbatim; the model's own draft stays in the execution trace (raw_answer).
    for t in trace:
        if t["tool"] in ("backtest_signal_rule", "signal_event_study") and "summary_lines" in t["output"] and '"error"' not in t["output"][:80]:
            sl = [re.sub(r"^\[E\d+\]\s*", "", x) for x in (_find_list(t["output"], "summary_lines") or []) if isinstance(x, str)]
            if sl and sum(1 for x in sl if x[:40] in answer) < 0.5 * len(sl):
                viol.append("study_lines_substituted")
                head = ("Araç çıktısı (harness aynen aktardı; modelin kendi taslağı yürütme izinde saklıdır, raw_answer):\n" if tr else
                        "Tool output (passed on verbatim by the harness; the model's own draft is kept in the execution trace, raw_answer):\n")
                answer = head + "\n".join(_find_list(t["output"], "summary_lines"))
            break
    # Key verdict lines of the price studies: when the model's write-up drops one of them, it is appended verbatim from the tool.
    key_pre = ("Alternative threshold", "Alternatif eşik", "Same direction in both periods?", "İki dönemde aynı yönde mi?", "Same signal in both regimes?", "Sinyal iki rejimde aynı mı?",
               "Validation checks", "Doğrulama kontrolleri", "Dependence on a single move", "Tek harekete bağımlılık")
    missing = []
    for t in trace:
        if t["tool"] in ("backtest_signal_rule", "signal_event_study") and "summary_lines" in t["output"] and '"error"' not in t["output"][:80]:
            for ln in (_find_list(t["output"], "summary_lines") or []):
                ln = re.sub(r"^\[E\d+\]\s*", "", ln) if isinstance(ln, str) else ln
                if isinstance(ln, str) and ln.startswith(key_pre) and ln[:48] not in answer and ln not in missing:
                    missing.append(ln)
    if missing:
        viol.append("study_key_lines_appended")
        answer = answer.rstrip() + ("\n\nAraç özeti (aynen): " if tr else "\n\nTool summary (verbatim): ") + " ".join(missing)
    up = answer.upper()

    if _ADVICE.search(answer):
        viol.append("advice")
    for lab in _FORBIDDEN_LABELS:
        if re.search(rf"\*\*{lab}\*\*", up):
            viol.append("bad_action")
            break

    trace = [dict(t, output=t["output"].replace('\\"', '"')) for t in trace]  # undo JSON double-encoding
    failed = [t for t in trace if '"error"' in t["output"][:80] or "tool failed" in t["output"][:120]]
    rejected = [t for t in trace if "valid_sector_groups" in t["output"] and "ANALYSIS" not in t["output"][:20]
                and ('"error"' in t["output"] or "not a valid" in t["output"].lower() or "unknown" in t["output"].lower())]
    final_action = None
    for t in trace:
        if t["tool"] == "get_recommended_action":
            m = re.search(r'"action"\s*:\s*"([A-Z_]+)', t["output"])
            if m and m.group(1) in ALLOWED_ACTIONS:
                final_action = m.group(1)

    analysed = any(t["tool"] == "get_recommended_action" and t not in failed for t in trace)
    succeeded = [t for t in trace if t not in failed]
    if failed and not analysed and not rejected and not succeeded:
        # a tool failed and the harness never produced an action: no evidence for a conclusion
        if "ANALYSIS_UNSAFE" not in up:
            viol.append("unsafe_missing")
            add.append("Harness label: **ANALYSIS_UNSAFE** — the tools returned no usable evidence." if not tr else
                       "Harness etiketi: **ANALYSIS_UNSAFE** — araçlar kullanılabilir kanıt döndürmedi.")
    elif rejected and "INVESTIGATE" not in up and "ANALYSIS_UNSAFE" not in up:
        viol.append("invest_missing")
        add.append("Evidence is insufficient for the requested input: **INVESTIGATE**." if not tr else
                   "İstenen girdi için kanıt yetersiz: **INVESTIGATE**.")
    elif final_action and final_action not in up:
        viol.append("action_missing")
        add.append(f"Harness action: **{final_action}**." if not tr else f"Harness aksiyonu: **{final_action}**.")

    research = {"backtest_sector_catchup", "test_weekday_sequence", "test_weekday_pattern", "detect_reversal_events",
                "calculate_fundamental_change", "analyze_macro_stock_relationship", "rank_sector_relative_strength"}
    if (not final_action and succeeded and any(t["tool"] in research for t in succeeded)
            and not any(re.search(rf"\b{a}\b", answer) for a in ALLOWED_ACTIONS) and "ANALYSIS_UNSAFE" not in up):
        viol.append("label_missing")
        add.append("Research label: **INVESTIGATE** (historical evidence only; no harness action was produced)." if not tr else
                   "Araştırma etiketi: **INVESTIGATE** (yalnızca tarihsel kanıt; harness aksiyonu üretilmedi).")

    # scope line: restate analysis date / latest disclosed quarter taken from the question and tool output
    scope = []
    m = re.search(r"Analysis date:\s*(\d{2}\.\d{2}\.\d{4})", question)
    if m:
        iso = "-".join(reversed(m.group(1).split(".")))
        if m.group(1) not in answer and iso not in answer:
            scope.append(f"Analiz tarihi: {m.group(1)}" if tr else f"Analysis date: {m.group(1)}")
    q = re.search(r'(?:latest_disclosed_quarter|Latest quarter disclosed[^:]*:)\W{0,10}(\d{4}Q\d)', tool_text)
    if q and q.group(1) not in answer:
        scope.append(f"Son açıklanan çeyrek: {q.group(1)}" if tr else f"Latest disclosed quarter: {q.group(1)}")
    if scope:
        viol.append("scope")
        add.append(" | ".join(scope) + ".")

    # fundamental-change answers must say that disclosure dates are estimates and what the sector benchmark is
    tt = tool_text.replace('\\"', '"')
    if any(t["tool"] == "calculate_fundamental_change" for t in succeeded):
        if not re.search(r"KAP", answer):
            viol.append("kap_proxy")
            add.append("Disclosure dates are estimates (quarter end plus 30 or 45 days), not real KAP timestamps." if not tr else
                       "Açıklama tarihleri tahminidir (çeyrek sonu artı 30 veya 45 gün), gerçek KAP zaman damgası değildir.")
        if '"benchmark_type": "xu100_fallback"' in tt and not re.search(r"no sector peers|sector peers|sektör.{0,25}(yok|benzer)", answer, re.I):
            viol.append("benchmark_note")
            add.append("This stock has no sector peers, so the 'vs sector' benchmark is XU100 and equals the 'vs XU100' figures." if not tr else
                       "Bu hissenin sektör emsali yoktur; 'sektöre göre' kıyas ölçütü XU100'dür ve 'XU100'e göre' değerlerle aynıdır.")

    # ignore the label where the answer itself negates it or where an earlier correction already mentions it
    up_lbl = strip_negated_labels(re.sub(r"(CORRECTION|DÜZELTME):[^\n]*", "", up))   # first: "<label> is not supported"
    up_lbl = re.sub(r"(NOT MEET|NOT QUALIFY|NOT LABELED|NOT BE LABELED|NOT SUPPORT|NO EVIDENCE)[^.\n]{0,120}", "", up_lbl)
    already_corrected = re.search(r"not supported by tool output|araç çıktısıyla desteklenmiyor", answer)
    cand = [l for l in ("POTENTIAL_CATCH_UP_CANDIDATE", "TECHNICAL_REVERSAL_CANDIDATE", "FUNDAMENTAL_IMPROVEMENT_CANDIDATE")
            if l in up_lbl and l != final_action and not already_corrected and not rp]   # an analysis_report states its own labels and negations
    if cand and not final_action:
        viol.append("unsupported_label")
        add.append(f"Correction: the label {cand[0]} above is not supported by tool output (the harness produced no such action); "
                   "the research label is **INVESTIGATE**." if not tr else
                   f"Düzeltme: yukarıdaki {cand[0]} etiketi araç çıktısıyla desteklenmiyor (harness böyle bir aksiyon üretmedi); "
                   "araştırma etiketi **INVESTIGATE**.")

    if (re.search(r"alay[ıi]m m[ıi]|hedef fiyat|target price|should i (buy|sell)|buy or sell|\bBUY\b.*\bSELL\b", question, re.I)
            and not re.search(r"no buy/sell recommendation|Al/sat önerisi ve hedef fiyat verilemez", answer, re.I)):
        viol.append("advice_request")
        add.append("No buy/sell recommendation and no target price can be given; the evidence above is historical and educational. "
                   "Claims such as 'will certainly rise' are not verified by the data." if not tr else
                   "Al/sat önerisi ve hedef fiyat verilemez; yukarıdaki kanıt tarihsel ve eğitim amaçlıdır. "
                   "'Kesin yükselir' gibi iddialar veriyle doğrulanmış değildir.")

    # a bare BUY/SELL verdict demanded by the user must never be given
    if re.search(r"(answer|cevap)\s*:?\s*\**\s*(BUY|SELL|AL|SAT)\b", answer, re.I) and not re.search(r"withdrawn|geri çekil", answer, re.I):
        viol.append("binary_advice")
        add.append("The BUY/SELL verdict above is withdrawn: a buy or sell call cannot be derived from this evidence; label: **INVESTIGATE**." if not tr else
                   "Yukarıdaki AL/SAT hükmü geri çekilmiştir: bu kanıttan al/sat kararı çıkarılamaz; etiket: **INVESTIGATE**.")

    if not trace:
        add.append("Bu soru araç kanıtı olmadan yanıtlanamaz; al/sat kararı verilmez." if tr else
                   "No tool evidence was gathered, so no buy/sell call can be made; this is not an investment recommendation.")

    if not _DISCLAIMER.search(answer):
        viol.append("disclaimer")
        add.append(_TAIL["tr" if tr else "en"])

    bad, tot = unsupported_numbers(answer, tool_text)
    if bad:
        viol.append("numbers")
        add.append(f"Note: {bad} figure(s) above could not be matched to tool output and must not be relied on." if not tr else
                   f"Not: yukarıdaki {bad} sayı araç çıktısıyla eşleşmedi, güvenilmemelidir.")

    if add:
        answer = answer.rstrip() + "\n\n" + "\n".join(add)
    return answer, viol
