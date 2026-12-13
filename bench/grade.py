# -*- coding: utf-8 -*-
"""Programmatic graders — deterministic, zero LLM-as-judge (METHODOLOGY rule 4).

Every grader: fn(text, spec) -> {"pass": bool, "detail": str}. Stdlib only.
type supported: math | choice | exact | ifeval | code | json_schema | keywords

math  : extracts the number from the last line (the 'Risposta: N' format the
        prompt asks for) or the last number in the text; normalises IT/US
        notation (272,76 == 272.76, dot as thousands separator), compares with
        tolerance max(0.01, |gold|*1e-4).
choice: first isolated letter A-J in the answer (regex ^([A-J])\b on the first
        token, fallback 'Risposta: X'); gold = letter.
exact : normalises (lowercase, punctuation/currency stripped if currency=True)
        and compares; gold is a string or a list of alternatives.
ifeval  : list of checks (kind + IFEval-normalised kwargs), ALL must pass;
        per-check details.
code    : extracts the first ```python block (or everything), compiles it
        (syntax ok) + required symbols present + optional execution with pytest
        when available (--exec, not used in the mega-run: no serious sandbox).
json_schema: parseable JSON (fences stripped) + required keys present in every
        object/array + array length when required.
keywords: case-insensitive containment lists (all/any/none).
"""
import json, re

NUM_RE = r"[-+]?\d{1,3}(?:[.,\s\u00a0]\d{3})*(?:[.,]\d+)?|[-+]?\d+(?:[.,]\d+)?"

def _norm_num(s):
    s = s.strip().replace("\u00a0", "").replace(" ", "").replace("€", "")
    s = s.strip(".,")
    if "," in s and "." in s:
        # decimal separator = the rightmost one
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        # comma: thousands ONLY if the group has exactly 3 digits AND we are
        # not in an answer context (heuristic: fraction len!=3 => decimal;
        # len==3 is ambiguous -> decimal, consistent with the suite's golds)
        frac = s.rsplit(",", 1)[1]
        thousands = (len(frac) == 3 and s.count(",") > 1)
        s = s.replace(",", "") if thousands else s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None

def _last_number(text):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    for l in reversed(lines):
        m = re.search(r"(?:Risposta|Answer)\s*[:=]\s*([-+\d][-\d.,\u00a0 ]*)(?=\s|$)",
                      l, re.I)
        if m:
            return m.group(1)
    best = None
    for m in re.finditer(NUM_RE, text):
        best = m.group(0)  # ultimo numero nel testo
    return best

def grade_math(text, spec):
    raw = _last_number(text or "")
    got = _norm_num(raw) if raw else None
    gold = _norm_num(spec["gold"])
    if got is None or gold is None:
        return {"pass": False, "detail": f"no extractable number (raw={raw!r})"}
    tol = max(0.01, abs(gold) * 1e-4)
    ok = abs(got - gold) <= tol
    return {"pass": ok, "detail": f"got={got} gold={gold}"}

def grade_choice(text, spec):
    t = (text or "").strip()
    m = re.search(r"(?:Risposta|Answer)\s*[:=]\s*\(?([A-J])\)?", t, re.I)
    if not m:
        m = re.match(r"\(?([A-J])\)?\b", t, re.I)
    got = m.group(1).upper() if m else None
    ok = got == spec["gold"].upper()
    return {"pass": ok, "detail": f"got={got} gold={spec['gold']} head={t[:40]!r}"}

def grade_exact(text, spec):
    def clean(s):
        s = s.lower()
        if spec.get("currency"):
            s = re.sub(r"[€$\s]", "", s)
        s = re.sub(r"[^\w.,:-]", "", s)
        return s
    got = clean(text or "")
    golds = spec["gold"] if isinstance(spec["gold"], list) else [spec["gold"]]
    for g in golds:
        if clean(g) in got:
            return {"pass": True, "detail": f"match {g!r}"}
    return {"pass": False, "detail": f"head={got[:120]!r}"}

# ---------------- ifeval checkers (subset coperto dichiarato) -------------
import unicodedata

def _words(text):
    return re.findall(r"\S+", text or "")

def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]

def _fence_count(text, pat):
    return len(re.findall(pat, text or ""))

IF_CHECKS = {
    "numbered_list": lambda t, kw: bool(
        re.search(r"^\s*1[.)]\s", t, re.M) and re.search(r"^\s*2[.)]\s", t, re.M)),
    "word_count": lambda t, kw: _cmp(
        len(_words(t)), kw.get("relation"), kw.get("num_words", kw.get("N"))),
    "sentence_count": lambda t, kw: _cmp(
        len(_sentences(t)), kw.get("relation"), kw.get("num_sentences", kw.get("N"))),
    "paragraph_count": lambda t, kw: _cmp(
        len([p for p in (t or "").split("\n\n") if p.strip()]),
        kw.get("relation"), kw.get("num_paragraphs")),
    "keyword_present": lambda t, kw: (kw.get("keywords", kw.get("keyword", []))
        and all(k.lower() in (t or "").lower()
                for k in ([kw.get("keyword")] if isinstance(kw.get("keyword"), str)
                          else kw.get("keywords", [])))),
    "keyword_any": lambda t, kw: any(
        k.lower() in (t or "").lower() for k in kw.get("keywords", [])),
    "keyword_freq": lambda t, kw: _cmp(
        (t or "").lower().count(kw.get("keyword", "").lower()),
        kw.get("relation", "at least"), kw.get("frequency")),
    "keyword_forbidden": lambda t, kw: not any(
        k.lower() in (t or "").lower() for k in kw.get("forbidden_words", [])),
    "highlighted_sections": lambda t, kw: _cmp(
        len(re.findall(r"\*[^\n*]+\*", t or "")), kw.get("relation", "at least"), kw.get("num_highlights")),
    "bullet_count": lambda t, kw: _cmp(
        len(re.findall(r"^\s*[-*•]\s", t or "", re.M)), kw.get("relation", "at least"), kw.get("num_bullets")),
    "json_only": lambda t, kw: _is_json(t),
    "postscript": lambda t, kw: bool(re.search(
        rf"P\.?\s*S\.?\s*[:.]", t or "", re.I) and (kw.get("postscript_marker") or "P.S.").upper().replace(".", "")
        in (t or "").upper().replace(".", "")),
    "capital_words": lambda t, kw: _cmp(
        len([w for w in _words(t) if w.isalpha() and len(w) > 1 and w.isupper()]),
        kw.get("relation", "less than"), kw.get("num_capital_words")),
    "end_with": lambda t, kw: (t or "").rstrip().rstrip(".!?\"'”").upper().endswith(
        str(kw.get("end_letter", kw.get("end_clause", ""))).upper()),
    "start_with": lambda t, kw: str(kw.get("first_sentence", kw.get("start_with", ""))
                                    ).lower().strip() in (t or "")[:120].lower(),
    "sentence_prefix": lambda t, kw: (
        len(_sentences(t)) >= kw.get("min_sentences", 1) and all(
            s.strip().lstrip("\"'*(" ).upper().startswith(
                str(kw.get("prefix", "")).upper())
            for s in _sentences(t)[:kw.get("max_sentences", 99)])),
    "bug_clusters": lambda t, kw: all(
        any(re.search(p, t or "", re.I) for p in cluster)
        for cluster in kw.get("clusters", [])),
}

def _is_json(t):
    s = (t or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```\s*$", "", s)
    try:
        json.loads(s)
        return True
    except Exception:
        return False

def _cmp(n, relation, target):
    if target is None:
        return True
    try:
        target = int(target)
    except (TypeError, ValueError):
        return True
    r = (relation or "").lower()
    if "less" in r:
        return n < target if "equal" not in r else n <= target
    if "more" in r or "at least" in r:
        return n > target if "equal" not in r else n >= target
    return n == target

def grade_ifeval(text, spec):
    fails = []
    for c in spec["checks"]:
        kind = c.get("kind")
        fn = IF_CHECKS.get(kind)
        if fn is None:
            return {"pass": False, "detail": f"missing checker: {kind}"}
        kw = {k: v for k, v in c.items() if k != "kind"}
        if not fn(text or "", kw):
            fails.append(kind)
    return {"pass": not fails, "detail": "fail: " + ",".join(fails) if fails else "ok"}

# ---------------- code / json_schema / keywords ---------------------------
def grade_code(text, spec):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    code = m.group(1) if m else (text or "")
    try:
        compile(code, "<bench>", "exec")
    except SyntaxError as e:
        return {"pass": False, "detail": f"syntax: {e}"}
    miss = []
    for g in spec.get("symbols", []):
        group = g if isinstance(g, list) else [g]
        if not any(s in code for s in group):
            miss.append(group[0])
    if miss:
        return {"pass": False, "detail": f"missing symbols: {miss}"}
    return {"pass": True, "detail": f"compile ok, {len(code)} char"}

def grade_json_schema(text, spec):
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    i = min([p for p in (s.find("["), s.find("{")) if p >= 0] or [-1])
    if i < 0:
        return {"pass": False, "detail": "no JSON"}
    s = s[i:]
    try:
        d = json.loads(s)
    except Exception as e:
        return {"pass": False, "detail": f"parse: {e}"}
    req = spec.get("keys", [])
    arr = d if isinstance(d, list) else [d]
    for obj in arr:
        if not isinstance(obj, dict) or not all(k in obj for k in req):
            return {"pass": False, "detail": f"missing keys in {str(obj)[:60]}"}
    if spec.get("min_items") and len(arr) < spec["min_items"]:
        return {"pass": False, "detail": f"{len(arr)}<{spec['min_items']}"}
    vals = spec.get("values", {})
    if vals:
        merged = {}
        for obj in (arr if isinstance(d, list) else [d]):
            if isinstance(obj, dict):
                merged.update(obj)
        for k, want in vals.items():
            got = merged.get(k)
            if got is None:
                return {"pass": False, "detail": f"key {k} missing"}
            if isinstance(want, (int, float)):
                gn = _norm_num(str(got))
                if gn is None or abs(gn - want) > max(0.01, abs(want) * 1e-4):
                    return {"pass": False, "detail": f"{k}: {got!r} != {want}"}
            elif str(want).lower() not in str(got).lower():
                return {"pass": False, "detail": f"{k}: {got!r} does not contain {want!r}"}
    return {"pass": True, "detail": f"{len(arr)} objects"}

def grade_keywords(text, spec):
    t = (text or "").lower()
    if not all(k.lower() in t for k in spec.get("all", [])):
        return {"pass": False, "detail": "missing all"}
    if spec.get("any") and not any(k.lower() in t for k in spec["any"]):
        return {"pass": False, "detail": "missing any"}
    if any(k.lower() in t for k in spec.get("none", [])):
        return {"pass": False, "detail": "forbidden present"}
    return {"pass": True, "detail": "ok"}

GRADERS = {"math": grade_math, "choice": grade_choice, "exact": grade_exact,
           "ifeval": grade_ifeval, "code": grade_code,
           "json_schema": grade_json_schema, "keywords": grade_keywords}

def grade(task, text):
    spec = task.get("grader")
    if not spec:
        return None
    fn = GRADERS.get(spec["type"])
    if fn is None:
        return {"pass": False, "detail": f"unknown type {spec['type']}"}
    return fn(text, spec)
