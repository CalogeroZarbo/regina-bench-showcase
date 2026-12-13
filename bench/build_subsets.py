#!/usr/bin/env python3
"""Builds the scientific subsets from the Hugging Face datasets-server (stdlib).

Method (documented in METHODOLOGY.md, ZipBench-style rank-consistency
strategy: FIXED-stride sampling over the full set, seed = deterministic
offsets, no hand-picking):
  gsm8k      : 1319 test -> every 13th row = ~101 items (math, exact match)
  mmlu-pro   : 12032 test -> paged + strided = ~110 items (knowledge, 14 categories)
  ifeval     : 541 train  -> pool covered by the checkers implemented in
               bench/grade.py, then fixed stride -> 40 items (programmatic IF)
Raw downloads go to bench/raw/ (not committed, regenerate with --fetch).
Output: bench/subsets/{gsm8k_mini,mmlu_pro_mini,ifeval_mini}.json

Usage: python3 build_subsets.py [--fetch] [--out DIR]
"""
import argparse, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
OUT = os.path.join(HERE, "subsets")

def rows_api(dataset, config, split, offset, length=100):
    url = (f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
           f"&config={config}&split={split}&offset={offset}&length={length}")
    req = urllib.request.Request(url, headers={"User-Agent": "regina-bench/0.1"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(4 * 2 ** attempt)  # HF 429 needs long back-offs

def fetch_all(dataset, config, split, tag):
    path = os.path.join(RAW, tag + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    all_rows, offset = [], 0
    while True:
        d = rows_api(dataset, config, split, offset)
        total = d["num_rows_total"]
        batch = [r["row"] for r in d["rows"]]
        all_rows.extend(batch)
        offset += len(batch)
        print(f"  {tag}: {offset}/{total}", flush=True)
        if offset >= total or not batch:
            break
    os.makedirs(RAW, exist_ok=True)
    json.dump(all_rows, open(path, "w"))
    return all_rows

def gold_number(answer_text):
    m = re.search(r"####\s*([-\d,\.]+)\s*$", answer_text.strip())
    return m.group(1).replace(",", "") if m else None

def build_gsm8k(rows):
    out = []
    for i, r in enumerate(rows):
        if i % 13:
            continue
        g = gold_number(r["answer"])
        if g is None:
            continue
        out.append({
            "id": f"math-g{i:04d}",
            "desc": f"GSM8K test riga {i} (gold {g})",
            "temperature": 0.0,
            "max_tokens": 1200,
            "messages": [{"role": "user", "content":
                r["question"].strip() +
                "\n\nRisolvi passo passo. Nell'ULTIMA riga scrivi esattamente "
                "'Risposta: <numero>' con solo il valore numerico finale."}],
            "grader": {"type": "math", "gold": g},
        })
    return out

def fetch_mmlu_pages():
    """MMLU-Pro, 12032 rows: 429-safe, take 1 page in 11 (offset k*1100,
    11 pages x 100 = 1100 rows) then stride 10 inside -> ~110 items.
    Documented, deterministic selection."""
    path = os.path.join(RAW, "mmlu_stride.json")
    if os.path.exists(path):
        return json.load(open(path))
    all_rows = []
    for k in range(11):
        d = rows_api("TIGER-Lab/MMLU-Pro", "default", "test", k * 1100, 100)
        all_rows.extend(r["row"] for r in d["rows"])
        print(f"  mmlu page {k + 1}/11", flush=True)
        time.sleep(1.5)
    os.makedirs(RAW, exist_ok=True)
    json.dump(all_rows, open(path, "w"))
    return all_rows

def build_mmlu(rows, stride=10):
    out = []
    letters = "ABCDEFGHIJ"
    for i, r in enumerate(rows):
        if i % stride:
            continue
        opts = r["options"]
        ai = int(r["answer_index"])
        if ai >= len(opts) or len(opts) > 10:
            continue
        listing = "\n".join(f"{letters[j]}. {opts[j]}" for j in range(len(opts)))
        out.append({
            "id": f"know-{r.get('category','x')[:8]}-g{i:05d}",
            "desc": f"MMLU-Pro test riga {i} cat={r.get('category')} (gold {r['answer']})",
            "temperature": 0.0,
            "max_tokens": 600,
            "messages": [{"role": "user", "content":
                r["question"].strip() + "\n\n" + listing +
                "\n\nRispondi SOLO con la lettera della opzione corretta."}],
            "grader": {"type": "choice", "gold": r["answer"]},
        })
    return out

# --- IFEval: pool coperto dai checker in bench/grade.py -------------------
COVERED = {
    "punctuation:mark_numbered_list": "numbered_list",
    "length_constraints:number_words": "word_count",
    "length_constraints:number_sentences": "sentence_count",
    "length_constraints:number_paragraphs": "paragraph_count",
    "keywords:existence": "keyword_present",
    "keywords:frequency": "keyword_freq",
    "keywords:forbidden_words": "keyword_forbidden",
    "detectable_format:number_highlighted_sections": "highlighted_sections",
    "detectable_format:number_bullets": "bullet_count",
    "detectable_format:json_format": "json_only",
    "detectable_content:postscript": "postscript",
    "change_case:capital_word_frequency": "capital_words",
    "start_end:end_checker": "end_with",
    "start_end:beginning_sentence": "start_with",
}

def build_ifeval(rows):
    pool = [ (i, r) for i, r in enumerate(rows)
             if all(k in COVERED for k in r.get("instruction_id_list", []))
             and r.get("instruction_id_list") ]
    print(f"  ifeval coperti: {len(pool)}/{len(rows)}")
    stride = max(1, len(pool) // 40)
    out = []
    for pos in range(0, len(pool), stride):
        if len(out) >= 40:
            break
        i, r = pool[pos]
        checks = [{"kind": COVERED[k], **kw}
                  for k, kw in zip(r["instruction_id_list"], r.get("kwargs", [{}]*99))]
        out.append({
            "id": f"if-g{i:03d}",
            "desc": "IFEval item " + str(i) + " [" + ",".join(r["instruction_id_list"]) + "]",
            "temperature": 0.0,
            "max_tokens": 2500,  # long items (400+ words): no artificial truncation
            "messages": [{"role": "user", "content": r["prompt"].strip()}],
            "grader": {"type": "ifeval", "checks": checks},
        })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--mmlu-stride", type=int, default=10,
                    help="10 => ~110 items (mini); 5 => ~220 (mid, for tighter "
                         "McNemar verdicts on encyclopaedic knowledge)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fetch = fetch_all if a.fetch else lambda *x: json.load(
        open(os.path.join(RAW, x[3] + ".json")))
    print("[gsm8k]"); g = build_gsm8k(fetch("openai/gsm8k", "main", "test", "gsm8k_test"))
    print("[mmlu-pro]"); m = build_mmlu(
        fetch_mmlu_pages() if a.fetch else json.load(
            open(os.path.join(RAW, "mmlu_stride.json"))), a.mmlu_stride)
    print("[ifeval]"); iv = build_ifeval(fetch("google/IFEval", "default", "train", "ifeval_train"))
    mmlu_name = ("mmlu_pro_mini" if a.mmlu_stride == 10
                 else "mmlu_pro_big" if a.mmlu_stride == 1
                 else f"mmlu_pro_s{a.mmlu_stride}")
    for name, data in [("gsm8k_mini", g), (mmlu_name, m), ("ifeval_mini", iv)]:
        p = os.path.join(a.out, name + ".json")
        json.dump(data, open(p, "w"), ensure_ascii=False, indent=1)
        print(f"{name}: {len(data)} item -> {p}")

if __name__ == "__main__":
    main()
