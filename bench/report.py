#!/usr/bin/env python3
"""report.py — aggregates results.json (+ppl.json) directories into one table.

Usage: python3 report.py DIR [DIR...] | python3 report.py 'path/glob/*'
Per engine: median decode per case, prefill ttft, needle, quality per family
(core/GSM8K/MMLU/IFEval/IT) as PASS/total over the VERDICTS, PPL-proxy.
Tolerant: old runs without verdict/ppl show n/a.
"""
import glob, json, os, re, statistics, sys

FAMS = [("core", r"^q\d"), ("GSM8K", r"^math-g"), ("MMLU-Pro", r"^know-"),
        ("IFEval", r"^if-g"), ("IT", r"^it-")]

def med(xs):
    return round(statistics.median(xs), 1) if xs else None

def fam_of(i):
    for name, pat in FAMS:
        if re.match(pat, i):
            return name
    return "other"

def load(d):
    r = json.load(open(os.path.join(d, "results.json")))
    row = {"run": os.path.basename(d.rstrip("/")), "engine": r.get("engine", "?"),
           "model": (r.get("model") or "?")[:38]}
    perf = {}
    for p in r.get("perf", []):
        case = re.sub(r"_r\d+$", "", p.get("case", ""))
        if case.startswith("decode_"):
            if p.get("decode_tok_s"):
                perf.setdefault(case, []).append(p["decode_tok_s"])
        elif case == "prefill_32k_ttft" and p.get("ttft_s"):
            row["prefill"] = p["ttft_s"]
        elif case.startswith("needle"):
            row["needle"] = "OK" if p.get("found") else "MISS"
    for k in ("decode_prosa", "decode_codice", "decode_strutturato"):
        row[k] = med(perf.get(k, []))
    q = {}
    for item in r.get("quality", []):
        f = fam_of(item["id"])
        v = item.get("verdict")
        q.setdefault(f, [0, 0])
        q[f][1] += 1
        if v and v.get("pass"):
            q[f][0] += 1
    row["q"] = {k: f"{a}/{b}" for k, (a, b) in sorted(q.items())}
    pp = os.path.join(d, "ppl.json")
    row["ppl_sim"] = row["ppl_bpb"] = row["cloze"] = None
    if os.path.exists(pp):
        j = json.load(open(pp))
        if j.get("mode") == "cloze" or "cloze_accuracy" in j:
            row["cloze"] = f"{j.get('cloze_pass')}/{j.get('cloze_n')}"
        row["ppl_sim"] = j.get("similarity_mean")
        row["ppl_bpb"] = j.get("bpb_mean")
    return row

def main():
    dirs = []
    for a in sys.argv[1:]:
        hits = sorted(glob.glob(a))
        dirs.extend(h for h in hits
                    if os.path.exists(os.path.join(h, "results.json")))
    if not dirs:
        sys.exit("no results.json found")
    rows = [load(d) for d in dirs]
    rows.sort(key=lambda r: -(r.get("decode_prosa") or 0))
    hdr = (f"{'engine':34s} {'prosa':>6s} {'codice':>6s} {'strutt':>6s} "
           f"{'pre32k':>7s} {'ndl':>4s} {'cloze':>6s} {'sim':>6s} {'bpb':>5s}  quality")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        q = " ".join(f"{k}:{v}" for k, v in r["q"].items())
        fmt = lambda v: f"{v:>6}" if v is not None else "   n/a"
        sim = f"{r['ppl_sim']:.3f}" if r.get("ppl_sim") else "   n/a"
        bpb = f"{r['ppl_bpb']:.2f}" if r.get("ppl_bpb") else "  n/a"
        cloze = r.get("cloze") or "  n/a"
        print(f"{r['engine'][:34]:34s} {fmt(r.get('decode_prosa'))} "
              f"{fmt(r.get('decode_codice'))} {fmt(r.get('decode_strutturato'))} "
              f"{(str(r.get('prefill')) + 's') if r.get('prefill') else '  n/a':>7s} "
              f"{r.get('needle') or 'n/a':>4s} {cloze:>6s} {sim:>6s} {bpb:>5s}  {q}")
        print(f"{'  ' + r['run'][:58]:34s}")

if __name__ == "__main__":
    main()
