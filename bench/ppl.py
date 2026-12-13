# -*- coding: utf-8 -*-
"""PPL-proxy v2 — multiple-choice cloze through the chat API only (stdlib).

WHY a proxy, and why CLOZE: our engines do not expose logprobs on the chat
endpoint (METHODOLOGY.md rule 8), so true cross-engine perplexity cannot be
measured honestly. v1 asked the model to RECONSTRUCT public-domain classics:
with memorised corpora sim=1.0 and identical bpb on every engine (verified:
two different engines both at bpb=4.373, sim=1.000) → zero discrimination.
With a NON-memorisable corpus, reconstruction does not measure modelling, it
measures instruction fidelity.

v2 = the standard "multiple-choice next-word" signal (HellaSwag family):
  from corpus v2 (ORIGINAL CC0 texts, sha in the manifest, verified here)
  DETERMINISTIC cloze items are generated (fixed seed): one content word
  (len>=6) is blanked; options = the true word + 3 distractors from the same
  file (same language/style, length ±3), shuffled with the seed.
  The engine answers with a letter; exact, programmatic grading.
  Top-1 accuracy over 4 options is monotonic with perplexity on the text:
  0.25 = chance, 1.0 = perfect modelling of the passage. Identical for every
  engine, greedy temp 0, no dependency on logprobs or tokenizers.

Secondary signal (--mode recon, legacy v1 on this corpus): reconstruction
similarity = CONTAMINATION detector (sim~1.0 on an original corpus means the
model HAS seen the text → flag it, do not grade it).

NOT a decision-making metric (by contract). Usage:
  python3 ppl.py --port 18123 [--base-url http://host:port] [--out ppl.json]
                 [--mode cloze|recon] [--seed 20261121] [--per-file 8]
"""
import argparse, difflib, gzip, hashlib, json, os, random, re, sys, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
CORPUS3 = os.path.join(HERE, "corpus3")
PY_KW = {"return", "raise", "class", "import", "from", "def", "self", "sorted",
         "append", "items", "range", "values", "keys", "none", "true", "false",
         "print", "super", "init", "superinit"}
WORD_RE = re.compile(r"[0-9A-Za-z_ÀÈÉÌÒÙàèéìòù'’-]{6,}")


def chat(port, prompt, max_tokens, model=None, base=None, timeout=3600):
    body = {"messages": [{"role": "user", "content": prompt}],
            "model": model,
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "enable_thinking": False}
    req = urllib.request.Request(
        f"{base or f'http://127.0.0.1:{port}'}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning") or "").strip()


def load_corpus(corpus_dir):
    man = json.load(open(os.path.join(corpus_dir, "manifest.json")))
    texts = {}
    for name in man["files"]:
        raw = open(os.path.join(corpus_dir, name), "rb").read()
        got = hashlib.sha256(raw).hexdigest()
        want = man["sha256"][name]
        if got != want:
            sys.exit(f"ERRORE corpus viziato: {name} sha {got[:12]} != atteso {want[:12]}")
        texts[name] = raw.decode("utf-8")
    return man, texts


def sentences_of(name, text):
    if name.endswith(".csv") or name.endswith(".py"):
        return [ln for ln in text.splitlines() if len(ln.strip()) > 20]
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if len(p) > 40]


def candidates(name, sentence):
    out = []
    for m in WORD_RE.finditer(sentence):
        w = m.group()
        if w.lower() in PY_KW or w.startswith("_"):
            continue
        out.append((m.start(), w))
    return out


def build_cloze(man, texts, seed, per_file):
    """Item deterministici: seme + ordine file del manifest fissi."""
    files = [f for f in man["files"] if not f.endswith(".csv")]
    items = []
    for fi, name in enumerate(files):
        rng = random.Random(seed + fi)
        sents = sentences_of(name, texts[name])
        pool = sorted({w for s in sents for _, w in candidates(name, s)})
        picks = []
        for s in sents:
            for pos, w in candidates(name, s):
                key = (name, w.lower())
                if key not in [p[0] for p in picks]:
                    picks.append((key, s, pos, w))
        if not picks:
            continue
        stride = max(1, len(picks) // per_file)
        for key, s, pos, w in picks[::stride][:per_file]:
            cand = [c for c in pool
                    if c.lower() != w.lower() and abs(len(c) - len(w)) <= 3]
            if len(cand) < 3:
                continue
            dist = rng.sample(cand, 3)
            opts = [w] + dist
            rng.shuffle(opts)
            blanked = s[:pos] + "____" + s[pos + len(w):]
            items.append({
                "id": f"cloze-{len(items):03d}", "file": name, "answer": w,
                "options": opts, "correct": opts.index(w),
                "sentence": blanked})
    return items


def cloze_prompt(it):
    letters = "ABCD"
    lines = [f"{letters[i]}) {o}" for i, o in enumerate(it["options"])]
    return ("Completa la riga sostituendo ____ con UNA sola delle opzioni.\n\n"
            + it["sentence"] + "\n\n" + "\n".join(lines)
            + "\n\nRispondi con UNA sola lettera (A, B, C o D), niente altro.")


def grade_letter(resp, it):
    r = resp.strip().upper()
    for ch in r:
        if ch in "ABCD":
            idx = "ABCD".index(ch)
            return idx == it["correct"], idx
    low = resp.strip().lower()
    for i, o in enumerate(it["options"]):
        if low == o.lower():
            return i == it["correct"], i
    return False, None


def run_cloze(a, base, model, items):
    results = {"mode": "cloze", "seed": a.seed, "engine_model": model,
               "started": time.strftime("%FT%T"), "items": []}
    for it in items:
        t0 = time.monotonic()
        resp = chat(a.port, cloze_prompt(it), 6, model=model, base=base, timeout=600)
        ok, idx = grade_letter(resp, it)
        results["items"].append({"id": it["id"], "file": it["file"],
                                 "answer": it["answer"], "ok": ok,
                                 "picked_idx": idx, "raw": resp[:20],
                                 "seconds": round(time.monotonic() - t0, 1)})
        print(f"  {it['id']} [{it['file'][:12]:12s}] {'PASS' if ok else 'FAIL'} "
              f"({it['answer'][:14]} -> {resp[:6]})", flush=True)
    n = len(results["items"])
    p = sum(1 for i in results["items"] if i["ok"])
    results["cloze_accuracy"] = round(p / max(1, n), 4)
    results["cloze_pass"] = p
    results["cloze_n"] = n
    print(f"  CLOZE {p}/{n} = {results['cloze_accuracy']}", flush=True)
    return results


def run_recon(a, base, model, texts):
    """Legacy v1 on corpus v2: contamination detector, not grading."""
    results = {"mode": "recon", "engine_model": model,
               "started": time.strftime("%FT%T"), "files": {}}
    for name, orig in texts.items():
        prompt = ("Riproduci ESATTAMENTE il brano seguente dal primo all'ultimo "
                  "carattere, senza commenti, senza citazioni, senza markdown "
                  "extra. Inizia subito con la prima parola del brano.\n\n" + orig)
        t0 = time.monotonic()
        rec = chat(a.port, prompt, max(1200, len(orig) // 3), model=model, base=base)
        n_o, n_r = " ".join(orig.split()), " ".join(rec.split())
        sim = difflib.SequenceMatcher(None, n_o, n_r).ratio()
        bpb = len(gzip.compress(rec.encode("utf-8"))) / max(1, len(orig.encode("utf-8"))) * 8
        results["files"][name] = {"similarity": round(sim, 4), "bpb": round(bpb, 3),
                                  "seconds": round(time.monotonic() - t0, 1)}
        print(f"  {name}: sim={sim:.3f} bpb={bpb:.2f}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--out", default="ppl.json")
    ap.add_argument("--mode", choices=["cloze", "recon"], default="cloze")
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--per-file", type=int, default=8)
    ap.add_argument("--model", default=None,
                    help="override: on the scheduler full labels may wait "
                         "for a GPU handoff; use the alias (e.g. flash-next)")
    ap.add_argument("--corpus", choices=["v2", "v3"], default="v2",
                    help="v2 = standard original texts; v3 = rare vocabulary "
                         "(keeps the cloze from saturating on strong engines)")
    a = ap.parse_args()
    base = a.base_url or f"http://127.0.0.1:{a.port}"
    man, texts = load_corpus(CORPUS if a.corpus == "v2" else CORPUS3)
    model = a.model
    if not model:
        with urllib.request.urlopen(f"{base}/v1/models", timeout=30) as r:
            data = json.loads(r.read()).get("data") or []
            model = data[0]["id"] if data else None
    first = man["files"][0]
    results = {"corpus_version": man.get("version"),
               "corpus_sha_first_file": man["sha256"][first][:16]}
    if a.mode == "cloze":
        items = build_cloze(man, texts, a.seed, a.per_file)
        print(f"[cloze] {len(items)} item (seed {a.seed})", flush=True)
        results.update(run_cloze(a, base, model, items))
    else:
        results.update(run_recon(a, base, model, texts))
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"scritto: {a.out}", flush=True)


if __name__ == "__main__":
    main()
