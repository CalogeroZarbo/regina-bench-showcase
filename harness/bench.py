#!/usr/bin/env python3
"""Performance + quality suite against an OpenAI-compatible endpoint (stdlib only).
Usage: bench.py --port 8123 --engine basalt-q4 --tasks tasks.json --out <rundir>
Token estimates: provider `usage` when present, otherwise chars/4 (the same
estimate for every engine -> the comparison stays valid)."""
import argparse, json, time, urllib.request, hashlib, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from grade import grade as _grade   # programmatic graders (regina-bench)
except ImportError:                     # deployed without grade.py: grading disabled
    _grade = None

MODEL = None  # set in main(): Basalt requires 'model' in every chat request

def chat(port, messages, max_tokens, temperature=0.7, stream=True, timeout=1800,
         extra=None):
    body = {"messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": stream}
    if MODEL:
        body["model"] = MODEL
    if extra:
        body.update(extra)
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        el = time.monotonic() - t0
        txt = d["choices"][0]["message"]["content"] or ""
        usage = d.get("usage") or {}
        return {"ttft": el, "total": el, "text": txt,
                "completion_tokens": usage.get("completion_tokens") or max(1, len(txt)//4)}
    # FIX (T0): llama.cpp/Strata stream the thinking in
    # delta.reasoning_content, not in delta.content. Reading only content
    # meant text="" and ttft never set -> a fictitious decode rate (ctok/1e-6).
    ttft = None; parts = []; think = []; usage = {}; finish = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                content = delta.get("content")
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if (content or rc) and ttft is None:
                    ttft = time.monotonic() - t0
                if content:
                    parts.append(content)
                if rc:
                    think.append(rc)
    el = time.monotonic() - t0
    txt = "".join(parts)
    reasoning = "".join(think)
    ctok = usage.get("completion_tokens") or max(1, (len(txt) + len(reasoning))//4)
    return {"ttft": ttft or el, "total": el, "text": txt, "reasoning": reasoning,
            "finish": finish, "completion_tokens": ctok}

def perf_case(port, name, prompt, max_tokens):
    r = chat(port, [{"role": "user", "content": prompt}], max_tokens)
    decode_t = r["total"] - r["ttft"]
    basis = "stream"
    if decode_t < 0.5:  # non-incremental stream or ttft==total: end-to-end metric
        decode_t, basis = r["total"], "e2e"
    out = {"case": name, "ttft_s": round(r["ttft"], 2),
           "total_s": round(r["total"], 2),
           "completion_tokens": r["completion_tokens"],
           "reasoning_chars": len(r.get("reasoning", "")),
           "content_chars": len(r["text"]),
           "finish": r.get("finish"), "decode_basis": basis,
           "decode_tok_s": round(r["completion_tokens"] / decode_t, 1)}
    print(f"  {name}: ttft={out['ttft_s']}s decode={out['decode_tok_s']}tok/s "
          f"({out['completion_tokens']} tok, think={out['reasoning_chars']}ch, "
          f"{out['finish']}, {basis})", flush=True)
    return out

def filler(n_tokens, seed="Il sistema distribuito elabora richieste concorrenti tramite code asincrone e cache a più livelli. "):
    # ~4 chars/token; deterministic text with sparse markers for the needle test
    unit = seed
    reps = max(1, int(n_tokens * 4 / len(unit)))
    return (unit * reps)[:n_tokens * 4]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=["perf", "quality"], default=None,
                    help="run only one of the two suites (quality-only = clean "
                         "baseline without reload/perf; quality depends on "
                         "weights+parameters, not on the number of GPUs)")
    ap.add_argument("--needle-k", type=int, default=120,
                    help="needle prompt length in thousands of tokens "
                         "(default 120, backward compatible). Candidates "
                         "validated at small contexts run at 24K without "
                         "failing the suite on capacity.")
    ap.add_argument("--perf-reps", type=int, default=1,
                    help="repetitions of the 3 decode cases (median per "
                         "case; prefill and needle stay at 1 run).")
    a = ap.parse_args()
    P = a.port
    global MODEL
    # Basalt (docs/running.md): every chat request MUST name the model,
    # otherwise 404. Take the first alias from /v1/models (Strata ignores it,
    # but sending it is harmless -> same code for every engine).
    # FIX (T1): Basalt brings the server up BEFORE loading the weights and
    # /v1/models answers data:[] until loaded/loading -> retry.
    MODEL = None
    deadline = time.time() + 45 * 60
    while MODEL is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{P}/v1/models", timeout=10) as r:
                m = json.loads(r.read())
            if m.get("data"):
                MODEL = m["data"][0]["id"]
                print(f"[model] {MODEL}", flush=True)
            elif time.time() > deadline:
                raise RuntimeError("timeout: /v1/models stays empty (model not loaded?)")
            else:
                time.sleep(5)
        except SystemExit:
            raise
        except Exception as e:
            if time.time() > deadline:
                print(f"ERR /v1/models: {e}", file=sys.stderr); sys.exit(1)
            time.sleep(5)
    results = {"engine": a.engine, "started": time.strftime("%FT%T"), "perf": [], "quality": [], "model": MODEL}

    print("[warmup]", flush=True)
    try:
        chat(P, [{"role": "user", "content": "Rispondi solo con OK"}], 8)
    except Exception as e:
        print(f"warmup failed: {e}", file=sys.stderr); sys.exit(1)

    if a.only != "quality":
        print("[performance]", flush=True)
        # (W2, anti-surface rule): the historical 600/400/300 caps made the
        # engine-upgrade A/B uninterpretable — NEW extends the answer-room-auto
        # policy to small caps (upstream fix #334) while OLD applies it only
        # at cap>=1024: different thinking/answer composition between the two
        # engines. With caps >=4096 the auto policy is identical on BOTH
        # (thinking <= cap-cap/4, always above the ~1500 thinking tokens
        # observed) and the measurement is raw decode. Caps and reps can be
        # overridden from env; they are recorded in results.json.
        CAP_PROSE = int(os.environ.get("PROSE_CAP", "600"))
        CAP_CODICE = int(os.environ.get("CODICE_CAP", "400"))
        CAP_STRUTT = int(os.environ.get("STRUTT_CAP", "300"))
        results["caps"] = {"decode_prosa": CAP_PROSE, "decode_codice": CAP_CODICE,
                           "decode_strutturato": CAP_STRUTT, "perf_reps": a.perf_reps}
        # A case that exceeds the candidate's capacity must not kill the whole
        # benchmark window: record the error and continue (the other cases
        # stay comparable with the baseline).
        def safe_case(name, fn):
            try:
                results["perf"].append(fn())
            except Exception as e:
                results["perf"].append({"case": name, "error": str(e)[:300]})
                print(f"  {name}: ERRORE {e}", flush=True)
        DECODE_CASES = [
            ("decode_prosa",
             "Scrivi una storia breve (circa 600 parole) su un faro automatizzato che "
             "una notte decide di non accendersi. Racconta in italiano.", CAP_PROSE),
            ("decode_codice",
             "Scrivi in Python una classe RateLimiter a finestra scorrevole thread-safe "
             "con metodo allow(key) -> bool, TTL per chiave, e test unitari pytest. "
             "Niente spiegazioni, solo codice.", CAP_CODICE),
            ("decode_strutturato",
             "Emetti SOLO un JSON valido: un array di 10 oggetti con chiavi nome, eta, "
             "citta (citta italiane reali), senza markdown.", CAP_STRUTT),
        ]
        for cname, cprompt, ccap in DECODE_CASES:
            for rep in range(max(1, a.perf_reps)):
                sfx = f"_r{rep+1}" if a.perf_reps > 1 else ""
                safe_case(cname + sfx,
                          lambda cn=cname + sfx, cp=cprompt, cc=ccap:
                              perf_case(P, cn, cp, cc))
        safe_case("prefill_32k_ttft", lambda: perf_case(P, "prefill_32k_ttft",
            filler(32000) + "\n\nIn una parola: di che colore il cielo?", 16))

        # needle: secret buried at ~60% of the context. Length is
        # parametrised (--needle-k; default 120 = the historical prompt:
        # 72000+48000 filler).
        secret = "codice QR7741-Kappa"
        N_K = a.needle_k * 1000
        pre = filler(int(N_K * 0.6))
        post = filler(int(N_K * 0.4))
        prompt = (pre + f"\nNOTA IMPORTANTE: il codice di verifica è {secret}.\n" + post +
                  "\n\nDomanda: qual è il codice di verifica citato nel testo? "
                  "Rispondi solo con il codice.")
        # FIX: with thinking on, the budget covers reasoning+answer:
        # uniform headroom on every engine, prompts unchanged.
        # FIX (T0): 1500 was not enough — q1/q6/q7 ran out of budget inside
        # the thinking (9.5k chars). 4000, uniform across engines.
        HEADROOM = 4000

        def do_needle():
            r = chat(P, [{"role": "user", "content": prompt}], 64 + HEADROOM, temperature=0.0)
            ans = r["text"] or r.get("reasoning", "")
            needle = {"case": f"needle_{a.needle_k}k", "ttft_s": round(r["ttft"], 2),
                      "total_s": round(r["total"], 2),
                      # FIX (T0): the model answers ONLY the code ("QR7741-Kappa");
                      # checking the full secret ("codice QR7741-Kappa") was a false
                      # negative. Look for the bare code.
                      "found": "QR7741-Kappa" in ans, "answer": ans[:120]}
            print(f"  needle_{a.needle_k}k: ttft={needle['ttft_s']}s found={needle['found']}", flush=True)
            return needle
        safe_case(f"needle_{a.needle_k}k", do_needle)
    else:
        HEADROOM = 4000

    if a.only != "perf":
        print("[quality]", flush=True)
        # FIX (T0b): q1/q7 stayed truncated INSIDE the thinking even with
        # 4000 headroom (thinking >20k chars). The quality suite runs with
        # thinking DISABLED (chat_template_kwargs, llama.cpp/Strata convention)
        # -> clean answer, known budget, fair comparison across engines. The
        # performance suite keeps thinking on (= production).
        # FIX (basalt-q4): Basalt does NOT read chat_template_kwargs: its
        # thinking-off switch is the TOP-LEVEL enable_thinking field. Send both
        # forms: Strata uses chat_template_kwargs, Basalt the top-level one;
        # each ignores the other.
        NO_THINK = {"chat_template_kwargs": {"enable_thinking": False},
                    "enable_thinking": False}
        tasks = []
        for tp in a.tasks.split(","):
            tasks.extend(json.load(open(tp.strip())))
        # QUALITY_TEMP=0 -> greedy. The engine is deterministic at temp 0
        # (upstream 844be5cb): one answer per task per engine is decisive;
        # differences between engines = real signal, not sampling.
        qtemp_env = os.environ.get("QUALITY_TEMP")
        for t in tasks:
            r = chat(P, t["messages"], t["max_tokens"] + HEADROOM,
                     float(qtemp_env) if qtemp_env else t.get("temperature", 0.2),
                     extra=NO_THINK)
            ans = r["text"] or r.get("reasoning", "")
            decode_t = r["total"] - r["ttft"]
            if decode_t < 0.5:
                decode_t = r["total"]
            rec = {"id": t["id"], "desc": t["desc"],
                   "prompt_sha": hashlib.sha256(
                       json.dumps(t["messages"], ensure_ascii=False).encode()
                   ).hexdigest()[:12],
                   "ttft_s": round(r["ttft"], 2),
                   "decode_tok_s": round(r["completion_tokens"] / decode_t, 1),
                   "reasoning_chars": len(r.get("reasoning", "")),
                   "finish": r.get("finish"),
                   "output": ans}
            if t.get("expect_json"):
                txt = ans.strip()
                if txt.startswith("```"):
                    txt = txt.strip("`")
                    txt = txt[txt.find("{") if txt.find("{") >= 0 else txt.find("["):]
                try:
                    json.loads(txt[txt.find("["):] if txt.startswith("[") or "[" in txt[:2] else txt)
                    rec["json_valid"] = True
                except Exception:
                    rec["json_valid"] = False
            if t.get("grader"):
                if _grade is None:
                    rec["verdict"] = {"pass": None, "detail": "grade.py not importable"}
                else:
                    try:
                        rec["verdict"] = _grade(t, ans)
                    except Exception as e:
                        rec["verdict"] = {"pass": None, "detail": f"grader error: {e}"}
            results["quality"].append(rec)
            v = rec.get("verdict")
            vtag = ("" if v is None else
                    ("VERDETTO=PASS" if v["pass"] else f"VERDETTO=FAIL({v['detail'][:40]})"))
            print(f"  {t['id']}: {len(ans)} char think={rec['reasoning_chars']} "
                  f"{rec['finish'] or ''} {vtag}", flush=True)
            with open(f"{a.out}/tasks.jsonl", "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    results["finished"] = time.strftime("%FT%T")
    with open(f"{a.out}/results.json", "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"written: {a.out}/results.json and tasks.jsonl", flush=True)

if __name__ == "__main__":
    main()
