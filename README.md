# regina-bench

> **Showcase repository.** A curated snapshot of a private project that is in active development. The commit history is not included.

A small A/B harness for **deciding which inference engine and which model
build go to production** on a self-hosted rig — with our own data, not with
other people's leaderboards. It talks to any OpenAI-compatible endpoint
(llama.cpp, Basalt, Strata, …), measures speed and quality in one pass, grades
every answer **in code**, and turns the result into a table and a gate
verdict. Python standard library only.

## Why it exists

Swapping an engine build or a quantisation on a single-box deployment is a
production change. Vendor numbers do not transfer (different GPUs, context
sizes, prompt mix), and "it feels faster" is not evidence. Every rule in this
harness was added after a measured mistake — see [METHODOLOGY.md](METHODOLOGY.md),
where each of the 14 rules carries its reason.

## Architecture

```mermaid
flowchart LR
    subgraph Suite["Suite (281 items / engine)"]
        T["held-out items<br/>8 core · 21 IT<br/>(not published)"]
        S["bench/subsets/<br/>GSM8K 102 · MMLU-Pro 110<br/>IFEval 40"]
    end
    B["bench/build_subsets.py<br/>fixed-stride sampling<br/>(HF datasets-server)"] --> S
    T --> H
    S --> H
    H["harness/bench.py<br/>perf (n reps) · quality (temp 0)<br/>needle 120K"] <-->|OpenAI-compatible API| E[("Engine under test<br/>llama.cpp / Basalt / Strata")]
    H --> G["bench/grade.py<br/>deterministic graders"]
    G --> R["results.json<br/>(per variant)"]
    P["bench/ppl.py<br/>cloze PPL proxy<br/>(non-decisional)"] <--> E
    P --> PJ["ppl.json"]
    R --> REP["bench/report.py<br/>table + verdicts"]
    PJ --> REP
    REP --> D{"Gate<br/>±5% decode · no quality<br/>regression · McNemar"}
```

## What it measures

| axis | how | why this way |
|------|-----|--------------|
| Decode speed | 3 cases (prose, code, structured), `max_tokens` 4096, median of n ≥ 3 reps | with small caps the engine's answer-budget policy produced a phantom −11% |
| Prefill | TTFT at 32K tokens, reported **separately** from decode | one candidate decoded 2× faster than another engine yet prefilled 7.6× slower than production |
| Long context | needle at 120K (or 24K for engines with a smaller context) — TTFT + retrieval | retrieval can pass while TTFT is unusable |
| Quality | 281 items, greedy (temp 0), programmatic graders | at temp 0.7 the very same build flipped one task 3 times out of 4 |
| PPL proxy | 4-option cloze on original CC0 corpora (sha-pinned) | chat endpoints expose no logprobs; **never** a decision-maker |

### Deterministic graders (`bench/grade.py`)

No LLM-as-judge. Each task declares a grader, and a verdict is a pure function
of the answer text:

- `math` — last number, Italian and US number formats
- `choice` — single letter (MMLU-Pro, 10 options)
- `exact`, `keywords`
- `json_schema` — required keys + expected values (tool calls, extraction)
- `ifeval` — the IFEval checker family (sentence/bullet/word counts, keyword
  presence, casing, JSON-only, …) plus `bug_clusters` for code review
- `code` — extracts the fenced block, compiles it, checks required symbols

### Deterministic subsets (`bench/build_subsets.py`)

No hand-picked items. GSM8K: every 13th row of the full test set (102 items).
MMLU-Pro: paged + fixed stride (110 items). IFEval: the pool covered by the
implemented checkers, then a fixed stride (40 items). Raw downloads go to `bench/raw/` and are not committed.

### Held-out items

The suite has 281 items: 252 sampled from public benchmarks (included in
`bench/subsets/`) and 29 written for this benchmark — 8 core tasks and 21
Italian-language items, with gold answers computed in code. The written
items, the perplexity corpora and the raw per-variant outputs are **not
published**: a test set that is on the internet ends up in the next model's
training data, and then it measures memory, not capability.

## Quick start

Serve the engine under test on a local port, then:

```bash
QUALITY_TEMP=0 python3 harness/bench.py --port 8123 --engine my-engine-label \
  --tasks bench/subsets/gsm8k_mini.json,bench/subsets/mmlu_pro_mini.json,bench/subsets/ifeval_mini.json \
  --out results/$(date +%Y%m%d-%H%M%S)_my-engine --perf-reps 3 --needle-k 120

python3 bench/ppl.py --port 8123 --out results/<run>/ppl.json   # optional; needs a sha-pinned corpus
python3 bench/report.py 'results/*'                               # the only way to compare
```

Useful flags: `--only quality` (clean quality baseline, no perf/reload),
`--needle-k 24` for engines with a small context. `bench.py` reads the model id
from `/v1/models` and waits for the engine to finish loading. Your own task
files go in the same comma-separated `--tasks` list, in the format used by
`bench/subsets/` (chat messages + a `grader` spec).

## A real decision: `runs/20261124-mega/`

Six variants — the production model (Qwen3.8-Flash-Next NVFP4, two engine
builds) against DeepSeek-V4.1-Flash at three quantisations on the Basalt engine
and one on the Strata engine — over the full 281-item suite. Full write-up in
[runs/20261124-mega/REPORT.md](runs/20261124-mega/REPORT.md).

| variant | quality | decode prose (tok/s) | prefill 32K |
|---|---|---:|---:|
| Flash-Next, Basalt v0.5.0 (production) | 227/281 (80.8%) | 374.8 | 2.90 s |
| Flash-Next, previous Basalt build | 226/281 (80.4%) | 393.5 | 2.92 s |
| DeepSeek-V4.1 UD-IQ1_M (Basalt) | 230/281 (81.9%) | 64.5 | 25.5 s |
| DeepSeek-V4.1 UD-IQ2_XXS (Basalt) | 237/281 (84.3%) | 46.1 | 31.0 s |
| DeepSeek-V4.1 2.00 bpw (Strata) | 232/281 (82.6%) | 35.5 | 33.8 s |

The best challenger scored +10 items, all of them on encyclopaedic MMLU-Pro
knowledge, but an exact McNemar test against production gives p = 0.154 —
not significant — at the price of ~8× slower decode and ~11× slower prefill.
**Verdict: production stays.** The suite itself held up: no 281/281, an 80–84%
spread, and MMLU-Pro as the only discriminating axis — which says where to add
items next (more n on the axis that discriminates, not more n everywhere).

The same run also killed a metric: the first perplexity proxy (reconstructing
public-domain classics) gave similarity 1.000 and an identical bits-per-byte
on different engines, i.e. a constant of the corpus. It was replaced by the
cloze proxy on original texts (METHODOLOGY rule 8).

## Gates used so far

- **Engine upgrade:** median decode per case within ±5% (n = 6 per case, ABBA
  order over two rounds) and no greedy quality regression → PASS, cut over.
- **New model on the same engine:** decode ≥ 10 tok/s and quality ≥ baseline,
  prefill declared separately → two quantisations PASS with 7–10× slower
  prefill, one FAIL.

## Design choices and trade-offs

- **Stdlib only.** `bench.py` and `grade.py` are deployed next to whatever
  engine is being tested; zero dependencies means zero setup drift between
  runs and hosts.
- **Code graders over LLM judges.** Cheaper, reproducible and auditable, at
  the cost of only supporting tasks with one ground truth derivable in code.
  Ambiguous tasks were rewritten or dropped (the core set is on its third
  revision for that reason).
- **Small, deterministic subsets.** The full suite took 5 to 46 minutes per
  variant in the archived run, which makes overnight multi-variant runs
  possible. The price is statistical power: McNemar on common pairs is used
  to keep the verdicts honest.
- **Token counts:** provider `usage` when present, otherwise chars/4 — the
  same estimate for every engine, so comparisons stay valid.
- **Mostly Italian prompts.** The rig serves an Italian-speaking user, so the
  held-out core tasks and Italian items are in Italian on purpose; the GSM8K, MMLU-Pro and
  IFEval subsets keep their original English text.

## Layout

```
harness/bench.py        runner: perf reps + greedy quality + needle + verdicts
bench/grade.py          deterministic graders
bench/build_subsets.py  regenerates the scientific subsets (--fetch)
bench/subsets/          gsm8k_mini · mmlu_pro_mini · ifeval_mini
bench/ppl.py            cloze PPL proxy (and contamination detector, --mode recon)
bench/report.py         table from results.json / ppl.json
runs/20261124-mega/     report + summary of a 6-variant run
```

## License

MIT for the code (see [LICENSE](LICENSE)). The benchmark subsets are small
excerpts of third-party datasets under their own licenses — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
