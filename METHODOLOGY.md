# METHODOLOGY — why every rule exists

Each rule was codified after a real, measured incident on this workstation
during engine upgrades and model evaluations (Oct–Nov 2026).

1. **Quality at temperature 0.** At temp 0.7 the very same build flipped one
   task 3 times out of 4 (the new version lost 3/4 in a tie-break; at temp 0
   the same version is deterministic *and correct*). Quality comparisons
   between engines at temp > 0 measure the sampler, not the model. If an
   engine is not deterministic even at temp 0: majority vote, n=3, and say so.
2. **Large max_tokens in the performance cases (4096).** With small caps
   (300–600) the engine's thinking-budget / answer-room policy dominates the
   metric: a new engine version extended its "answer-room auto" policy to small
   caps, and the A/B against the old version showed a **phantom −11%** on code
   decode that vanished at cap 4096.
3. **n ≥ 3 per case, ABBA over 2 rounds for upgrades** (6 samples per engine
   per case). Median. The gate band is declared *before* running (here ±5%).
   Run-to-run variance on this machine exceeds 10%: a single number is never
   a signal.
4. **n = 8 tasks is screening, not ranking.** Ranking decisions need subsets
   sampled from public benchmarks (ZipBench strategy: compact subsets with
   rank-consistency guarantees — GSM8K / MMLU-Pro / IFEval-lite) or a large n.
   Never present 8-vs-8 as a leaderboard.
5. **Task hygiene:** every task has ONE ground truth derivable in code. Two
   historical tasks were ambiguous (scaling of fixed costs; whether "today" is
   milestone 0 or 1) and engines "failed" differently by taking different
   legitimate readings. Programmatic graders (exact match, JSON schema,
   sandboxed execution) > human inspection.
6. **Prefill and decode reported separately, always.** One candidate decoded
   2× faster than the same model on another engine (speculative drafting on),
   but its 32K prefill was 7.6× slower than the production model. A single
   "tok/s" number hides the profile that decides how a model can be used.
7. **Needle test in context (120K):** TTFT + retrieval. Retrieval can pass
   even where prefill is dead weight — measure both.
8. **Perplexity proxy (never decision-making).** The chat endpoints expose no
   logprobs, so true cross-engine perplexity cannot be measured honestly here.
   - v1 (reconstruct public-domain classics) was **killed by its own numbers**:
     sim=1.000 and identical bpb (4.373) on two different engines — a memorised
     corpus is a constant of the text, zero discrimination.
   - v2 (`bench/ppl.py --mode cloze`): corpus = ORIGINAL CC0 texts written for
     this benchmark (sha256 in the manifest, hard-verified at start), 24
     deterministic 4-option cloze items (fixed seed, same-file distractors of
     similar length). Top-1 accuracy is monotonic with perplexity on the
     passage (0.25 = chance), graded exactly, identical for every engine.
     `--mode recon` on the same corpus is a **contamination detector**
     (sim ≈ 1.0 on an original text = the model has seen it).
   - v3 (`--corpus v3`): an original corpus of RARE vocabulary (archaic Italian,
     sesquipedalian English, rare Linux idioms). Finding: the production model
     still scored 24/24 — a 4-option cloze does not saturate at the top; only a
     weaker quant would discriminate. If those also score 24/24 the cloze proxy
     is declared non-discriminating at this scale and switched off.
9. **Mandatory metadata per run:** engine git sha, pack sha256, GPUs, config
   passed to the engine, effective context, warm/cold. A run without metadata
   does not count.
10. **Verdicts computed in code:** tables and gates come from scripts over
    `results.json` (ground truth re-derived), never "by eye" from numbers on a
    screen.
11. **Deterministic subset selection** — no hand-picked items:
    GSM8K every 13th row of the full test set (102 items); MMLU-Pro one page in
    11, then stride 10 (110 items, 12 categories); `it_items`: 21 items written
    in-house (held out, not published) with hand-computed, double-checked golds (Italian coverage the
    English-only sets lack); IFEval: only items whose instructions are covered
    by the checkers implemented in `bench/grade.py` (176/541 — coverage
    *declared*, out-of-coverage items never enter), fixed stride → 40 items.
    Regenerate with `python3 bench/build_subsets.py --fetch`.
12. **max_tokens live in the task file**, not decided at runtime: an IFEval
    "400+ words" item truncated at 1500 tokens fails word_count because of the
    harness. The task file is part of the measurement.
13. **Reports only from `bench/report.py`** over `results.json` (+`ppl.json`):
    median per case, PASS/total per verdict family, PPL-proxy. A comparison
    between engines that does not go through the report script does not exist.
14. **Runs archived in the repo** (`runs/<date>-<name>/`): per-variant results
    + an aggregated `SUMMARY.json`. Historical decisions are referenced from
    versioned data, not from chat logs.

Known engine pitfalls: answer-room policy changes between engine versions,
config format migrations between major versions, and chat-template pin changes
in engine setups — always record the exact engine build in the run metadata.
