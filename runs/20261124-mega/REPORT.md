# Final report — mega-bench, 6 variants (suite v3, 281 items per engine, greedy temp 0)

Run: 2026-11-24 (5 variants) + 2026-11-25 (one variant re-run).
Grader: `bench/grade.py`, re-applied uniformly to every `results.json`
(verdicts regenerated, not read from logs). Medians over 3 reps per case.
Suite: 8 core tasks + gsm8k_mini (102) + mmlu_pro_mini (110) +
ifeval_mini (40) + 21 Italian items = 281 (core and Italian items are held out). Exact McNemar test on common pairs vs
the production variant.

Variants: **FN** = Qwen3.8-Flash-Next (production model) on the Basalt engine,
two engine builds; **B1/B2/B3** = DeepSeek-V4.1-Flash at three quantisations on
Basalt; **A** = DeepSeek-V4.1-Flash 2.00 bpw on the Strata engine.
(Raw per-variant results are not included in this snapshot: they contain the
held-out items.)

## Speed (median tok/s; prefill = TTFT at 32K; needle)

| variant                        | prose | code  | structured | prefill 32K | needle |
|--------------------------------|------:|------:|-----------:|------------:|--------|
| FN v0.5.0 NVFP4 (PRODUCTION)   | 374.8 | 309.1 | 509.8      | 2.90 s      | 120K ok, ttft 9.1 s |
| FN f6ca037a NVFP4 (rollback)   | 393.5 | 327.1 | 445.7      | 2.92 s      | 120K ok, ttft 9.1 s |
| B1 UD-IQ1_M (Basalt)           |  64.5 |  70.9 |  71.7      | 25.5 s      | 120K ok, ttft 58.5 s |
| B2 UD-IQ2_XXS (Basalt)         |  46.1 |  44.1 |  65.9      | 31.0 s      | 120K ok, ttft 74.3 s |
| B3 NVFP4 (Basalt, n=1)         |  10.3 |   9.8 |  10.6      | 99.6 s      | 120K ok, ttft 253.7 s |
| A 2.00 bpw (Strata)            |  35.5 |  31.1 |  28.8      | 33.8 s      | 24K ok, ttft 26.8 s (ctx 64K)* |

\* Declared asymmetries for A: different engine (no speculative drafting),
needle at 24K because of its 64K context limit. B3 is n=1 (core-only smoke).

## Quality (281 items, greedy temp 0, programmatic graders)

| variant    | total        | core | gsm8k   | mmlu_pro | ifeval | it    |
|------------|--------------|------|---------|----------|--------|-------|
| FN v0.5.0  | 227/281 80.8 | 8/8  | 100/102 | 71/110   | 29/40  | 19/21 |
| FN f6ca    | 226/281 80.4 | 8/8  |  99/102 | 71/110   | 29/40  | 19/21 |
| B1 IQ1_M   | 230/281 81.9 | 7/8  |  97/102 | 79/110   | 30/40  | 17/21 |
| B2 IQ2_XXS | 237/281 84.3 | 7/8  |  98/102 | 83/110   | 31/40  | 18/21 |
| A          | 232/281 82.6 | 6/8  |  99/102 | 81/110   | 29/40  | 17/21 |
| B3 (core)  | 7/8          | 7/8  | —       | —        | —      | —     |

McNemar vs FN v0.5.0: f6ca p=1.0 (1–2 swaps, identical) · B1 p=0.743 ·
A p=0.522 · B2 p=0.154 (25–15, the strongest signal: mmlu_pro +12).

## Perplexity proxy: a verdict on the method, not on the models

The cloze/reconstruction proxy failed with HTTP 404 on the 5 variants of the
first night (bug: missing `model` field in the chat request — fixed and
verified live). Variant A, the only one measured with the fixed code, scored
sim=1.000 on all 4 corpus files (byte-for-byte reconstruction) and bpb_mean
4.373 — exactly the production model's live baseline. With perfect
reconstruction the gzip is of identical text: **bpb is a constant of the
corpus, not of the model.** Conclusion: with that corpus the metric is dead by
construction; it was not re-run on the other variants and was replaced (see
METHODOLOGY rule 8). Never a decision-maker, by specification.

## Verdict

1. **Production stays** on Flash-Next NVFP4 on Basalt v0.5.0. f6ca vs v0.5.0 =
   226 vs 227 with speed inside the noise: the cutover already made was
   neutral-to-positive, confirmed.
2. **DeepSeek-V4.1 does not get in:** the best variant (B2, +10 items, all of
   them on encyclopaedic MMLU-Pro knowledge) is not significant (p=0.154) and
   costs 8× slower decode and 11× slower prefill. B1 is the most usable
   on-demand option. B3 is out for good.
3. **Variant A** sits mid-pack on quality (232/281) but is 2× slower than B1
   (engine without drafting). It changes no verdict.
4. **The suite holds:** no 281/281, spread 80–84%, the mmlu_pro subset is the
   only axis that discriminates. A definitive B2-vs-FN verdict would need a
   larger mmlu_pro (more n on the discriminating axis, not more n everywhere).
5. **Re-evaluation triggers:** more host RAM, or a v4 suite with a harder
   perplexity corpus and an extended mmlu_pro.
