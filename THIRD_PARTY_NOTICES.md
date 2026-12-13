# Third-party notices

The files in `bench/subsets/` contain small, deterministically sampled
excerpts of public benchmark datasets, reformatted as tasks for this harness
(an answer-format instruction is appended to some prompts). They remain under
their original licenses:

| file | source dataset | license |
|------|----------------|---------|
| `bench/subsets/gsm8k_mini.json` | GSM8K (`openai/gsm8k`, test split) | MIT |
| `bench/subsets/mmlu_pro_mini.json` | MMLU-Pro (`TIGER-Lab/MMLU-Pro`, test split) | MIT |
| `bench/subsets/ifeval_mini.json` | IFEval (`google/IFEval`, train split) | Apache-2.0 |

The held-out items written for this benchmark (core tasks, Italian-language
items, perplexity corpora) are not included in this snapshot.
