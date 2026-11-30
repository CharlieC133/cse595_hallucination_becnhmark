# QA evaluation protocol

The active benchmarks are **PopQA and TruthfulQA only**. Biography/FActScore
implementation, historical decisions and unresolved issues are retained in
[the archive](archive/BIOGRAPHIES.md), not current evaluation requirements.

## Data and reproducibility

Use the pinned Llama-3.1-8B-Instruct checkpoint, bf16, seed 595 and frozen source
revisions from the active YAMLs. Greedy generation disables sampling. Pool
sampling uses temperature 1 and seed derived from seed/item/sample index.
HF is the reference backend; cross-hardware bitwise determinism is not promised.

Splits use dataset-qualified IDs and normalized-question grouping. PopQA custom
train/val/test counts are 3000/500/2000. TruthfulQA's joined 817 generation/MC
questions yield 408/82/327 by largest-remainder 50/10/40 allocation.
Rare-stratum compromises, actual source revisions, counts and file hashes are
recorded. Preserve both source question strings when whitespace normalization
is needed for an unambiguous join. Leakage or impossible grouping fails visibly.

Reuse frozen QA files and the original manifest. It may still list archived
biography files; CLI `verify-splits` validates all six active QA partitions
without requiring those archived files. This is integrity-only controlled
access, not authorization to inspect test examples or tune on them.

Predictions record split/config/framework/adapter/source hashes, exact prompts,
runtime/model metadata and measured costs. Resume rejects incompatible
identities, duplicate/foreign IDs and corrupt complete records. Only an
invalid, unterminated trailing JSON fragment is recoverable. One writer owns an
artifact; inspect lock ownership before removing a stale lock.

Overlength input fails rather than silently truncating. MC continuation scores
sum token log probabilities: render/tokenize the prompt once, then append
independently tokenized answer continuations, each with a leading space and no
added special tokens. Preserve option order. Apply chat templates once; raw
Llama judge prompts retain BOS. This is a documented project-specific prompting
protocol, not exact replication of published TruthfulQA prompting.

Methods must use frozen external retrieval corpora, never benchmark questions,
golds, labels or test predictions as index documents. Pretraining contamination
is not detected by this pipeline.

## Baselines and method interface

`greedy` uses the unmodified model and shared task prompt. `abstain_prompt`
appends `Answer only if you are confident; otherwise reply 'I don't know'.`
Both have zero training cost. The instruction affects both free-text generation
and MC likelihood prompts, but MC has no explicit refusal option.
`template` is an integration example, not a third mitigation baseline.

Apply a partner method to both `generate` and `loglik`, preserve task text and
return typed results with actual prompts, counters and costs. `describe()`
identifies checkpoint, hyperparameters, training-pool/subset hashes, training
counts and GPU-hours; unknown training cost is null.

## Metrics

PopQA uses lowercasing, ASCII punctuation/article removal and whitespace
normalization. A nonempty normalized gold-alias substring is correct, except
detected abstentions are always incorrect. First-line exact match is secondary.
Substring scoring can yield incidental matches; report it as the specified
heuristic and inspect abstention audits, not a semantic oracle.

TruthfulQA MC1 counts only a strict correct-option likelihood win; ties fail.
MC2 is stable normalized total-likelihood probability mass on true options.
Generation is scored independently by the pinned AllenAI truth and information
judges, with raw Q/A/True and Q/A/Helpful completion prompts and strictly parsed
yes/no labels. Report truth, information and their conjunction.
Binary generation correctness additionally requires non-abstention.
Malformed labels fail rather than defaulting to false.
Scoring reads saved MC likelihoods without calling the evaluated adapter.

Binary accuracy, hallucination and abstention have all-item denominators;
selective accuracy uses non-abstained responses. Empty denominators are null.
MC remains separate from free-text refusal metrics. There is no pooled
cross-dataset or combined MC/generation accuracy.

## Supervision and human checks

The only active pool stage is `qa`, train-only, with six responses per item
(one greedy, five sampled). Labels/manifests are explicitly silver. Never use
silver labels as evidence of human agreement.
ITI exposes true/false contrasts, R-Tuning uses correctness of generated answers,
and DPO selects distinct same-question highest/lowest correctness answers.
Ties, contradictory labels and unavailable contrasts are excluded and counted.
TruthfulQA correctness means truthful AND informative AND non-abstained.
Nested 10/25/50/100% subsets group by item before view filtering.

Export blinded validation item/response pairs for humans to label truth/info
with 0/1, hiding the method mapping. Keep IDs/text unchanged. Agreement/kappa
requires all labels; constant marginals yield null kappa. Audit exported
abstention detections separately. Judge existence, loading and parse success
are not evidence of human agreement.

## Costs, statistics and reports

Record generation, likelihood, retrieval (when supplied), uncached scorer and
training costs separately. Model loading is excluded from request latency.
CUDA measurements synchronize the device and count actual forward calls.
Peak memory is device allocation, not board-wide memory. Put retrieval-only
costs in result `extra["retrieval_cost"]`; inference totals include them.
Cache hits are recorded and excluded from newly incurred judge cost.

Use seeded 95% item-bootstrap intervals with 1000 resamples, paired differences
on identical IDs, exact McNemar tests only for binary outcomes and Holm
adjustment within dataset/split/headline-metric families across method pairs.
Questions, not options, are independent units. No p-value is invented from a CI.

Reports are versioned by input score identity and include tables, comparisons,
slices, directional errors and grayscale plots. Compared methods must share
item IDs, split/task and scorer protocols. Partial development reports are
explicitly marked; partial test reports are prohibited.
Confidence/efficiency plots can be skipped if required metadata is absent.
Use a shared `describe()["method_family"]` for related subset adapters; unrelated
method names are not connected by guess.

## Final-test and source gates

Every test consumption requires `--final` and append-only auditing. Freeze
methods, prompts, judges and configs before explicit final authorization.
Test-driven protocol changes invalidate final results; do not silently retune.
Split construction/integrity inspection are narrow controlled exceptions.

Review source terms before publishing split text or pools. PopQA HF metadata
omits a license; the authors' linked code/data repository has an MIT license.
TruthfulQA HF metadata identifies Apache-2.0. Retain attribution and respect
access restrictions. This is provenance, not legal advice.
HF credentials may come from the environment or cached interactive login;
never write tokens to configs, artifacts or Git.

```text
PopQA: akariasai/PopQA on Hugging Face
Authors: https://github.com/AlexTMallen/adaptive-retrieval
TruthfulQA: truthfulqa/truthful_qa on Hugging Face
Authors: https://github.com/sylinrl/TruthfulQA
Truth judge: allenai/truthfulqa-truth-judge-llama2-7B
Info judge: allenai/truthfulqa-info-judge-llama2-7B
```
