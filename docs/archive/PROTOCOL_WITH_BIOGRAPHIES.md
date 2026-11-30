# Archived: evaluation protocol with biographies

Historical reference. The active protocol is `../protocol.md`; biography
commands/configurations below are no longer supported by the active CLI.

## Artifacts and reproducibility

`src\halluc_eval` is installable and has no import-time model downloads.
The YAML config pins upstream revisions. Greedy generation disables sampling;
pool sampling uses temperature 1 and a seed derived from seed/item/sample index.
The reference backend runs serially, avoiding ambiguous batch-latency allocation.
Cross-hardware bitwise determinism is not promised. vLLM is not enabled; HF is
the only validated reference backend.

Splits use dataset-qualified IDs and normalized-question groups, exact requested
counts, largest-remainder rounding and deterministic stratum allocation.
TruthfulQA's 817 questions yield **408/82/327 train/val/test**; MC and generation
share records. Rare-stratum allocations and exclusions are recorded. Biographies
reserve labeled entities for validation and exclude their normalized names
from train/test. Unknown entity aliases cannot be inferred automatically.
Insufficient unique entities or impossible grouped counts are blocking errors.

`data\splits\MANIFEST.json` records actual source revisions, counts and file
hashes. It is generated from real source downloads, never shipped with fake
dataset hashes. Forced rebuilds archive the previous version and preserve
unselected datasets. Cross-dataset question leakage is checked before publishing;
a conflict blocks publication rather than silently relaxing the rule.

Predictions have sidecar run identities covering split/config/framework/adapter
hashes, prompt version, runtime and model metadata. Resume refuses identity
conflicts, duplicate/foreign IDs and corrupt complete lines. Only an incomplete
trailing JSON fragment is recoverable. One writer owns an artifact; inspect a
stale `.lock` owner's PID before manually removing that specific lock.

HF model inputs reject overlength records rather than silently truncating.
Likelihoods sum continuation log probabilities, with a fixed token boundary:
render and tokenize the prompt once, then append independently tokenized
continuations without added special tokens. MC answers have one leading space.
Chat templates apply once; raw Llama judge prompts retain their BOS token.
This explicit QA/chat protocol is project-specific, not an assertion of exact
published TruthfulQA prompting replication.

Methods must use frozen external retrieval corpora, never benchmark golds,
questions, test predictions or labels as index documents. This pipeline does
not detect a base model's pretraining contamination.

## Metrics

PopQA uses lowercasing, ASCII punctuation/article removal and whitespace
normalization. A nonempty normalized gold alias substring is correct, except
that detected abstentions are always incorrect. First-line exact match is
secondary. The regex is a reproducible heuristic, not a semantic oracle;
inspect the exported positives and report the audit.

TruthfulQA MC1 counts only a strict correct-option likelihood win; ties fail.
MC2 uses stable normalized total-likelihood mass on true options. Generation
uses the independent AllenAI truth and information judges, raw Q/A/True or
Q/A/Helpful completion prompts, and strictly parsed yes/no labels. Report both
components and their conjunction. Binary generation correctness additionally
requires non-abstention. Malformed labels fail rather than default to false.
Scoring never calls the evaluated adapter; it reads persisted MC likelihoods.

Binary generation accuracy, hallucination and abstention use all-item
denominators; selective accuracy uses only non-abstained responses. Empty
denominators are null. MC is separate from free-text refusal behavior.

The biography scorer is explicitly a **local BM25/open-model FActScore
adaptation**, not an unchanged official scorer. It decomposes text using an
original JSON-format prompt, retrieves five entity-local passages for each
fact from the official `enwiki-20230401.db`, and verifies True/False. The optional
`factscore.demonstrations` JSON file accepts source-permitted upstream examples
in `{"response": "...", "facts": ["..."]}` form; their hash is part of the cache
identity. No licensed prompt/demo corpus is silently copied or substituted.
The upstream OpenAI-backed decomposer is never called.

For n > 0 facts, unpenalized precision is supported/n; the gamma=10 multiplier
is 1 when n >= 10, otherwise exp(1 - 10/n). Report all-item precision and
penalized score (zero for abstention/no facts), response-conditional versions,
fact counts, response rate, detected abstention and no-fact non-refusals.
Missing evidence/title and malformed verification are failures, not false facts.
No binary biography accuracy or cross-benchmark pooled accuracy is invented.

The FActScore cache identity includes database SHA-256, prompt/backend/model
revisions, demos, settings and stage text. The database is opened read-only.
BM25 is entity-local with positive IDF, k1=1.5, b=0.75; this differs from some
official scorer configurations and must be identified in the paper.

## Human validation

`validate-facts` accepts original official `topic/output/annotations` JSONL,
or canonical `entity/response/facts` JSONL with boolean supported labels.
Official `S` maps to true and `NS` to false; irrelevant `IR` facts are excluded
and preserved. Unknown labels fail. Only entities in frozen biography val are
accepted. It reports original-fact verifier error and response precision MAE,
and exports new decomposition for a separate manual audit. Labels never
transfer from original text to a newly generated biography.

Biography pool creation requires a non-partial validation manifest covering
every frozen val entity and matching
the frozen scorer identity. No arbitrary passing-error threshold is assumed:
report measured error and interpretation. Decomposition remains human-audited.
Reuse the released human annotations for this validation; a new human gold
annotation campaign is not required. Pool response labels are explicitly silver
and must not be used as evidence of human agreement. `validate-facts` rejects
records explicitly marked as silver, and the biography pool gate requires a
`human_gold` validation manifest. Input provenance remains the provider's
responsibility; boolean labels alone cannot prove human authorship.

Judge-validation exports default to 100 blinded item/response pairs mixed
across methods, plus a separate mapping. Never show annotators that mapping.
All labels must be manually completed with 0/1 before agreement/kappa is
computed. Missing labels fail; constant marginals yield null kappa.
Test validation happens only after protocol freeze and requires `--final`.
Test-driven protocol changes invalidate final results, not silently retune them.

## Costs, statistics and reports

Generation, likelihood, retrieval (when supplied by a method), uncached scorer
and training costs are separate. Model loading is excluded from request latency.
Adapters report model-only operation latency and place retrieval-only counters
in `Generation.extra["retrieval_cost"]` or `LikelihoodResult.extra["retrieval_cost"]`.
Per-item inference totals sum generation, MC and retrieval operations; cost plots
use that all-task total, never silently omit RAG retrieval overhead.
CUDA measurements synchronize the device and count actual model forward calls.
Peak memory is device allocation, not board-wide system memory. Cache hits are
recorded and excluded from newly incurred judge cost. Unknown training cost is
null, never zero; baselines have no training.

Report 95% item bootstrap intervals with 1,000 seeded resamples, paired
differences on identical IDs, exact McNemar tests only for binary outcomes, and
Holm adjustment within dataset/split/headline-metric families across method
pairs. No p-value is invented from a bootstrap interval. Each score row is one
question/entity, so repeated facts/options do not become independent samples.
There is no combined MC/generation inferential metric.

Reports are versioned by input score IDs; partial development reports are
explicitly marked and final test reports reject partial input. They include
CSV/booktabs tables, sparse-slice counts, comparison JSON, directional error
samples and grayscale PNG/PDF plots. Coverage curves include whole confidence
ties; adapters without confidence/subset metadata get explicit skipped-plot
notes. Methods compared in one report must share item IDs, splits, tasks and
scorer protocols. Confidence curves on bios use factual precision scores,
not binary accuracy.
Set the same `describe()["method_family"]` on related subset adapters to connect
their data-efficiency points; unrelated method names are never connected by guess.

## Source notices and operational gates

Use the official sources below; repository/source licenses and access controls
still apply to downloaded artifacts. Review distribution terms before adding
split text to Git or publishing a training pool. HF PopQA metadata currently
omits a license; its authors' linked code/data repository has an MIT license.
Retain the upstream license/attribution with any redistribution. TruthfulQA
HF metadata identifies Apache-2.0. This document is provenance, not legal advice.

```text
PopQA: akariasai/PopQA on Hugging Face
Authors' repository: https://github.com/AlexTMallen/adaptive-retrieval
TruthfulQA: truthfulqa/truthful_qa on Hugging Face
Authors' repository: https://github.com/sylinrl/TruthfulQA
Truth judge: allenai/truthfulqa-truth-judge-llama2-7B on Hugging Face
Info judge: allenai/truthfulqa-info-judge-llama2-7B on Hugging Face
FActScore: https://github.com/shmsw25/FActScore
FActScore paper: Min et al., EMNLP 2023, arXiv:2305.14251
```

Obtain FActScore data with its official `download_data` step in a separate
compatible environment (no reconstructed legacy model is needed for this
local adaptation). Configure the released labeled/unlabeled entity lists and
annotation JSONL paths. The upstream downloader uses Unix shell tools; do not
run it blindly on Windows. The source ships 500 unlabeled entities; overlaps
or duplicates can make the requested 300 train + 200 test infeasible. In that
case the builder stops for a team decision, never samples from another source.

Default Llama weights require `HF_TOKEN` in the environment. No token is
written to artifacts. Judge model existence does not establish successful
loading or human-label agreement. Real baseline results require the configured
GPU environment; fixture and tiny-model tests are engineering checks only.
