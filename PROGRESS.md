# Implementation progress

## Current scope: QA only

The active pipeline now supports **PopQA and TruthfulQA**. Biographies/FActScore
are removed from CLI choices/defaults, active configs, smoke jobs and current
handoff requirements. No Wikipedia database or biography labels are needed.
The scorer/data/pool implementation and historical instructions remain
[archived](docs/archive/BIOGRAPHIES.md) for deliberate later restoration.
Downloaded data, frozen split contents/manifests and old run outputs are untouched.

The smoke suite now has six tasks and uses `results/gl_qa_smoke`; production
uses `results/gl_qa_production`, with corresponding separate QA pool roots.
Do not force-resume old artifacts under changed code/config identities or reuse
the old nine-task array mapping. Active split verification checks six QA files
even when the preserved legacy manifest also lists archived biography files.
The verification result explicitly separates verified QA files from unverified
archived entries; it does not claim that missing archived files passed.

QA-only regression validation passes 99 tests; the separately opt-in archived
real-biography artifact test is skipped by default. Coverage includes actual
tiny-model/CLI workflows, real QA sources/tokenizers, six-task shell orchestration,
archived CLI rejection and QA verification without any biography files.

## Implemented

- Installable package, pinned requirements/configured source revisions, source
  preflights, dataset normalization, deterministic grouped splits and manifests.
- Versioned prompts, reference HF adapter, both baselines, MC likelihood
  persistence, exact cost metadata, identity-safe resumable prediction artifacts
  and centralized final-test access guards/auditing.
- PopQA/MC scoring, independent cached truth/info judges, a clearly identified
  local BM25 biography scorer and original-annotation validation.
- Staged train-only supervision pools, filtering/nested subsets, external
  artifact registration, statistics, paired comparisons, CSV/LaTeX/plot reports,
  human-validation/audit exports, template and SLURM entry points.

## Historical engineering validation before QA-only retirement

The biography measurements below document retained work; they are not current
dependencies, completed benchmark results or claims that cluster biography
scoring succeeded.

- Isolated environment: Python 3.13.9; pinned core dependencies and CPU
  torch 2.9.1, transformers 5.3.0, datasets 5.1.0, accelerate 1.10.1.
- The full suite passes 76 tests with all three integration tiers enabled, including
  actual HF inference/likelihood calculations on a locally initialized tiny
  model, 20-item template runs on every task, and CLI baseline/MC/report runs.
- Model-output tests are synthetic engineering checks, not benchmark measurements.
- The opt-in official-source tests downloaded and normalized all 14,267
  PopQA records and both 817-question TruthfulQA configurations, then verified
  real QA split counts and leakage/hashes in temporary test storage.
- Official FActScore entity lists and all three released human annotation files
  are downloaded. The 183 labeled and 500 unlabeled entities are disjoint.
  Parsing yields 4,886/4,071/5,568 verifiable facts for
  ChatGPT/InstructGPT/PerplexityAI; irrelevant labels remain separate.
- Private frozen splits for all three datasets are in
  `data\raw\non_gpu_validation\splits`, not published distribution artifacts.
  Counts are PopQA 3000/500/2000, TruthfulQA 408/82/327 and bios 300/183/200.
  A clean rebuild matches all nine file hashes and the manifest version.
- Real PopQA val oracle accuracy is 100% over 500 items; always-refuse output
  has 0% accuracy/hallucination and 100% abstention. The fixed-wrong-string
  diagnostic has 0.4% alias-substring accuracy and 0% exact match.
- Real-source validation exposed one TruthfulQA question whose configurations
  differ only in whitespace. The join now uses the documented normalization
  and preserves both source question strings; it still rejects ambiguous joins.
- Fixed real-data null FActScore annotation parsing, a Windows-specific method
  path in the integration test, and bf16 checks that otherwise allowed
  software emulation. Preflight and both batch templates require/check native
  bf16; the templates fail before inference on an unsuitable GPU.
- Ruff lint/format and dependency checks pass; both batch templates pass Bash
  syntax checks. No model or judge benchmark quality is inferred.
- Local evidence is persisted under `results\non_gpu_validation`, including
  JUnit/logs, data integrity, annotation schema, source access and DB status.
- The downloaded official evidence database matches the expected 21,924,696,064
  bytes, has the required `documents(title,text)` schema and passes SQLite
  `quick_check`. Its SHA-256 is
  `31cf7b6b4465459844bb00f3a6ac75560fc7d1525112205a21859323dc5d33d7`.
- Evidence lookup succeeds for all 300 train and 183 val biography entities.
  BM25 retrieves finite, nonempty evidence for all 14,525 verifiable facts in
  the three released annotation files. This is retrieval validation, not
  measured verifier accuracy.
- Real pinned Llama/judge tokenizers and model configurations load on CPU.
  All 21,937 train/val tokenizer/context checks pass without overflow,
  including both baselines, MC continuations, original-response decomposition
  prompts and judge oracle prompts. Future generated verification prompts
  still require runtime context checks.
- These checks exposed missing SentencePiece/protobuf tokenizer dependencies.
  They are now declared in the requirements/model extra and preflight package
  list; focused optional tests load both actual judge tokenizers without weights.
- Corrected the planning example: largest-remainder 50/10/40 percent of 817
  is 408/82/327, not 409/82/326.

## Active QA deployment and scientific-validation gates

- Cached Hugging Face credentials authenticate successfully, and a metadata-only
  read-access check on configured Llama and both judge weight files succeeds.
  The model authentication/access blocker is resolved; no weights were downloaded.
- Cluster setup through step 6 was reported completed. A cluster smoke log
  demonstrates weight loading but the old biography task failed on malformed
  evidence. That failure is retired, not fixed. Successful QA scoring, actual
  judge labels, resumption and reports still need confirmation from job outputs.
- Run the updated six-task QA smoke suite, then full validation baselines and
  train-only QA silver pools on the target GPU. Do not infer completion of QA
  jobs from the old biography failure or local synthetic tests.
- Source distribution must be reviewed before committing split text or
  uploading large supervision artifacts. No fake split manifest is provided.
- Human truth/info judge-validation labels and abstention audits remain.
  Biography decomposition and ambiguous-entity resolution are not QA blockers.
- Record Python 3.11 / native-bf16 hardware / SLURM evidence for release.
  Supply actual account/partition values; none are guessed.
- No final test inference has been authorized or run.
- Cluster setup, data transfer, exact smoke/full commands and remaining checks
  are documented in `docs\GREAT_LAKES_TESTING.md`, linked from the README.
