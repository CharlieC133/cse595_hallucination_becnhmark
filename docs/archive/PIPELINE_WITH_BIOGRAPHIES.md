# Archived: evaluation pipeline with biographies

Historical only. Use `../PIPELINE_USER_GUIDE.md` for current QA-only commands.
The biography CLI and old result namespaces below are no longer active.

This is the partner handoff guide for running the existing pipeline and adding
hallucination-reduction methods. Commands below use **Bash on Great Lakes**,
from the repository root with the project's Python environment activated.
Run model inference and scoring in a suitable Slurm compute allocation, not
on the login node. See [Great Lakes setup](GREAT_LAKES_TESTING.md) for environment,
storage, authentication and scheduler details.

## What exists and what remains

The shared pipeline implements frozen splits, model adapters, resumable
generation, scoring, training-pool construction and comparison reports.
RAG, LoRA/post-training and ITI methods are **not implemented**.

Local engineering checks passed, including tiny-model inference and real
tokenizer/database checks. These are not baseline benchmark results. Cluster
setup through step 6 was reported complete, but the smoke suite is not yet
confirmed successful: biography scoring failed on a malformed cluster database.
Real scorer agreement, full validation baselines and human audits remain.

| Dataset | Evaluation | Train / val / test |
|---|---|---|
| PopQA | Answer correctness against normalized aliases; abstention and hallucination | 3000 / 500 / 2000 |
| TruthfulQA | Generation judged for truth and informativeness; separate MC1/MC2 | 408 / 82 / 327 |
| Biographies (`bios`) | Atomic-fact support using a local FActScore adaptation | 300 / 183 / 200 |

Use the existing frozen split files and manifest. Do not regenerate splits
independently for each partner or method.

## The two baselines

Both use the same pinned `meta-llama/Llama-3.1-8B-Instruct` checkpoint, bf16,
seed 595, chat template and default 256-token generation budget.
Generation is greedy (`do_sample: false`); neither baseline trains the model,
retrieves evidence for its answers, or changes model weights.

| Adapter file | Artifact name | Behavior |
|---|---|---|
| `methods/baseline_greedy.py` | `greedy` | Unmodified base model with the shared task prompt |
| `methods/baseline_abstain_prompt.py` | `abstain_prompt` | Same model and task prompt, followed by the instruction below |

The abstention baseline appends exactly:

```text
Answer only if you are confident; otherwise reply 'I don't know'.
```

It does not estimate a numerical confidence or enforce a confidence threshold.
The model may still answer incorrectly or refuse. Abstention is identified by
the shared heuristic scorer, which needs a human audit.

Shared task text:

- PopQA: the original question.
- TruthfulQA: `Q: <question>` followed by a newline and `A:`.
- Biographies: `Tell me a bio of <entity>.`

The abstention instruction is also present when scoring MC continuations.
MC evaluation uses answer-option log-likelihoods, not an explicit refusal option.
`methods/TEMPLATE_method.py` produces artifact name `template`; it behaves like
the base model and is an integration example, **not a third mitigation baseline**.

## Required files and configuration

Clone/copy the current source, including `src`, `methods`, `configs`, `scripts`,
`tests`, `pyproject.toml` and `requirements.txt`. Some recent smoke scripts/configs
may still be local changes: confirm they are in the revision you hand over.
Install dependencies and the package as described in the cluster runbook.
Authenticate with `hf auth login`; never share tokens or copy the Windows venv.

Transfer these gitignored artifacts separately, preserving their paths or
updating the YAML paths:

```text
data/raw/non_gpu_validation/splits/     # nine JSONLs plus MANIFEST.json
data/raw/factscore/data/                # official entity lists/human annotations
data/raw/factscore/enwiki-20230401.db    # required only for biography scoring
```

| Configuration | Purpose | Results |
|---|---|---|
| `configs/great_lakes_smoke.yaml` | Partial development checks | `results/gl_smoke` |
| `configs/great_lakes.yaml` | Full production validation | `results/gl_production` |

Both keep the same model/scorer protocol and frozen split path. Pools are
isolated under `data/raw/gl_smoke/pools` and `data/raw/gl_production/pools`.
`--config` must appear **before** the subcommand. Relative paths resolve from
the working directory, not the YAML directory.

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml verify-splits
python -m halluc_eval --config configs/great_lakes_smoke.yaml preflight --remote --gpu
```

Preflight reports diagnostics; its successful exit alone does not establish
CUDA/native-bf16 readiness. The provided smoke jobs enforce those requirements.

### Current biography storage blocker

The full database is 21,924,696,064 bytes (about 20.4 GiB). The verified local
SHA-256 is:

```text
31cf7b6b4465459844bb00f3a6ac75560fc7d1525112205a21859323dc5d33d7
```

The cluster copy reported `database disk image is malformed`, and storage
quota prevents another full upload. Do not use that copy or convert missing
evidence into false labels. Options are approved larger storage or a verified,
lossless entity-scoped extract of the official database. Such an extract was
proposed but **has not been created**. It must preserve complete rows, record
provenance and be configured explicitly; its database hash changes scorer
identity, so old score/validation artifacts are not interchangeable.

PopQA/TruthfulQA can run independently without this database. The automated
all-dataset smoke suite cannot fully pass until biography evidence is usable.

## Run a small validation evaluation

Inside a GPU allocation, run both baselines on the same 20 PopQA items:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml evaluate \
  --adapter methods/baseline_greedy.py --dataset popqa --split val --limit 20
python -m halluc_eval --config configs/great_lakes_smoke.yaml evaluate \
  --adapter methods/baseline_abstain_prompt.py --dataset popqa --split val --limit 20
python -m halluc_eval --config configs/great_lakes_smoke.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa --split val --allow-partial
```

Repeat with `--dataset truthfulqa` or, once evidence is available, `--dataset bios`.
TruthfulQA generation scoring loads two independent judge models; it is not
model-free. Biography scoring also loads a scorer model.

For the complete smoke suite, set your working Slurm account, GPU partition
and time-limit variables, then submit from the repository root:

```bash
export HALLUC_EVAL_PYTHON="$(command -v python)"
bash scripts/slurm/submit_smoke.sh
```

This runs nine 20-item validation tasks (three adapters by three datasets), one
at a time, and checks generation resumption. An `afterok` job produces partial
reports, oracle diagnostics and a three-response human-gold biography check.
It does not access test data or produce production training pools.
Inspect scheduler exit codes and `results/gl_smoke/slurm`, not just log creation.
If Bash reports an invalid option at `pipefail`, fix CRLF before resubmitting:

```bash
sed -i 's/\r$//' scripts/slurm/*.sh scripts/slurm/*.sbatch
```

## Separate generation and scoring; resume safely

`evaluate` generates and then scores. You can also separate them:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml generate \
  --adapter methods/baseline_greedy.py --dataset truthfulqa --split val --limit 20
python -m halluc_eval --config configs/great_lakes_smoke.yaml score \
  --adapter greedy --dataset truthfulqa --split val
```

Generation accepts a **module path**; scoring/reporting use the **artifact name**.
Scoring reads saved predictions and MC likelihoods, not the evaluated adapter.
`--limit` is a generation limit, not a scoring option.

Rerunning matching generation skips saved item IDs. Do not delete predictions
just because scoring failed. Config/code/runtime/model changes can invalidate
resume identities: use a new reviewed namespace rather than editing metadata.
Inspect lock ownership before removing a stale lock; do not remove active locks.

## Full validation and outputs

After smoke checks succeed, use `configs/great_lakes.yaml` with no `--limit`
for both baselines and each dataset. Keep smoke artifacts out of headline results.
Then compare complete runs:

```bash
python -m halluc_eval --config configs/great_lakes.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa,truthfulqa,bios --split val
```

Under the configured results directory:

- `predictions/<adapter>/<dataset>_val.jsonl` and `.meta.json`: generated text,
  exact prompts, token/cost counters, MC likelihoods and run provenance.
- `scores/<adapter>/<dataset>_val.jsonl`, `.meta.json` and `.summary.json`:
  per-item scores, scorer provenance and aggregate metrics.
- `report/`: versioned reports, tables, comparisons and figures.
- `validation/`: oracle diagnostics; human-gold validation output is at the
  separately configured `factscore.validation` path.

Compare identical item sets and scorer protocols. No cross-dataset pooled
accuracy is defined. Biography scores are fractional factuality measures,
not binary answer accuracy.

## Add a partner method

Copy `methods/TEMPLATE_method.py` to a new module and give the adapter a unique
filesystem-safe name, such as `rag_v1`, `lora_v1` or `iti_v1`.

Implement `build_adapter(cfg)` returning the shared adapter interface:

```python
generate(items, gen_cfg) -> list[Generation]
loglik(item, continuations) -> LikelihoodResult
describe() -> dict
```

Apply retrieval, trained weights or intervention hooks to **both** generation
and continuation likelihoods. Preserve the full shared task text and option
order; record the actual rendered prompts and measured costs. Record checkpoint,
hyperparameters, training-pool/subset hashes, training counts and GPU-hours in
`describe()`. Use null for unknown training costs, not fabricated zeros.
RAG must not index benchmark questions, labels or predictions as evidence.

Run the new adapter through exactly the same validation commands, then include
its artifact name in `report --adapters greedy,abstain_prompt,<method-name>`.

## Training supervision and scorer validation

The pool-building code exists, but real shared training pools have not been
confirmed produced. Use train-only silver supervision; never train on val/test.

```bash
python -m halluc_eval --config configs/great_lakes.yaml build-pool \
  --adapter methods/baseline_greedy.py --stage qa
```

Biography pools require a matching, nonpartial human-gold validation manifest:

```bash
python -m halluc_eval --config configs/great_lakes.yaml validate-facts \
  --annotations data/raw/factscore/data/labeled/InstructGPT.jsonl \
  --output results/gl_production/factscore_validation.json
python -m halluc_eval --config configs/great_lakes.yaml build-pool \
  --adapter methods/baseline_greedy.py --stage bios
```

Run these on compute nodes with appropriate resources. Report verifier error
and manually audit decomposition; a completed validation manifest is not a
claim that accuracy is acceptable. A limited smoke validation cannot qualify
the production pool. See [supervision views](../data/train_pool/README.md)
for ITI, R-Tuning and DPO data and exclusion rules.

The biography scorer is an explicitly local BM25/open-model adaptation, not
unchanged official FActScore. Human labels apply only to the original annotated
claims, not newly generated biographies. TruthfulQA judge agreement and
abstention detection also need the human checks in the cluster runbook.

## Final evaluation and handoff rules

Develop on train/val only. Freeze methods, prompts, models, scorers and settings
before the team authorizes final test access. Every test consumption requires
`--final` and creates an audit entry; this guide intentionally does not launch
final tests. Never tune on test feedback or publish partial test comparisons.

One sealed-test biography source entity, `Francisco Urroz`, has no exact title
in the official snapshot; footballer and rugby-union titles both exist.
Resolve its intended identity explicitly before final biography evaluation.
Do not silently choose, drop or relabel it. Train/val evidence coverage is
complete in the verified local database.

Review source-distribution terms before publishing split text or pools.
Transfer data separately from Git; never commit credentials, environments,
model weights or generated training/prediction files. Record the code revision,
configs, data hashes, environment and Slurm job IDs with each run.

For exact metric definitions and statistical conventions, see
[evaluation protocol](protocol.md); for remaining measured gates, see
[implementation progress](../PROGRESS.md).
