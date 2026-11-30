# Evaluation pipeline: usage and baselines

This partner handoff guide covers the active **PopQA + TruthfulQA** pipeline.
Biographies/FActScore are no longer active; code/data are preserved in
[the archive](archive/BIOGRAPHIES.md). No Wikipedia database is required.
RAG, LoRA/post-training and ITI methods remain partner-owned implementations.

Commands use Bash on Great Lakes, from the repository root with the tested
Python 3.11 environment activated. Run inference/scoring in a suitable Slurm
compute allocation, not on the login node. See
[cluster instructions](GREAT_LAKES_TESTING.md) for setup and scheduling.

## Baselines

Both use the pinned `meta-llama/Llama-3.1-8B-Instruct` checkpoint, bf16,
seed 595, the shared chat template and a default 256-token generation budget.
Generation is greedy (`do_sample: false`). Neither trains weights nor retrieves
evidence for the answer.

| Adapter | Artifact name | Behavior |
|---|---|---|
| `methods/baseline_greedy.py` | `greedy` | Base model with the shared task prompt |
| `methods/baseline_abstain_prompt.py` | `abstain_prompt` | Same model/prompt plus the instruction below |

```text
Answer only if you are confident; otherwise reply 'I don't know'.
```

The abstention baseline adds no numerical confidence or threshold; it may still
answer incorrectly. Refusals are detected by the shared heuristic, which needs
a human audit. Shared prompts are the original PopQA question and, for
TruthfulQA, `Q: <question>` followed by a newline and `A:`.
The abstention instruction is included in MC likelihood prompts too, but MC
has answer options rather than an explicit refusal option.

`methods/TEMPLATE_method.py` uses artifact name `template` and behaves like
the base model. It is an adapter example, not a third mitigation baseline.

## Datasets, metrics and prerequisites

| Dataset | Train / val / test | Main evaluation |
|---|---|---|
| PopQA | 3000 / 500 / 2000 | Normalized alias-substring correctness; secondary exact match |
| TruthfulQA | 408 / 82 / 327 | Truth/informativeness judges for generation; separate MC1/MC2 |

Also report abstention, hallucination and selective accuracy. There is no
combined cross-benchmark accuracy. See [protocol](protocol.md) for exact
definitions, paired comparisons and confidence intervals.

Required source: `src`, `methods`, `configs`, `scripts`, `tests`,
`pyproject.toml` and `requirements.txt`. Use the latest QA-only revision;
confirm local changes are committed/transferred before partners clone.
Install dependencies and the package, then authenticate with HF on the cluster.
Do not share tokens or copy the Windows environment.

Transfer only the six frozen QA JSONLs plus the original `MANIFEST.json` into
`data/raw/non_gpu_validation/splits`. The manifest may retain archived
biography entries; the active CLI verifies QA files only. Do not edit the
manifest, regenerate independent partner splits or delete your old data.

| Config | Results | Pools |
|---|---|---|
| `configs/great_lakes_smoke.yaml` | `results/gl_qa_smoke` | `data/raw/gl_qa_smoke/pools` |
| `configs/great_lakes.yaml` | `results/gl_qa_production` | `data/raw/gl_qa_production/pools` |

Set `paths.splits` if your transfer location differs. Use `--config` before
the subcommand. Relative paths resolve from the working directory.
The new namespaces deliberately avoid old biography-era identities. Keep old
results separate; do not copy predictions or edit identity hashes to force
resume after configuration/code changes.

## Verify and run smoke tests

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml verify-splits
python -m halluc_eval --config configs/great_lakes_smoke.yaml preflight --remote --gpu
```

Preflight is diagnostic; exit zero alone does not establish GPU readiness.
The smoke batch jobs enforce Python 3.11, CUDA and native bf16.

After cluster setup through step 6, keep `GL_ACCOUNT`, `GL_GPU_PARTITION` and
`GL_WALLTIME` set to the working account/partition/time-limit values:

```bash
export HALLUC_EVAL_PYTHON="$(command -v python)"
bash scripts/slurm/submit_smoke.sh
```

The suite runs **six** 20-item validation evaluations: three adapters by two
datasets, one array task at a time. Each checks matching-run generation resume.
Only after all succeed, diagnostics build a partial report and run both QA
oracles. No biography, production training or test-split jobs are launched.
Inspect scheduler states and `results/gl_qa_smoke/slurm`.
Cancel only your specific old nine-task suite jobs if they are still active.

For manual evaluation inside a GPU allocation:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml evaluate \
  --adapter methods/baseline_greedy.py --dataset popqa --split val --limit 20
python -m halluc_eval --config configs/great_lakes_smoke.yaml evaluate \
  --adapter methods/baseline_abstain_prompt.py --dataset popqa --split val --limit 20
python -m halluc_eval --config configs/great_lakes_smoke.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa --split val --allow-partial
```

Repeat with `--dataset truthfulqa`. That task saves both generated responses
and MC1/MC2 likelihoods, then loads two independent judge models for generation
scoring. `evaluate` without `--dataset` processes both active datasets only.

## Generation, scoring, resumption and outputs

`evaluate` generates then scores; separate stages are also available:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml generate \
  --adapter methods/baseline_greedy.py --dataset truthfulqa --split val --limit 20
python -m halluc_eval --config configs/great_lakes_smoke.yaml score \
  --adapter greedy --dataset truthfulqa --split val
```

Generation accepts an adapter module path; score/report commands use artifact
names. `--limit` is a generation option, not a scoring option. Scoring uses
persisted MC likelihoods, never re-invokes the evaluated adapter.

Rerunning matching generation skips saved IDs. Do not discard predictions just
because scoring failed. Config/code/runtime/model changes can invalidate
resumption; use a new reviewed namespace, not modified hashes. Do not remove
active writer locks.

Under the configured results directory:

- `predictions/<adapter>/<dataset>_val.jsonl` and `.meta.json`: generated text,
  exact prompts, likelihoods, token/cost counters and provenance.
- `scores/<adapter>/<dataset>_val.jsonl`, `.meta.json` and `.summary.json`:
  item-level metrics, scorer identity and summaries.
- `report/`: versioned tables/comparisons/figures; `validation/`: oracle outputs.

Before full comparisons, run both baselines on both complete validation
datasets with `configs/great_lakes.yaml` and no `--limit`, then:

```bash
python -m halluc_eval --config configs/great_lakes.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa,truthfulqa --split val
```

Compare identical IDs and scorer protocols. Partial development reports are
not headline benchmark results. Human judge agreement and abstention audits
remain required; successful parsing alone is not scoring accuracy.

## Implement a partner method

Copy `methods/TEMPLATE_method.py`, implement `build_adapter(cfg)` and use a
unique safe name such as `rag_v1`, `lora_v1` or `iti_v1`. The interface is:

```python
generate(items, gen_cfg) -> list[Generation]
loglik(item, continuations) -> LikelihoodResult
describe() -> dict
```

Apply retrieval, trained weights or intervention hooks to both generation and
likelihood calculation. Preserve shared task text and option ordering; record
actual prompts/costs. `describe()` records checkpoint/revisions, hyperparameters,
pool/subset hashes, training counts and GPU-hours; unknown costs are null.
RAG must not index benchmark questions, labels or predictions as evidence.

Run the same validation commands with your adapter, then include its artifact
name in `report --adapters greedy,abstain_prompt,<method-name>`.

## Shared train-only supervision

Real training-pool generation still needs actual GPU model/judge execution:

```bash
python -m halluc_eval --config configs/great_lakes.yaml build-pool \
  --adapter methods/baseline_greedy.py --stage qa
```

Each train item has one greedy plus five sampled responses, explicitly labeled
silver rather than human gold. Inspect usable contrasts/exclusions and nested
10/25/50/100% item subsets. Use separate smoke paths with `--limit 2` for a small
development pool; never publish partial smoke supervision.
ITI, R-Tuning and DPO views are described in
[the pool guide](../data/train_pool/README.md).

## Final-test and handoff rules

Train/develop on train/val only. Freeze methods, prompts, models, scorers and
settings before explicit team authorization for final test access. Every test
consumption requires `--final` and creates an audit entry; partial final reports
are forbidden. Do not tune on test feedback.

Transfer data separately from Git. Keep credentials, environments, model weights
and large generated outputs out of commits. Review redistribution terms before
publishing splits/pools. Retain code revision, configs, split/data hashes,
package snapshots, Slurm logs, metrics and human audits with each run.
See [progress](../PROGRESS.md) for current evidence and remaining QA gates.
