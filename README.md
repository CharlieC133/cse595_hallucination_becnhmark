# Shared hallucination evaluation

Common splits, supervision, inference, scoring and reporting for teammate-owned
RAG, LoRA post-training and ITI adapters. Only greedy and abstention-prompt
baselines are implemented. No benchmark results or human labels are fabricated.
Active benchmarks are **PopQA and TruthfulQA**. Biographies/FActScore are
[archived](docs/archive/BIOGRAPHIES.md); no Wikipedia database is required.

Start with the [pipeline user guide](docs/PIPELINE_USER_GUIDE.md) for baseline
definitions, partner handoff, evaluation commands and current limitations.

## Install and run

Use Python 3.11 in a virtual environment on the cluster. CPU-only development
also works; bf16 Llama inference requires the intended GPU and gated HF access.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m halluc_eval preflight --remote --gpu
```

In an activated environment:

```powershell
# Review source terms before writing distributable splits.
python -m halluc_eval build-splits --datasets popqa,truthfulqa --approve-distribution
python -m halluc_eval verify-splits
python -m halluc_eval evaluate --adapter methods\baseline_greedy.py --dataset popqa --split val --limit 20
python -m halluc_eval evaluate --adapter methods\baseline_abstain_prompt.py --dataset popqa --split val --limit 20
python -m halluc_eval report --adapters greedy,abstain_prompt --datasets popqa --split val --allow-partial
```

Repeating generation resumes matching runs; omit `--limit` to finish a split.
Run identity conflicts require a distinct method name or results directory,
not overwriting predictions. Use `--config <yaml>` **before** the subcommand.
`evaluate` without `--dataset` processes both active QA benchmarks.

## Plug in a method

Copy `methods\TEMPLATE_method.py` and implement `build_adapter(cfg)`. The complete
minimal adapter is:

```python
from halluc_eval.adapter import BaseAdapter
from halluc_eval.prompts import task_prompt

def build_adapter(cfg):
    return BaseAdapter(cfg, name="my_method", prompt_builder=task_prompt)
```

Subclass/wrap the adapter for your own method; do not change shared task text.
Apply retrieval, hooks or LoRA weights to **both** `generate` and
`loglik(item, continuations)`. Return typed `Generation`/`LikelihoodResult`
objects with exact rendered prompts and measured costs. `describe()` must
identify model/checkpoint revisions, method hyperparameters, training-pool and
subset hashes, training-example count and GPU-hours (null if unavailable).
Never put tokens or credentials in `describe()`. Keep names filesystem-safe.

## Final-test rule

All test consumption requires `--final` and writes `results\test_runs.log`,
including scoring, reports and human-label exports. Freeze methods, prompts,
judges and configuration before using it. Partial test reports are prohibited.
Pool builders accept train only. Split creation/integrity checks are controlled
exceptions, never opportunities to tune on test records.

## More workflows

- `build-pool --adapter <module> --stage qa` publishes resumable QA supervision.
- `oracle-check --dataset popqa` runs val-only gold/wrong/refusal diagnostics;
  the TruthfulQA version requires the real judges.
- `export-judge-validation --adapters <names> --final` produces blinded test
  rows; fill labels manually, then `judge-agreement --input <csv> --final`.
- `export-abstentions --adapter <name> --dataset popqa --output <csv>` samples
  up to 50 positive detections for human audit.
- SLURM templates are in `scripts\slurm`; supply your real account/partition,
  activated environment, config and adapter. They do not install dependencies.

See [Great Lakes testing instructions](docs/GREAT_LAKES_TESTING.md) for cluster
setup, smoke/full validation, GPU requirements and remaining human checks.
After cluster setup through step 6, activate that environment, set
`GL_ACCOUNT`, `GL_GPU_PARTITION` and `GL_WALLTIME`, then run
`bash scripts/slurm/submit_smoke.sh` from the repository root. The provided
`configs/great_lakes_smoke.yaml` keeps these validation-only jobs separate
from `configs/great_lakes.yaml` production runs. The QA-only suite has six tasks
and uses fresh `results/gl_qa_smoke` outputs; old biography-era results stay
untouched and must not be copied into the new namespace.
See `docs\protocol.md` for metrics, provenance, source notices and limitations,
`data\train_pool\README.md` for supervision views, and `PROGRESS.md` for measured
validation and deployment gates.

```powershell
python -m pytest -q
python -m ruff check src methods tests
python -m ruff format --check src methods tests
# Optional: randomly initialized local model; no model download.
$env:HALLUC_EVAL_MODEL_TESTS = "1"
python -m pytest -q -m integration
# Optional: download/load the two pinned judge tokenizers, without model weights.
$env:HALLUC_EVAL_TOKENIZER_TESTS = "1"
python -m pytest -q tests\test_sources_integration.py -k pinned_judge_tokenizer
```
