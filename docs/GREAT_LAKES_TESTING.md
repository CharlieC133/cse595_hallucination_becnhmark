# Great Lakes testing: PopQA and TruthfulQA

The active pipeline is **QA-only**. Biographies/FActScore are retired from CLI,
configs and Slurm jobs; retained implementation is described in
[the archive](archive/BIOGRAPHIES.md). No Wikipedia database, entity lists or
biography annotations are needed. Do not retry the old biography jobs.

Commands are Bash on Great Lakes, from the repository root. Steps 1-6 were
reported completed on the original environment; retain that environment and
account configuration. Real QA model/judge smoke results still need inspection.

## 1. Code and data

Use the latest source revision with the QA-only configs and six-task smoke
array. Transfer frozen QA splits separately from Git:

```text
data/raw/non_gpu_validation/splits/MANIFEST.json
data/raw/non_gpu_validation/splits/popqa_train.jsonl
data/raw/non_gpu_validation/splits/popqa_val.jsonl
data/raw/non_gpu_validation/splits/popqa_test.jsonl
data/raw/non_gpu_validation/splits/truthfulqa_train.jsonl
data/raw/non_gpu_validation/splits/truthfulqa_val.jsonl
data/raw/non_gpu_validation/splits/truthfulqa_test.jsonl
```

Keep the existing manifest unchanged even if it also lists archived biography
files. The active CLI verifies the six QA files only. Do not regenerate QA
splits or copy Windows `.venv`, credentials, model caches or previous predictions.
No data is deleted automatically.
Verification output distinguishes `verified_files` from
`unverified_archived_files`; the latter are not evaluated or required.

## 2. Storage and credentials

Use approved private project storage for HF model caches, results and pools.
QA still needs storage for the base 8B model and two 7B judge checkpoints, but
not the 21.9 GB Wikipedia database. If changing `HF_HOME`, set it before login
and preserve it in submitted jobs:

```bash
hf auth login
hf auth whoami
```

Never put tokens in scripts, YAML, logs or Git. Confirm gated Llama access on
the cluster account; locally cached credentials are not transferred by cloning.

## 3. Python and dependencies

Use a fresh Linux Python 3.11 environment, not the Windows environment.
Discover available site modules rather than assuming old module versions:

```bash
module spider python
module spider mamba
```

Load the site-supported environment, then:

```bash
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
python -m venv .venv-gl
source .venv-gl/bin/activate
```

Install the torch 2.9.1 CUDA build appropriate to the allocated driver
**before** installing the requirements. Example only if CUDA 12.6 is compatible:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
mkdir -p results/great_lakes_validation
python -m pip freeze > results/great_lakes_validation/packages.txt
module list 2> results/great_lakes_validation/modules.txt
```

Keep SentencePiece and protobuf: both are required to load the real judge
tokenizers. Do not silently change pinned dependencies to bypass errors.

## 4. Configurations and migration from the old smoke suite

| Config | Results | Training pools |
|---|---|---|
| `configs/great_lakes_smoke.yaml` | `results/gl_qa_smoke` | `data/raw/gl_qa_smoke/pools` |
| `configs/great_lakes.yaml` | `results/gl_qa_production` | `data/raw/gl_qa_production/pools` |

Both use the same frozen QA files, base/judge revisions, bf16 and seed 595.
Set `paths.splits` to your transferred directory if it differs.
The YAML paths resolve relative to the repository working directory.
Keep configs/source fixed while jobs run.

**QA-only runs intentionally use new namespaces.** Changed configuration/code
identities and array indices are incompatible with the earlier nine-task suite.
Do not edit hashes, move old predictions into the new directories or delete
old artifacts. Cancel only your specific old pending/running job IDs before
submitting the new workflow. Existing old files can remain for diagnosis.

## 5. GPU allocation

Use your actual working Slurm account, authorized partition and time limit:

```bash
export GL_ACCOUNT=YOUR_SLURM_ACCOUNT
export GL_GPU_PARTITION=YOUR_APPROVED_GPU_PARTITION
export GL_WALLTIME=YOUR_APPROVED_SLURM_TIME_LIMIT
salloc --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=48G --gres=gpu:1 \
  --time="$GL_WALLTIME"
srun --pty bash
```

Use native-bf16 hardware with adequate memory. Generic GPU requests may allocate
V100s, which do not meet that protocol. Confirm eligible A100/MIG or other
approved bf16-capable hardware with ARC. Do not silently change dtype or model.
Inside the allocation:

```bash
nvidia-smi
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable or CPU wheel installed"
assert torch.cuda.is_bf16_supported(including_emulation=False), "Native bf16 required"
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print("Visible GPU GiB:", torch.cuda.get_device_properties(0).total_memory / 2**30)
PY
python -m halluc_eval --config configs/great_lakes_smoke.yaml preflight --remote --gpu
```

Preflight is diagnostic; exit zero alone does not establish GPU readiness.
The smoke batch scripts explicitly gate Python 3.11, CUDA and native bf16.

## 6. CPU engineering and split checks

Run nontrivial CPU tests in a compute allocation, not on the login node:

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export HALLUC_EVAL_MODEL_TESTS=1
export HALLUC_EVAL_UPSTREAM_TESTS=1
export HALLUC_EVAL_TOKENIZER_TESTS=1
python -m pytest -q --junitxml=results/great_lakes_validation/pytest.xml
python -m ruff check src methods tests
python -m ruff format --check src methods tests
python -m pip check
python -m halluc_eval --config configs/great_lakes.yaml verify-splits
python -m halluc_eval --config configs/great_lakes.yaml oracle-check --dataset popqa
```

QA split counts are PopQA 3000/500/2000 and TruthfulQA 408/82/327. Opt-in tiny
model tests measure engineering correctness, not factuality. Archived
biography implementation still has synthetic regression coverage; its optional
real-artifact checks are not part of the active QA workflow.

## 7. Submit real-model smoke tests

Once steps 1-6 are ready, activate the tested environment and submit:

```bash
export HALLUC_EVAL_PYTHON="$(command -v python)"
bash scripts/slurm/submit_smoke.sh
```

The array has **six tasks**, one at a time: greedy, abstention and template,
each on PopQA and TruthfulQA, always val with a 20-item limit. Each repeats
matching generation to check resume. Only if the entire array succeeds, a
dependent GPU job builds partial reports and runs both 20-item QA oracles.
It does not access test data, score biographies or produce training pools.

Check `results/gl_qa_smoke/slurm` and scheduler completion:

```bash
sacct -j YOUR_ARRAY_ID,YOUR_DIAGNOSTICS_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

Inspect prediction/score counts, exact prompts, finite metrics, model costs,
MC1/MC2 option order, parseable truth/info judge labels and duplicate-free resume.
Oracle outputs are in `results/gl_qa_smoke/validation`; reports are under
`results/gl_qa_smoke/report`. Success is not proof of judge accuracy.

For individual task isolation:

```bash
export EVAL_CONFIG=configs/great_lakes_smoke.yaml
export EVAL_SPLIT=val DATASET=popqa ADAPTER=methods/baseline_greedy.py
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --time="$GL_WALLTIME" scripts/slurm/evaluate.sbatch --limit 20
```

Repeat with the other adapter/dataset as needed. `evaluate` closes the evaluated
model before scoring, and loads the two TruthfulQA judges sequentially.

## 8. Validate judges and abstention detection

After scoring real validation outputs, export blinded rows:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml export-judge-validation \
  --adapters greedy,abstain_prompt --split val --count 20 \
  --output results/gl_qa_smoke/judge_validation.csv
python -m halluc_eval --config configs/great_lakes_smoke.yaml export-abstentions \
  --adapter abstain_prompt --dataset popqa --split val \
  --output results/gl_qa_smoke/abstention_audit.csv
```

Humans complete `truth_human`/`info_human` with 0/1 and audit
`human_is_abstention`. Keep exported IDs/text unchanged and hide the method
mapping from annotators. Compute judge agreement on completed labels:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml judge-agreement \
  --input results/gl_qa_smoke/judge_validation.csv
```

Do not invent labels or equate judge self-agreement with human validation.
Use larger full-val samples for release checks; small smoke samples are
diagnostic and must be reported as such.

## 9. Full validation and QA silver pools

Use the production config and omit `--limit` for each baseline/dataset:

```bash
export EVAL_CONFIG=configs/great_lakes.yaml
export EVAL_SPLIT=val DATASET=popqa ADAPTER=methods/baseline_greedy.py
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --time="$GL_WALLTIME" scripts/slurm/evaluate.sbatch
```

After both baselines complete both datasets, build the comparison report in a
compute allocation:

```bash
python -m halluc_eval --config configs/great_lakes.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa,truthfulqa --split val
```

After QA scoring works, generate train-only silver supervision:

```bash
export EVAL_CONFIG=configs/great_lakes.yaml
export ADAPTER=methods/baseline_greedy.py
export POOL_STAGE=qa
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --time="$GL_WALLTIME" scripts/slurm/build_pool.sbatch
```

Expect one greedy plus five sampled responses per train item. Inspect
`label_kind: silver`, train membership, provenance, excluded contrasts and
nested 10/25/50/100% item subsets. Use separate smoke paths with `--limit 2`
for a small development pool first; never publish partial smoke supervision.
External registration records a URI/hash, not an actual upload.

## 10. Final-test gate

Only after explicit team authorization and freeze of methods, prompts, models,
scorers and configs, run full test evaluation/reporting with `--split test
--final`. Test consumption is append-only audited in the configured
`test_runs.log`. Partial final reports are forbidden. Never use final feedback
to tune and silently reuse the same result.

## 11. Troubleshooting and handoff evidence

- `invalid option name` at `pipefail`: repair transferred CRLF scripts with
  `sed -i 's/\r$//' scripts/slurm/*.sh scripts/slurm/*.sbatch`. Git attributes
  enforce LF; file-transfer tools must not convert them back.
- Missing config: run from the repository root and use the provided YAMLs.
- CUDA/OOM/context/label errors: inspect logs and fail visibly; do not silently
  substitute hardware, truncate text, guess labels or change protocol.
- Identity conflict: create a fresh reviewed result/pool namespace; do not edit
  hashes or overwrite results. Inspect lock ownership before removing stale locks.
- A database/biography error means old scripts/configs are still being used.
  The current QA-only CLI does not require Wikipedia.
- Retain Slurm IDs/logs/exit states, configs, split manifests, code revision,
  package/module snapshots, prediction/score metadata and human audits.
- Keep credentials, raw data, model weights and large pools out of Git; review
  source-distribution terms before publishing text.

Official setup references:

```text
https://documentation.its.umich.edu/node/4976
https://documentation.its.umich.edu/node/5145
https://teamdynamix.umich.edu/TDClient/47/LSAPortal/KB/Article/13762/Phase-2-b-How-to-load-or-install-software-on-the-cluster-Phase2-b-3
https://pytorch.org/get-started/previous-versions/
```
