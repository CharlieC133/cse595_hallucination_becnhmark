# Archived: Great Lakes runbook with biographies

Historical reference only. Biography CLI commands below are no longer active.
Use `../GREAT_LAKES_TESTING.md` for the current QA-only workflow. No archived
command should be submitted without deliberately restoring and validating the
biography integration.

These are **Bash commands for U-M Great Lakes**, not Windows PowerShell.
Run from the repository root unless stated otherwise. Replace all `YOUR_*`
values. No job has been submitted by the local validation work.

## 1. What is already checked, and what is not

Local engineering validation uses Python 3.13.9 and CPU PyTorch. It includes
offline unit tests, real Transformers inference/likelihood calculations on a
locally initialized tiny model, actual CLI evaluation/reporting, and official
dataset checks. Tiny-model outputs are **not benchmark results**.

CPU validation also acquired the official FActScore data archive, parsed all
three released annotation files, and froze private integrity-checked splits:

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| PopQA | 3,000 | 500 | 2,000 |
| TruthfulQA | 408 | 82 | 327 |
| Biographies | 300 | 183 | 200 |

The 183 labeled and 500 unlabeled biography entities are disjoint. The usable
supported/unsupported human fact counts are 4,886 (ChatGPT), 4,071 (InstructGPT)
and 5,568 (PerplexityAI); irrelevant annotations are preserved separately.
Unannotated responses have null annotations, which the parser now handles.

On all 500 real PopQA validation items, gold-output oracle accuracy is 100%;
an always-refuse output has 0% accuracy, 0% hallucination and 100% abstention.
The fixed-wrong-string diagnostic gets 0.4% alias-substring accuracy and 0%
exact match: incidental alias matches are possible with the prescribed
substring metric. These are scorer diagnostics, not model measurements.

Local evidence is under `results/non_gpu_validation`:
`pytest.xml`, `pytest.txt`, dependency/lint/format logs, `preflight.json`,
`data_integrity.json`, `factscore_download.json`, `database_validation.json`
and `tokenizer_preflight.json`.
Raw downloads, test logs and private splits are gitignored.
The final local suite passes 76 tests, including all opt-in integrations.
The downloaded evidence database passes SQLite `quick_check`; retrieval works
for all 14,525 released verifiable human facts. All 21,937 real-tokenizer
train/val prompt/context checks pass. These checks do not measure verifier
accuracy or guarantee that future generated prompts will fit.

One evidence-integrity issue remains: the sealed-test source name
`Francisco Urroz` has no exact title, while the database contains
`Francisco Urroz (footballer)` and `Francisco Urroz (rugby union)`.
Train/val evidence coverage is complete; test coverage is 199/200. Resolve the
intended entity and explicitly version any prompt/evidence mapping before final
biography evaluation. Do not select a candidate from model outputs, silently
drop the item, substitute evidence or mark a retrieval failure as unsupported.
No test model inference/output inspection was used to find this issue.

Still required on Great Lakes: Python 3.11/Linux compatibility, actual CUDA
and bf16 operation, full Llama/judge loading, real generation/scoring, measured
costs, human-gold FActScore agreement, silver-pool production and human audits.
Model metadata/read access is not proof of successful model loading.

## 2. Transfer code and data safely

Clone or transfer the current evaluation-pipeline source revision. Do **not**
copy the Windows `.venv`, cached HF credentials, `.env`, or synthetic prediction
artifacts into a production run. Authenticate separately on the cluster.

Copy these data artifacts separately to approved private project storage:

```text
data/raw/factscore/data/             # released entity lists and annotations
data/raw/factscore/enwiki-20230401.db # downloaded and locally checked
data/raw/non_gpu_validation/splits/  # all nine files AND MANIFEST.json
```

The user completed the database download and CPU integrity checks pass.
`results/non_gpu_validation/database_validation.json` records its hash, SQLite
check, title coverage and retrieval results. Do not replace the Wikipedia source.
The database occupies 21,924,696,064 bytes, so plan storage for that,
model checkpoints, caches, predictions and training pools. Store model/cache
files in approved private storage, not a publicly readable project directory.
Keep upstream attribution and review source redistribution before publication.
The database and raw data are gitignored: pushing/cloning Git does not transfer
them. Copy them separately and compare hashes after transfer.

The locally checked database SHA-256 is:

```text
31cf7b6b4465459844bb00f3a6ac75560fc7d1525112205a21859323dc5d33d7
```

The downloaded annotation archive SHA-256 is:

```text
404482c9a7d588d581a2f7a78d609fe6bfec4ddc0f729c8560a61b1743dbffab
```

Preserve the frozen split manifest; do not rebuild splits merely because the
platform changed. It is valid to relocate the entire split directory and point
the configuration at it. `verify-splits` checks content, not current source paths.

## 3. Make an isolated Python 3.11 environment

Use ARC's current module catalogue; do not assume a module version from an old
tutorial. Module discovery commands:

```bash
module spider python
module spider mamba
```

Load the actual site-supported module that supplies Python 3.11, or create a
3.11 environment with the supported mamba module. Then verify and create a
Linux virtual environment (do not reuse the Windows one):

```bash
python --version
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
python -m venv .venv-gl
source .venv-gl/bin/activate
```

Choose a CUDA wheel compatible with the allocated node's NVIDIA driver.
PyTorch's official previous-version page lists CUDA 12.6/12.8/13.0 wheels for
the pinned 2.9.1 release. Example **only if CUDA 12.6 is driver-compatible**:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
mkdir -p results/great_lakes_validation
python -m pip freeze > results/great_lakes_validation/packages.txt
module list 2> results/great_lakes_validation/modules.txt
```

Installing the compatible CUDA build first should satisfy `torch==2.9.1` in
the requirements. Verify below that this did not leave a CPU-only installation.
Do not upgrade dependency versions simply to make an error disappear: record
the issue and resolve or explicitly approve a protocol/environment change.

Authenticate in a private terminal, using an interactive prompt/browser:

```bash
hf auth login
hf auth whoami
```

Never put a token in YAML, shell history, batch scripts or logs. If relocating
`HF_HOME`, set it before login and keep it consistent in batch jobs. Read access
to the gated Llama repository must belong to this cluster-side credential too.
Do not submit an interactive login command as a batch job.

## 4. Configure independent smoke and production runs

Both `configs/great_lakes.yaml` and `configs/great_lakes_smoke.yaml` are
provided with transferred frozen split paths and isolated production/smoke
results and pools. Smoke outputs go to `results/gl_smoke` and smoke pools to
`data/raw/gl_smoke/pools`.
Keep customized copies private if they contain user/project paths. In both:

- Set `paths.splits` to the transferred frozen split directory.
- Set `datasets.bios.labeled` and `prompt_entities` to the official files.
- Set `factscore.database` to the actual SQLite path.
- Keep model/judge revisions, seed, prompts, dtype and split sizes fixed.
- Use absolute project-storage paths where that prevents ambiguity.

Use different `paths.results` and `paths.pools` for smoke and production.
Point `factscore.validation` to the matching output path for each configuration.
They may share `paths.cache` because cache identity includes scorer settings.
Do not use a partial smoke validation manifest to qualify a production pool.

Do not reuse artifacts after changing config or code. Prediction identities
include runtime/config/source hashes and intentionally reject incompatible
resumes. Partial pool manifests are immutable development artifacts: use a
fresh production pool directory rather than trying to grow a smoke pool.

## 5. Select the correct GPU and scheduler allocation

Current ITS configuration distinguishes ordinary `gpu` V100 nodes from
`gpu_mig40` A100 MIG instances and `spgpu` A40 nodes. **A generic GPU request
does not guarantee an A100.** For the planned bf16 protocol, request an approved
bf16-capable allocation with sufficient GPU memory. Start by confirming
`gpu_mig40` eligibility/availability with ARC; confirm any A40 alternative with
the team. Do not silently run on a V100 or change bf16 to float16.

Use the real Slurm account, account-authorized partition and site time limit.
Example interactive diagnostic allocation, using ARC-confirmed values:

```bash
export GL_ACCOUNT=YOUR_SLURM_ACCOUNT
export GL_GPU_PARTITION=YOUR_APPROVED_GPU_PARTITION
export GL_WALLTIME=YOUR_APPROVED_SLURM_TIME_LIMIT
salloc --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=48G --gres=gpu:1 \
  --time="$GL_WALLTIME"
srun --pty bash
```

Activate the environment inside the allocation if needed. Run **on the compute
node**, not the login node:

```bash
nvidia-smi
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable or CPU wheel installed"
assert torch.cuda.is_bf16_supported(including_emulation=False), "Native bf16 required"
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0))
print("Visible GPU GiB:", torch.cuda.get_device_properties(0).total_memory / 2**30)
PY
python -m halluc_eval --config configs/great_lakes_smoke.yaml \
  preflight --remote --gpu --output results/gl_preflight.json
```

`preflight` is diagnostic and may exit successfully even when its GPU fields
say false; the explicit checks above and batch-template bf16 checks are gates.
Record the GPU model/MIG size, driver, package freeze, module list and Slurm job
ID. Exit the compute shell and release the allocation when done.

## 6. Repeat CPU engineering and artifact tests on Linux

Run compute-heavy CPU tests in a CPU allocation/job, not on a login node.
After activating the Linux environment:

```bash
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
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

Opt-in model tests use a locally initialized tiny CPU model, not downloaded
Llama weights; opt-in source tests use the official QA datasets and, when
present, official FActScore artifacts. A skipped source/artifact test is not a
pass for that resource. Network access is required for uncached source checks.
Tokenizer tests load both pinned judge tokenizers without model weights.
SentencePiece and protobuf are required for these tokenizers and are now
included in the pinned requirements; retain them in the Linux environment.

### Acquire and check the official evidence database

If needed, download using an approved transfer node or scheduled job. The
following public file ID was verified from the official downloader; if Google
Drive rejects it, consult upstream rather than accepting an HTML error page
as a database. Set `FACTSCORE_DB` to the same approved storage path as the YAML.

```bash
export FACTSCORE_DB=YOUR_APPROVED_STORAGE/enwiki-20230401.db
mkdir -p "$(dirname "$FACTSCORE_DB")"
curl --fail --location --retry 3 --output "${FACTSCORE_DB}.part" \
  'https://drive.usercontent.google.com/download?id=1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I&export=download&confirm=t'
```

In a CPU allocation, validate the download before making it available to the
scorer. The full SQLite quick check and hash read the large file:

```bash
python - <<'PY'
import hashlib
import os
import sqlite3
from pathlib import Path

target = Path(os.environ["FACTSCORE_DB"])
path = Path(str(target) + ".part")
assert not target.exists(), "Keep the existing database; do not overwrite it"
assert path.stat().st_size == 21924696064, "Wrong size or incomplete download"
with path.open("rb") as stream:
    assert stream.read(16) == b"SQLite format 3\x00", "Not an SQLite database"
with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
    assert {"title", "text"} <= {r[1] for r in db.execute("PRAGMA table_info(documents)")}
    assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
with path.open("rb") as stream:
    print("Database SHA-256:", hashlib.file_digest(stream, "sha256").hexdigest())
path.rename(target)
PY
```

Retain the hash and check output with the job evidence. If a valid database was
already transferred, run the same read-only schema/quick-check/hash operations
against that file instead. No external trusted database checksum was supplied;
the recorded hash provides project provenance, not an independent authenticity
certificate.

## 7. Real-model smoke tests before any full runs

If steps 1-6 are complete, activate the tested environment and submit the
provided smoke suite from the repository root:

```bash
export HALLUC_EVAL_PYTHON="$(command -v python)"
# Keep GL_ACCOUNT, GL_GPU_PARTITION and GL_WALLTIME set to your working values.
bash scripts/slurm/submit_smoke.sh
```

This submits nine 20-item validation evaluations (greedy, abstention and
template across all datasets), limited to one concurrent array task. Each
task also repeats generation to exercise matching-run resumption. Only if the
entire array succeeds, a dependent GPU job builds the partial report, runs
20-item PopQA/TruthfulQA oracle diagnostics and validates three original
human-annotated biographies. It does not generate training pools or access
test data. Logs are in `results/gl_smoke/slurm`; evaluation artifacts are in
`results/gl_smoke`. The small human-gold validation is partial and cannot
qualify a production biography pool. No jobs are submitted by merely cloning
or installing the package.

Use `sacct -j <array-job-id>,<diagnostics-job-id>
--format=JobID,State,ExitCode,Elapsed,MaxRSS` to inspect completion. Review the
score summaries, oracle outputs in `results/gl_smoke/validation`, and
`results/gl_smoke/factscore_validation.audit.jsonl`. Successful commands are
engineering checks, not proof of scorer accuracy. Keep code/configs unchanged
while these jobs run. Rerunning the submission uses the existing smoke
namespace; incompatible identities must use a separately reviewed namespace.

For individual task submission or failure isolation:

Use the smoke configuration and a bf16-capable GPU allocation. Start with one
dataset/baseline. Existing templates inherit the activated module environment;
set an absolute Python path and submit from the repository root:

```bash
export EVAL_CONFIG=configs/great_lakes_smoke.yaml
export HALLUC_EVAL_PYTHON="$(command -v python)"
export EVAL_SPLIT=val
export DATASET=popqa
export ADAPTER=methods/baseline_greedy.py
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --time="$GL_WALLTIME" scripts/slurm/evaluate.sbatch --limit 20
```

After that succeeds, repeat for `baseline_abstain_prompt.py`, and for
`truthfulqa` and `bios`. Run `TEMPLATE_method.py` with the same 20-item workflow
for every dataset. Inspect successful job exit codes, not only log-file creation.
`evaluate` closes the evaluated model before loading scorer models, allowing
the two TruthfulQA judges to load sequentially.

After both baseline smoke runs finish for all datasets, check partial reporting:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa,truthfulqa,bios \
  --split val --allow-partial
```

For TruthfulQA specifically verify generation AND persisted MC1/MC2 likelihoods.
Check both judges load and return parseable labels, not just repository metadata.
For bios verify database title lookup, atomic-fact parsing, top-five evidence,
True/False parsing and repeat-run cache hits. Null or malformed judge output,
missing evidence, context overflow, OOM or nonfinite scores must fail visibly;
do not replace them with guessed labels.

Run val-only TruthfulQA oracle diagnostics on the GPU:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml \
  oracle-check --dataset truthfulqa --limit 20
```

Expected artifacts are prediction JSONL + `.meta.json`, score JSONL +
`.meta.json` + `.summary.json`, and an optional report. Check IDs/counts,
prompt strings, likelihood option order, finite metrics and separate costs.
Any `--limit` result is partial and is not a headline benchmark result.
Rerunning matching generation should skip existing IDs; editing prompts,
configuration, method code or package/runtime identity requires a new run.

## 8. Validate the real biography scorer on released human gold

This step needs a GPU and the official database. It does **not** create new
human gold and does **not** use silver labels as truth.

First use the smoke configuration with `--limit` to debug execution:

```bash
python -m halluc_eval --config configs/great_lakes_smoke.yaml validate-facts \
  --annotations data/raw/factscore/data/labeled/InstructGPT.jsonl \
  --output results/gl_smoke/factscore_validation.json --limit 3
```

Then run without `--limit` using the production configuration and the exact
output path configured as `factscore.validation`:

```bash
python -m halluc_eval --config configs/great_lakes.yaml validate-facts \
  --annotations data/raw/factscore/data/labeled/InstructGPT.jsonl \
  --output results/gl_production/factscore_validation.json
```

Report fact error rate, response precision MAE, fact counts and coverage.
Require all 183 frozen val entities, `partial: false`, `label_kind: human_gold`
and the exact frozen scorer identity. Inspect the `.audit.jsonl` decomposition
output manually; verifier agreement does not validate decomposition quality.
Other released models' annotation files can provide additional checks, but
keep the primary validation source fixed and report all measured errors.
The local scorer is an adapted method, not an unchanged official FActScore.

## 9. Full validation baselines and silver training pools

Switch to `configs/great_lakes.yaml` and fresh production paths. Repeat baseline
jobs for all datasets **without** `--limit`. Report actual results rather than
tuning to anticipated accuracy ranges.

After real QA scoring works, the QA pool can run independently of biographies:

First exercise `build-pool --stage qa --adapter methods/baseline_greedy.py
--limit 2` with the smoke configuration. Check its partial/silver metadata and
resumption; never publish that development pool. Then use fresh production paths:

```bash
export EVAL_CONFIG=configs/great_lakes.yaml
export ADAPTER=methods/baseline_greedy.py
export POOL_STAGE=qa
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --time="$GL_WALLTIME" scripts/slurm/build_pool.sbatch
```

Only after full human-gold biography scorer validation:

```bash
export POOL_STAGE=bios
sbatch --account="$GL_ACCOUNT" --partition="$GL_GPU_PARTITION" \
  --time="$GL_WALLTIME" scripts/slurm/build_pool.sbatch
```

Verify six responses per train item: QA has one greedy plus five sampled
answers; bios has six sampled responses. Check train-only membership, scorer
and split provenance, `label_kind: silver`, view-exclusion counts and nested
10/25/50/100% subsets. Biography pools must hash the human-gold validation
manifest. Reject ties/invalid contrasts rather than fabricating negatives.

Produce validation reports after both baselines are complete:

```bash
python -m halluc_eval --config configs/great_lakes.yaml report \
  --adapters greedy,abstain_prompt --datasets popqa,truthfulqa,bios --split val
```

Table, slice, CI/paired-comparison and PNG/PDF artifacts should appear in the
versioned report directory. Confidence/efficiency plots can legitimately be
skipped for baselines without confidence/training-subset metadata.
Upload large pools to approved private storage before `publish-pool` registers
their immutable URI; registration does not transfer files.

## 10. Human audits and final-test gate

For development, export validation rows after scoring, not test rows:

```bash
python -m halluc_eval --config configs/great_lakes.yaml export-judge-validation \
  --adapters greedy,abstain_prompt --split val --count 100 \
  --output results/gl_production/judge_validation_val.csv
python -m halluc_eval --config configs/great_lakes.yaml export-abstentions \
  --adapter abstain_prompt --dataset popqa --split val \
  --output results/gl_production/abstention_audit_val.csv
```

Humans fill `truth_human`/`info_human` with 0/1 and audit
`human_is_abstention`; keep IDs/text unchanged and hide the mapping from
annotators. Then run `judge-agreement --input <completed-csv>`. Do not invent
labels or use judge self-agreement as human validation.

Only after all methods, prompts, scorers and configurations are frozen and the
team explicitly authorizes final evaluation, run full test evaluation/reporting
with `--split test --final`, with no development limits. Required final
judge-validation exports also need `--final`. Check the append-only
`results/test_runs.log` under the configured results directory. Never use final
test feedback to tune the method and silently reuse the same final result.

## 11. Failure handling and evidence to retain

- An `invalid option name` error at `set -euo pipefail` usually means Windows
  CRLF line endings. Repair the transferred scripts from the repository root
  with `sed -i 's/\r$//' scripts/slurm/*.sh scripts/slurm/*.sbatch`, then rerun.
  Git attributes enforce LF for future shell/batch-script checkouts; configure
  file-transfer tools not to convert them back to CRLF.
- Record `squeue`, `sacct` job state/exit code, logs, Slurm ID and peak memory.
  Cancel only your specific allocated job ID when finished or stuck.
- For CUDA/bf16 failures, verify allocated hardware and the Linux torch wheel.
  Do not switch model, dtype or judge silently.
- For OOM, distinguish model loading from request context. Any memory-saving
  method that changes numerical/protocol behavior needs review and a new run.
- For run conflicts, use a fresh versioned results path; do not delete results
  or edit metadata hashes. Inspect lock ownership before removing a stale lock.
- For unavailable official data, stop and report the exact artifact/error;
  never substitute a Wikipedia snapshot or benchmark.
- Retain resolved configs, split manifests, package/module snapshots, prediction
  and score metadata, scorer-validation/audit files and final tables.
- Do not publish credentials, restricted source text or unreviewed pool files.

## Official setup references

Checked against official U-M/ARC and PyTorch sources. Current hardware/module
availability and account eligibility must still be checked when submitting.
The generic human-readable Great Lakes guide URL returned HTTP 403 to the local
fetcher; the indexed ITS configuration/FAQ and U-M module guide were accessible.

```text
ITS Great Lakes configuration (GPU partitions and memory):
https://documentation.its.umich.edu/node/4976
ITS Great Lakes FAQ (Slurm accounts and GPU requests):
https://documentation.its.umich.edu/node/5145
U-M software/module environment instructions:
https://teamdynamix.umich.edu/TDClient/47/LSAPortal/KB/Article/13762/Phase-2-b-How-to-load-or-install-software-on-the-cluster-Phase2-b-3
PyTorch previous-version CUDA wheels:
https://pytorch.org/get-started/previous-versions/
Official FActScore artifacts and downloader:
https://github.com/shmsw25/FActScore
```
