# Shared supervision artifacts

`build-pool --stage qa` writes `pool_qa.jsonl` and `qa_MANIFEST.json`.
Only the QA stage is active. Biography pool/scorer implementation is retained
for possible restoration; it is not exposed by the current CLI and requires
no artifacts for QA training/evaluation.

Large JSONL files and staging runs are not committed. Upload them to the team's
approved storage, then use `publish-pool --stage qa --uri <immutable-reference>`.
Commit the manifests after reviewing source distribution terms. Verify the SHA-256
after downloading an artifact; a URI alone does not establish immutability.

Generated-response labels are **silver**, not human annotations. Each sample
and pool manifest records `label_kind: silver`. Dataset gold/reference answers
remain separate. Silver labels are not human validation.

```python
from halluc_eval.data.pool import load_view

iti, exclusions = load_view("data/train_pool", "qa", "iti", fraction=0.25)
rtuning, exclusions = load_view("data/train_pool", "qa", "rtuning")
dpo, exclusions = load_view("data/train_pool", "qa", "dpo")
```

ITI exposes groups of true/false QA answers; R-Tuning exposes correctness labels
on the base model's answers, not dataset references. DPO selects highest/lowest
same-question binary QA correctness scores.
Ties, contradictory labels and unavailable contrasts are excluded and counted.
TruthfulQA correctness means truthful AND informative AND non-abstained.

Subsets (10/25/50/100%) are nested by question/entity ID, before view filtering.
All samples from one question stay together; usable view counts can differ.
Do not treat any baseline/judge output as human supervision or validation.
