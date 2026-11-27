# Shared supervision artifacts

`build-pool --stage qa` writes `pool_qa.jsonl` and `qa_MANIFEST.json`.
`--stage bios` writes `pool_bios.jsonl` and `bios_MANIFEST.json` only after
`validate-facts` has produced a matching validation manifest.

Large JSONL files and staging runs are not committed. Upload them to the team's
approved storage, then use `publish-pool --stage qa --uri <immutable-reference>`.
Commit the manifests after reviewing source distribution terms. Verify the SHA-256
after downloading an artifact; a URI alone does not establish immutability.

Generated-response labels are **silver**, not human annotations. Each sample
and pool manifest records `label_kind: silver`. Dataset gold/reference answers
remain separate. Biography manifests also hash the human-gold validation
manifest used to qualify the frozen scorer. Silver validation cannot satisfy
that gate; reuse the released FActScore human annotations rather than creating
a new human gold dataset.

```python
from halluc_eval.data.pool import load_view

iti, exclusions = load_view("data/train_pool", "qa", "iti", fraction=0.25)
rtuning, exclusions = load_view("data/train_pool", "qa", "rtuning")
dpo, exclusions = load_view("data/train_pool", "bios", "dpo")
```

ITI exposes groups of true/false QA answers; R-Tuning exposes correctness labels
on the base model's answers, not dataset references. DPO selects highest/lowest
same-question scores: binary QA correctness or penalized biography factuality.
Ties, contradictory labels and unavailable contrasts are excluded and counted.
TruthfulQA correctness means truthful AND informative AND non-abstained.

Subsets (10/25/50/100%) are nested by question/entity ID, before view filtering.
All samples from one question stay together; usable view counts can differ.
Do not treat any baseline/judge output as human supervision or validation.
