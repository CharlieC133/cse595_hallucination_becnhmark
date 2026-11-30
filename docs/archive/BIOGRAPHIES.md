# Archived biography/FActScore implementation

Biographies were removed from the active pipeline by team decision. The
supported CLI/configs/smoke jobs now cover PopQA and TruthfulQA only.
This is a scope reduction, not a claim that biography evaluation was validated.

Preserved for possible later restoration:

- `src/halluc_eval/scorers/factscore.py`: local decomposition, entity-local BM25,
  verification, penalty, evidence reader and cache identity.
- Biography branches in `data/splits.py`, `data/sources.py`, `data/pool.py`,
  prompts, schema, scoring and reporting.
- Original human-gold canonicalization/validation functions in `validation.py`.
- Synthetic regression tests; opt-in real-artifact tests require
  `HALLUC_EVAL_BIOGRAPHY_TESTS=1`.
- [Historical cluster instructions](GREAT_LAKES_WITH_BIOGRAPHIES.md), including
  configuration paths, source hashes and old validation/pool commands.
- [Historical protocol](PROTOCOL_WITH_BIOGRAPHIES.md) and
  [handoff guide](PIPELINE_WITH_BIOGRAPHIES.md).

The CLI no longer accepts `bios`, `--stage bios` or `validate-facts`. Retained
Python functions are archival internals, not current supported workflows.
Restoring them requires deliberate CLI/config integration and fresh validation.
Do not copy archived commands into the active QA smoke workflow.

Downloaded SQLite data, annotation files, old split files and run artifacts
have not been deleted or modified. Existing manifests may list bios files;
the active CLI checks only the six requested QA split files, preserving their
original content/hashes. Low-level `verify_splits(root)` still verifies every
listed file when no dataset selection is supplied.

Outstanding historical issues are not QA blockers: the cluster database copy
was malformed/storage-limited, verifier/decomposition agreement unmeasured, and
the sealed-test topic Francisco Urroz ambiguous between two database titles.
A compact evidence extract was proposed but never implemented. Do not claim
these issues are fixed or silently resolve them if restoring biographies.
