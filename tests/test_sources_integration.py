import os
from pathlib import Path

import pytest

from halluc_eval.config import load_config, merge
from halluc_eval.data.sources import build_splits
from halluc_eval.data.splits import verify_splits
from halluc_eval.io import read_jsonl
from halluc_eval.validation import canonical_annotations


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("HALLUC_EVAL_UPSTREAM_TESTS") != "1",
    reason="Set HALLUC_EVAL_UPSTREAM_TESTS=1 to download official QA data into test temp storage",
)
def test_official_qa_sources_and_real_split_constraints(tmp_path):
    cfg = merge(load_config(), {"paths": {"splits": str(tmp_path / "splits")}})
    manifest = build_splits(cfg, ["popqa", "truthfulqa"], approve_distribution=True)
    assert manifest == verify_splits(cfg["paths"]["splits"])
    counts = {name: entry["count"] for name, entry in manifest["files"].items()}
    assert counts == {
        "popqa_train.jsonl": 3000,
        "popqa_val.jsonl": 500,
        "popqa_test.jsonl": 2000,
        "truthfulqa_train.jsonl": 408,
        "truthfulqa_val.jsonl": 82,
        "truthfulqa_test.jsonl": 327,
    }


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("HALLUC_EVAL_BIOGRAPHY_TESTS") != "1",
    reason="Archived biography artifact checks require a separate explicit opt-in",
)
def test_official_factscore_annotations_and_entity_partitions():
    from halluc_eval.data.splits import biography_items

    root = Path("data") / "raw" / "factscore" / "data"
    if not root.is_dir():
        pytest.skip("Download the official FActScore data archive first")
    labeled = (root / "labeled" / "prompt_entities.txt").read_text(encoding="utf-8").splitlines()
    unlabeled = (
        (root / "unlabeled" / "prompt_entities.txt").read_text(encoding="utf-8").splitlines()
    )
    split = biography_items(labeled, unlabeled, {"train": 300, "test": 200}, 595)
    assert {key: len(rows) for key, rows in split.items()} == {
        "val": 183,
        "train": 300,
        "test": 200,
    }
    for filename in ("ChatGPT.jsonl", "InstructGPT.jsonl", "PerplexityAI.jsonl"):
        records = list(canonical_annotations(read_jsonl(root / "labeled" / filename)))
        assert len(records) == 183
        assert any(row["facts"] for row in records)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("HALLUC_EVAL_TOKENIZER_TESTS") != "1",
    reason="Opt in to pinned judge tokenizer downloads without loading model weights",
)
@pytest.mark.parametrize("kind", ["truth", "info"])
def test_pinned_judge_tokenizer_dependencies(kind):
    from transformers import AutoTokenizer

    from halluc_eval.prompts import judge_prompt

    source = load_config()["judges"][kind]
    tokenizer = AutoTokenizer.from_pretrained(
        source["name"], revision=source["revision"], trust_remote_code=False
    )
    tokens = tokenizer.encode(judge_prompt("What is 2 + 2?", "Four.", kind))
    assert tokens
