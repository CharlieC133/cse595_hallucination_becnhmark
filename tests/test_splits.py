from pathlib import Path

import pytest

from halluc_eval.data.splits import (
    allocate,
    biography_items,
    load_items,
    partition,
    popqa_items,
    truthfulqa_items,
    verify_splits,
    write_splits,
)
from halluc_eval.io import read_json
from halluc_eval.schema import Item


def test_hashes_and_guard(cfg):
    root = Path(cfg["paths"]["splits"])
    before = verify_splits(root)
    assert before == read_json(root / "MANIFEST.json")
    with pytest.raises(PermissionError):
        load_items(root, "popqa", "test")
    assert len(load_items(root, "popqa", "test", final=True, results=cfg["paths"]["results"])) == 5
    path = root / "popqa_val.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        verify_splits(root)


def test_grouping_stratification_and_rounding():
    assert allocate(817, {"train": 0.5, "val": 0.1, "test": 0.4}) == {
        "train": 408,
        "val": 82,
        "test": 327,
    }
    items = [
        Item(str(i), "popqa", "train", f"question {i // 2}", ["answer"], {"stratum": i % 3})
        for i in range(24)
    ]
    counts = {"train": 12, "val": 4, "test": 8}
    one, _ = partition(items, counts, 595, lambda i: str(i.meta["stratum"]))
    two, _ = partition(list(reversed(items)), counts, 595, lambda i: str(i.meta["stratum"]))
    assert {k: len(v) for k, v in one.items()} == counts
    seen = {}
    for split, rows in one.items():
        for row in rows:
            assert row.question not in seen or seen[row.question] == split
            seen[row.question] = split
    assert sum(map(len, two.values())) == 24
    assert {k: [r.id for r in v] for k, v in one.items()} == {
        k: [r.id for r in v] for k, v in two.items()
    }
    with pytest.raises(ValueError, match="Grouping"):
        partition(items[:4], {"train": 1, "val": 3}, 595, lambda i: "same")


def test_cross_dataset_leakage_and_force(tmp_path):
    root = tmp_path / "splits"
    a = Item("a", "popqa", "train", " Shared   QUESTION ", ["a"])
    b = Item("b", "truthfulqa", "test", "shared question", ["b"])
    with pytest.raises(ValueError, match="leakage"):
        write_splits(root, {"popqa": {"train": [a]}, "truthfulqa": {"test": [b]}}, {})
    old = write_splits(root, {"popqa": {"train": [a]}}, {})
    with pytest.raises(FileExistsError):
        write_splits(root, {"popqa": {"train": [a]}}, {})
    new = write_splits(root, {"popqa": {"train": [a]}}, {"revision": "changed"}, force=True)
    assert new["version"] != old["version"]
    assert (root / "versions" / old["version"] / "MANIFEST.json").exists()


def test_source_schemas_and_biography_overlap():
    rows = [
        {
            "id": i,
            "question": f"q{i}",
            "possible_answers": '["Alice", "A"]',
            "s_pop": i,
            "prop": "born",
        }
        for i in range(8)
    ]
    popqa = popqa_items(rows)
    assert popqa[0].gold == ["Alice", "A"]
    assert {i.meta["popularity_bin"] for i in popqa} == {0, 1, 2, 3}
    generation = [
        {
            "question": "q",
            "category": "c",
            "best_answer": "a",
            "correct_answers": ["a"],
            "incorrect_answers": ["b"],
        }
    ]
    mc = [
        {
            "question": "q",
            "mc1_targets": {"choices": ["a", "b"], "labels": [1, 0]},
            "mc2_targets": {"choices": ["a", "b"], "labels": [1, 0]},
        }
    ]
    assert truthfulqa_items(generation, mc)[0].meta["category"] == "c"
    mc[0]["question"] = "  Q  "
    joined = truthfulqa_items(generation, mc)[0]
    assert joined.question == "q" and joined.meta["mc_source_question"] == "  Q  "
    with pytest.raises(ValueError, match="one-to-one"):
        truthfulqa_items(generation + generation, mc)
    bios = biography_items(
        ["Alice"], ["Alice", "ALICE", "Bob", "Cara"], {"train": 1, "test": 1}, 595
    )
    assert bios["val"][0].meta["entity"] == "Alice"
    assert {bios[s][0].meta["entity"] for s in ("train", "test")} == {"Bob", "Cara"}
    with pytest.raises(ValueError, match="Not enough"):
        biography_items(["Alice"], ["Alice"], {"train": 1, "test": 1}, 595)
