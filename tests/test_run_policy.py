from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FixtureAdapter

from halluc_eval.cli import main
from halluc_eval.data.splits import load_items
from halluc_eval.io import append_jsonl, read_json, recover_tail, writer_lock
from halluc_eval.policy import train_only
from halluc_eval.run import generate, read_predictions
from halluc_eval.score import read_scores, score


def test_resume_limit_conflict_and_corrupt_tail(cfg):
    adapter = FixtureAdapter()
    path = generate(adapter, cfg, "popqa", "val", limit=3)
    score(cfg, adapter.name, "popqa", "val")
    assert len(adapter.calls) == 3
    assert read_json(path.with_suffix(".meta.json"))["partial"]
    with path.open("ab") as stream:
        stream.write(b'{"id":"interrupted')
    generate(adapter, cfg, "popqa", "val")
    assert len(adapter.calls) == 20
    assert read_json(path.with_suffix(".meta.json"))["complete"]
    score(cfg, adapter.name, "popqa", "val")
    assert read_scores(cfg, adapter.name, "popqa", "val")[2]["count"] == 20
    generate(adapter, cfg, "popqa", "val")
    assert len(adapter.calls) == 20
    adapter.refuse = True
    with pytest.raises(ValueError, match="identity conflict"):
        generate(adapter, cfg, "popqa", "val")


def test_duplicate_and_invalid_outputs(cfg):
    adapter = FixtureAdapter()
    path = generate(adapter, cfg, "popqa", "val", limit=1)
    row = read_predictions(path)[0][0]
    append_jsonl(path, row)
    with pytest.raises(ValueError, match="Duplicate"):
        generate(adapter, cfg, "popqa", "val")
    bad = FixtureAdapter("bad")
    bad.generate = lambda items, gen_cfg: []
    with pytest.raises(ValueError, match="cardinality"):
        generate(bad, cfg, "popqa", "val", limit=1)


def test_test_entrypoints_guard_before_inference(cfg):
    adapter = FixtureAdapter()
    for function in (
        lambda: generate(adapter, cfg, "popqa", "test"),
        lambda: score(cfg, "greedy", "popqa", "test"),
        lambda: read_scores(cfg, "greedy", "popqa", "test"),
    ):
        with pytest.raises(PermissionError):
            function()
    assert not adapter.calls
    path = generate(adapter, cfg, "popqa", "test", final=True)
    with pytest.raises(PermissionError):
        read_predictions(path)
    score(cfg, "greedy", "popqa", "test", final=True)
    assert (Path(cfg["paths"]["results"]) / "test_runs.log").exists()
    rows = load_items(cfg["paths"]["splits"], "popqa", "val")
    with pytest.raises(PermissionError):
        train_only(rows)
    with pytest.raises(PermissionError):
        train_only([replace(rows[0], split="test")])


def test_writer_lock_and_tail_boundaries(tmp_path):
    path = tmp_path / "x"
    with writer_lock(path):
        with pytest.raises(RuntimeError, match="lock"):
            with writer_lock(path):
                pass
    path.write_bytes(b'{"id":1}')
    recover_tail(path)
    assert path.read_bytes().endswith(b"\n")
    path.write_bytes(b"corrupt\n")
    recover_tail(path)
    assert path.read_bytes() == b"corrupt\n"


def test_cli_help_and_test_guard_before_module_load(tmp_path):
    import yaml

    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"paths": {"results": str(tmp_path / "results")}}))
    assert (
        main(
            [
                "--config",
                str(config),
                "generate",
                "--adapter",
                "does-not-exist.py",
                "--dataset",
                "popqa",
                "--split",
                "test",
            ]
        )
        == 2
    )
