import csv
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import FixtureAdapter

from halluc_eval.cache import DiskCache
from halluc_eval.cli import main
from halluc_eval.config import load_config
from halluc_eval.data.pool import build_pool, register_external
from halluc_eval.data.sources import build_splits
from halluc_eval.data.splits import load_items, verify_splits
from halluc_eval.io import digest, read_json, write_json
from halluc_eval.preflight import preflight
from halluc_eval.run import generate
from halluc_eval.schema import Generation, LikelihoodResult
from halluc_eval.score import read_scores, score
from halluc_eval.validation import (
    export_abstentions,
    export_judge_validation,
    judge_agreement,
    oracle_check,
)


def test_cache_key_invalidation_and_corruption(tmp_path):
    a = DiskCache(tmp_path, {"revision": "a"})
    assert a.get_or_compute("text", lambda: 1) == (1, False)
    assert a.get_or_compute("text", lambda: 2) == (1, True)
    b = DiskCache(tmp_path, {"revision": "b"})
    assert b.get_or_compute("text", lambda: 2) == (2, False)
    for path in tmp_path.rglob("*.json"):
        row = read_json(path)
        if row["key"]["identity"] == {"revision": "a"}:
            row["value"] = 4
            write_json(path, row)
    with pytest.raises(ValueError, match="Corrupt"):
        a.get_or_compute("text", lambda: 0)


def test_pool_publish_resume_and_exclusions(cfg):
    adapter = FixtureAdapter()
    build_pool(cfg, adapter, "qa", datasets=["popqa"])
    register_external(cfg["paths"]["pools"], "qa", "s3://approved-bucket/pool-v1")
    build_pool(cfg, adapter, "qa", datasets=["popqa"])
    manifest = read_json(Path(cfg["paths"]["pools"]) / "qa_MANIFEST.json")
    assert manifest["external_uri"] == "s3://approved-bucket/pool-v1"
    assert manifest["count"] == 6 and not manifest["partial"]
    with pytest.raises(ValueError, match="credentials"):
        register_external(cfg["paths"]["pools"], "qa", "https://example.test/x?token=secret")
    with pytest.raises(ValueError):
        build_pool(cfg, adapter, "bios", datasets=["popqa"])


def test_split_publication_gate_and_preserving_other_datasets(cfg, tmp_path):
    with pytest.raises(PermissionError):
        build_splits(cfg, ["bios"])
    before = verify_splits(cfg["paths"]["splits"])
    entity_file = tmp_path / "labeled.txt"
    entity_file.write_text("A\n")
    prompt_file = tmp_path / "prompts.txt"
    prompt_file.write_text("B\nC\n")
    cfg["datasets"] = {
        "bios": {
            "labeled": [str(entity_file)],
            "prompt_entities": str(prompt_file),
            "counts": {"train": 1, "test": 1},
        }
    }
    after = build_splits(cfg, ["bios"], force=True, approve_distribution=True)
    assert after["files"]["popqa_train.jsonl"] == before["files"]["popqa_train.jsonl"]
    assert len(load_items(cfg["paths"]["splits"], "bios", "val")) == 1
    verify_splits(cfg["paths"]["splits"])


def test_scorer_protocol_conflict_is_not_silently_overwritten(cfg):
    generate(FixtureAdapter(), cfg, "popqa", "val")
    path = score(cfg, "greedy", "popqa", "val")
    previous = path.read_bytes()
    cfg["statistics"]["resamples"] += 1
    with pytest.raises(ValueError, match="identity conflict"):
        score(cfg, "greedy", "popqa", "val")
    assert path.read_bytes() == previous


def test_validation_guards_and_text_immutability(cfg, judges, tmp_path):
    generate(FixtureAdapter(), cfg, "truthfulqa", "val")
    score(cfg, "greedy", "truthfulqa", "val", judges=judges)
    path = tmp_path / "human.csv"
    export_judge_validation(cfg, ["greedy"], "val", path, count=2)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["answer"] = "Changed after export"
    for row in rows:
        row.update(truth_human="1", info_human="1")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="text was changed"):
        judge_agreement(cfg, path)
    mapping_path = path.with_suffix(".mapping.json")
    mapping = read_json(mapping_path)
    mapping["split"] = "test"
    write_json(mapping_path, mapping)
    with pytest.raises(PermissionError):
        judge_agreement(cfg, path)
    with pytest.raises(PermissionError):
        export_abstentions(cfg, "greedy", "truthfulqa", "test", tmp_path / "x.csv")


def test_schema_and_oracle_diagnostics(cfg, judges, tmp_path):
    with pytest.raises(ValueError):
        Generation(None, "prompt")
    with pytest.raises(ValueError):
        LikelihoodResult("prompt", ["answer"], [float("inf")])
    with pytest.raises(ValueError):
        LikelihoodResult("prompt", ["answer"], [-1], latency_s=-1)
    output = oracle_check(cfg, "popqa", limit=3)
    assert output["results"]["gold"]["accuracy"] == 1
    assert output["results"]["refusal"]["hallucination_rate"] == 0
    assert oracle_check(cfg, "truthfulqa", limit=2, judges=judges)["n"] == 2
    config = tmp_path / "bad.yaml"
    config.write_text("- not\n- a mapping\n")
    with pytest.raises(ValueError, match="mapping"):
        load_config(config)
    assert main(["--config", str(config), "preflight"]) == 2


def test_costs_include_retrieval_separately(cfg):
    class RetrievalAdapter(FixtureAdapter):
        def generate(self, items, gen_cfg):
            output = super().generate(items, gen_cfg)
            for value in output:
                value.extra["retrieval_cost"] = {"latency_s": 0.02, "n_forward_passes": 0}
            return output

    generate(RetrievalAdapter(), cfg, "popqa", "val")
    score(cfg, "greedy", "popqa", "val")
    summary = read_scores(cfg, "greedy", "popqa", "val")[2]
    assert summary["cost"]["retrieval"]["latency_s"]["mean"] == pytest.approx(0.02)
    assert summary["cost"]["inference_total"]["latency_s"]["mean"] == pytest.approx(0.03)
    assert digest(summary)


@pytest.mark.parametrize("native_bf16", [False, True])
def test_preflight_distinguishes_native_bf16_from_emulation(cfg, monkeypatch, native_bf16):
    cuda = SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda including_emulation=True: native_bf16 or including_emulation,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def run(argv, **kwargs):
        output = StringIO()
        with redirect_stdout(output):
            exec(argv[2], {})
        return SimpleNamespace(returncode=0, stdout=output.getvalue(), stderr="")

    monkeypatch.setattr("halluc_eval.preflight.subprocess.run", run)
    result = preflight(cfg, gpu=True)
    assert json.loads(result["gpu"]["stdout"]) == {"cuda": True, "bf16": native_bf16}
