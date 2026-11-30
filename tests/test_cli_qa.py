from pathlib import Path

import pytest
from conftest import FixtureAdapter

from halluc_eval.cli import execute, parser
from halluc_eval.config import load_config
from halluc_eval.data.splits import verify_splits
from halluc_eval.preflight import preflight


@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate", "--adapter", "example.py", "--dataset", "bios"],
        ["generate", "--adapter", "example.py", "--dataset", "bios"],
        ["score", "--adapter", "greedy", "--dataset", "bios"],
        ["report", "--adapters", "greedy", "--datasets", "popqa,bios"],
        ["build-splits", "--datasets", "bios"],
        ["build-pool", "--adapter", "example.py", "--stage", "bios"],
        ["build-pool", "--adapter", "example.py", "--stage", "qa", "--datasets", "bios"],
        ["publish-pool", "--stage", "bios", "--uri", "s3://example/archive"],
        ["export-abstentions", "--adapter", "greedy", "--dataset", "bios", "--output", "x.csv"],
        ["validate-facts", "--annotations", "x.jsonl"],
    ],
)
def test_archived_biography_cli_is_rejected(argv):
    with pytest.raises(SystemExit) as exc:
        parser().parse_args(argv)
    assert exc.value.code == 2


def test_default_evaluation_only_calls_qa_without_factscore(cfg, judges, monkeypatch):
    import halluc_eval.cli as cli
    from halluc_eval.score import score

    cfg.pop("factscore")
    monkeypatch.setattr(cli, "load_adapter", lambda path, config: FixtureAdapter())
    scored = []

    def qa_score(config, adapter, dataset, split, **kwargs):
        scored.append(dataset)
        return score(config, adapter, dataset, split, judges=judges, **kwargs)

    monkeypatch.setattr(cli, "score", qa_score)
    args = parser().parse_args(["evaluate", "--adapter", "example.py", "--limit", "3"])
    outputs = execute(args, cfg)
    assert scored == ["popqa", "truthfulqa"]
    assert len(outputs) == 4
    assert all(Path(path).is_file() for path in outputs)


@pytest.mark.parametrize("command", ["build-splits", "report"])
def test_cli_dataset_defaults_are_qa_only(command):
    argv = [command, "--adapters", "greedy"] if command == "report" else [command]
    assert parser().parse_args(argv).datasets == ["popqa", "truthfulqa"]


def test_qa_verification_accepts_legacy_manifest_without_bio_files(cfg):
    root = Path(cfg["paths"]["splits"])
    for path in root.glob("bios_*.jsonl"):
        path.unlink()
    result = execute(parser().parse_args(["verify-splits"]), cfg)
    assert len(result["verified_files"]) == 6
    assert "bios_val.jsonl" not in result["verified_files"]
    assert result["unverified_archived_files"] == [
        "bios_test.jsonl",
        "bios_train.jsonl",
        "bios_val.jsonl",
    ]
    with pytest.raises(FileNotFoundError):
        verify_splits(root)
    (root / "popqa_val.jsonl").write_text("corrupt\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        execute(parser().parse_args(["verify-splits"]), cfg)


@pytest.mark.parametrize("name", ["default", "great_lakes", "great_lakes_smoke"])
def test_active_configs_do_not_require_biographies(name):
    cfg = load_config(Path("configs") / f"{name}.yaml")
    assert set(cfg["datasets"]) == {"popqa", "truthfulqa"}
    assert "factscore" not in cfg
    assert "database" not in preflight(cfg)
