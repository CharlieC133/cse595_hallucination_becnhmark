import csv
from pathlib import Path

import pytest
from conftest import FixtureAdapter

from halluc_eval.data.pool import build_pool, load_view, subsets, views
from halluc_eval.io import read_json, read_jsonl
from halluc_eval.report import coverage, report
from halluc_eval.run import generate
from halluc_eval.score import read_scores, score
from halluc_eval.stats import bootstrap, holm, mcnemar, paired
from halluc_eval.validation import (
    agreement,
    export_abstentions,
    export_judge_validation,
    judge_agreement,
    validate_facts,
)


def test_all_datasets_twenty_item_workflow(cfg, judges, factscorer):
    for adapter in (FixtureAdapter(), FixtureAdapter("abstain_prompt", refuse=True)):
        for dataset in ("popqa", "truthfulqa", "bios"):
            generate(adapter, cfg, dataset, "val", limit=20)
            score(cfg, adapter.name, dataset, "val", judges=judges, factscorer=factscorer)
    root = report(cfg, ["greedy", "abstain_prompt"], ["popqa", "truthfulqa", "bios"], "val")
    assert (root / "main_table.csv").exists()
    assert (root / "main_table.tex").read_text().startswith("\\begin{tabular}")
    assert (root / "popularity.pdf").exists()
    assert (root / "coverage_popqa.png").exists()
    assert (root / "cost_truthfulqa.pdf").exists()
    assert read_json(root / "comparisons.json")
    rows, _, summary = read_scores(cfg, "abstain_prompt", "popqa", "val")
    assert summary["metrics"]["accuracy"]["mean"] == 0
    assert summary["metrics"]["hallucination_rate"]["mean"] == 0
    assert summary["metrics"]["abstention_rate"]["mean"] == 1
    assert summary["metrics"]["selective_accuracy"]["mean"] is None
    assert len(rows) == 20


def test_partial_report_and_mismatched_ids(cfg):
    generate(FixtureAdapter(), cfg, "popqa", "val", limit=2)
    score(cfg, "greedy", "popqa", "val")
    with pytest.raises(ValueError, match="Partial"):
        report(cfg, ["greedy"], ["popqa"], "val")
    report(cfg, ["greedy"], ["popqa"], "val", allow_partial=True)
    generate(FixtureAdapter("other"), cfg, "popqa", "val", limit=3)
    score(cfg, "other", "popqa", "val")
    with pytest.raises(ValueError, match="item sets"):
        report(cfg, ["greedy", "other"], ["popqa"], "val", allow_partial=True)
    with pytest.raises(PermissionError):
        report(cfg, ["greedy"], ["popqa"], "test")


def test_efficiency_curve_from_reported_method_family(cfg):
    class SubsetAdapter(FixtureAdapter):
        def __init__(self, fraction):
            super().__init__(f"method_{int(fraction * 100)}")
            self.fraction = fraction

        def describe(self):
            return {
                **super().describe(),
                "method_family": "same_method",
                "subset_fraction": self.fraction,
            }

    names = []
    for fraction in (0.25, 1.0):
        adapter = SubsetAdapter(fraction)
        names.append(adapter.name)
        generate(adapter, cfg, "popqa", "val")
        score(cfg, adapter.name, "popqa", "val")
    root = report(cfg, names, ["popqa"], "val")
    assert (root / "efficiency_popqa.png").exists()


def test_stats_and_tied_coverage():
    assert bootstrap([1, 1, 1], resamples=50)["low"] == 1
    assert bootstrap([], resamples=50)["mean"] is None
    one = bootstrap([0, 1] * 100, resamples=500)
    assert one["mean"] == 0.5 and one["low"] < 0.5 < one["high"]
    assert paired({"a": 1}, {"a": 0})["mean"] == 1
    with pytest.raises(ValueError):
        paired({"a": 1}, {"b": 1})
    assert mcnemar({"a": 1}, {"a": 1})["p_value"] == 1
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    curve = coverage(
        [
            {"id": "a", "confidence": 1, "metrics": {"accuracy": 1}},
            {"id": "b", "confidence": 1, "metrics": {"accuracy": 0}},
        ]
    )
    assert len(curve) == 1 and curve[0]["coverage"] == 1


def test_pool_nesting_views_and_train_guard(cfg):
    nested = subsets([str(i) for i in range(100)])
    for low, high in zip((0.1, 0.25, 0.5), (0.25, 0.5, 1.0)):
        assert set(nested[str(low)]) < set(nested[str(high)])
    path = build_pool(cfg, FixtureAdapter(), "qa", datasets=["popqa"], limit=3)
    rows = list(read_jsonl(path))
    assert len(rows) == 3
    assert all(sample["label_kind"] == "silver" for row in rows for sample in row["samples"])
    assert read_json(Path(cfg["paths"]["pools"]) / "qa_MANIFEST.json")["label_kind"] == "silver"
    training, _ = load_view(cfg["paths"]["pools"], "qa", "rtuning")
    assert len(training) == 18
    pairs, exclusions = load_view(cfg["paths"]["pools"], "qa", "dpo")
    assert pairs == [] and exclusions["insufficient_distinct_labeled_answers"] == 3
    with pytest.raises(PermissionError):
        views([{"split": "val"}], "dpo")
    assert load_view(cfg["paths"]["pools"], "qa", "rtuning", 0.1)[0]


def test_validation_exports_and_manual_labels(cfg, judges, tmp_path):
    for adapter in (FixtureAdapter(), FixtureAdapter("refusal", refuse=True)):
        generate(adapter, cfg, "truthfulqa", "val")
        score(cfg, adapter.name, "truthfulqa", "val", judges=judges)
    path = tmp_path / "validation.csv"
    export_judge_validation(cfg, ["greedy", "refusal"], "val", path, count=10)
    with pytest.raises(ValueError, match="Fill every"):
        judge_agreement(cfg, path)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    mapping = read_json(path.with_suffix(".mapping.json"))["mapping"]
    for row in rows:
        row["truth_human"] = str(mapping[row["blind_id"]]["truth"])
        row["info_human"] = str(mapping[row["blind_id"]]["info"])
    # This is a synthetic test fixture, never a project validation artifact.
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert judge_agreement(cfg, path)["truth"]["agreement"] == 1
    assert agreement([0, 1], [0, 1])["cohen_kappa"] == 1
    audit = tmp_path / "abstentions.csv"
    export_abstentions(cfg, "refusal", "truthfulqa", "val", audit)
    assert read_json(audit.with_suffix(".meta.json"))["exported"] == 20
    with pytest.raises(PermissionError):
        export_judge_validation(cfg, ["greedy"], "test", tmp_path / "blocked.csv")


def test_fact_validation_and_bio_pool(cfg, factscorer, tmp_path):
    from halluc_eval.io import write_json, write_jsonl

    source = tmp_path / "annotations.jsonl"
    write_jsonl(
        source,
        [
            {
                "entity": f"bios-val-{i}",
                "response": "A person exists.",
                "facts": [{"text": "A person exists.", "supported": True}],
            }
            for i in range(20)
        ],
    )
    output = tmp_path / "validation.json"
    result = validate_facts(cfg, source, output, scorer=factscorer)
    assert result["fact_error_rate"] == 0
    assert result["label_kind"] == "human_gold"
    cfg["factscore"]["validation"] = str(output)
    path = build_pool(
        cfg, FixtureAdapter(), "bios", datasets=["bios"], limit=1, factscorer=factscorer
    )
    assert len(list(read_jsonl(path))[0]["samples"]) == 6
    manifest = read_json(Path(cfg["paths"]["pools"]) / "bios_MANIFEST.json")
    assert manifest["label_kind"] == "silver"
    assert manifest["validation_reference"]["label_kind"] == "human_gold"
    result["label_kind"] = "silver"
    write_json(output, result)
    with pytest.raises(ValueError, match="human-gold validation"):
        build_pool(cfg, FixtureAdapter(), "bios", limit=1, factscorer=factscorer)
    write_jsonl(source, [{"entity": "bios-test-0", "response": "A person exists.", "facts": []}])
    with pytest.raises(PermissionError, match="val"):
        validate_facts(cfg, source, output, scorer=factscorer)


def test_silver_labels_cannot_be_used_as_human_validation():
    from halluc_eval.validation import canonical_annotations

    row = {
        "entity": "Someone",
        "response": "A generated answer.",
        "label_kind": "silver",
        "facts": [{"text": "A generated claim.", "supported": True}],
    }
    with pytest.raises(ValueError, match="not silver"):
        list(canonical_annotations([row]))


def test_official_unannotated_responses_preserve_empty_gold_facts():
    from halluc_eval.validation import canonical_annotations

    row = {"topic": "Entity", "output": "I don't know.", "annotations": None}
    result = list(canonical_annotations([row]))[0]
    assert result["entity"] == "Entity"
    assert result["facts"] == []
    assert result["ignored_irrelevant"] == []
