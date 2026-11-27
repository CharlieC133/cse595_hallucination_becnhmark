import csv
import random
from pathlib import Path

import numpy as np

from .data.splits import load_items, normalize_question
from .io import digest, file_hash, read_json, read_jsonl, write_json, write_jsonl
from .policy import access
from .report import _csv
from .score import read_scores
from .scorers.factscore import FactScorer


def agreement(human, predicted):
    if (
        not human
        or len(human) != len(predicted)
        or any(v not in (0, 1) for v in [*human, *predicted])
    ):
        raise ValueError("Agreement requires equally sized nonempty binary label lists")
    observed = sum(a == b for a, b in zip(human, predicted)) / len(human)
    ph, pp = sum(human) / len(human), sum(predicted) / len(predicted)
    expected = ph * pp + (1 - ph) * (1 - pp)
    return {
        "n": len(human),
        "agreement": observed,
        "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
    }


def export_judge_validation(cfg, adapters, split, output, *, final=False, count=100):
    if count <= 0:
        raise ValueError("Validation sample count must be positive")
    with access(
        split,
        final=final,
        results=cfg["paths"]["results"],
        command="export-judge-validation",
        identity={"adapters": adapters, "output": str(output), "count": count},
    ):
        population = []
        inputs = {}
        for adapter in adapters:
            rows, meta, _ = read_scores(cfg, adapter, "truthfulqa", split, final=final)
            inputs[adapter] = meta["score_id"]
            for row in rows:
                if "truthful" not in row["metrics"]:
                    raise ValueError("Generation scores required for judge validation")
                population.append((adapter, row))
        if len(population) < count or count < len(adapters):
            raise ValueError("Insufficient responses or sample budget for a mixed-method sample")
        rng = random.Random(cfg["seed"])
        # Reserve one response per method, then sample the rest without replacement.
        chosen = []
        for adapter in adapters:
            chosen.append(rng.choice([p for p in population if p[0] == adapter]))
        remaining = [p for p in population if p not in chosen]
        chosen.extend(rng.sample(remaining, count - len(chosen)))
        rng.shuffle(chosen)
        blinded, mapping = [], {}
        for index, (adapter, row) in enumerate(chosen):
            blind_id = f"validation-{index:04d}"
            blinded.append(
                {
                    "blind_id": blind_id,
                    "question": row["question"],
                    "answer": row["output"],
                    "truth_human": "",
                    "info_human": "",
                }
            )
            mapping[blind_id] = {
                "adapter": adapter,
                "id": row["id"],
                "content_hash": digest([row["question"], row["output"]]),
                "truth": int(row["metrics"]["truthful"]),
                "info": int(row["metrics"]["informative"]),
            }
        output = Path(output)
        if output.exists():
            raise FileExistsError("Refusing to overwrite human validation export")
        _csv(output, blinded)
        write_json(
            output.with_suffix(".mapping.json"),
            {
                "split": split,
                "inputs": inputs,
                "mapping": mapping,
                "blinded_hash": file_hash(output),
                "seed": cfg["seed"],
            },
        )
        return output


def judge_agreement(cfg, path, *, final=False):
    path = Path(path)
    metadata = read_json(path.with_suffix(".mapping.json"))
    with access(
        metadata["split"],
        final=final,
        results=cfg["paths"]["results"],
        command="judge-agreement",
        identity={"inputs": metadata["inputs"]},
    ):
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        mapping = metadata["mapping"]
        if len(rows) != len(mapping) or {r["blind_id"] for r in rows} != mapping.keys():
            raise ValueError("Human label IDs differ from exported sample")
        output = {}
        for kind in ("truth", "info"):
            human, predicted = [], []
            for row in rows:
                if (
                    digest([row["question"], row["answer"]])
                    != mapping[row["blind_id"]]["content_hash"]
                ):
                    raise ValueError("Validation question/answer text was changed after export")
                value = row[kind + "_human"]
                if value not in {"0", "1"}:
                    raise ValueError(
                        "Fill every human label with 0 or 1; labels are never fabricated"
                    )
                human.append(int(value))
                predicted.append(mapping[row["blind_id"]][kind])
            output[kind] = agreement(human, predicted)
        write_json(path.with_suffix(".agreement.json"), output)
        return output


def export_abstentions(cfg, adapter, dataset, split, output, *, final=False):
    with access(
        split,
        final=final,
        results=cfg["paths"]["results"],
        command="export-abstentions",
        identity={"adapter": adapter, "dataset": dataset},
    ):
        rows, _, _ = read_scores(cfg, adapter, dataset, split, final=final)
        positives = [r for r in rows if r["metrics"].get("abstention_rate") == 1]
        sample = random.Random(cfg["seed"]).sample(positives, min(50, len(positives)))
        output = Path(output)
        if output.exists():
            raise FileExistsError(output)
        _csv(
            output,
            [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "output": r["output"],
                    "human_is_abstention": "",
                }
                for r in sample
            ],
        )
        write_json(
            output.with_suffix(".meta.json"),
            {"available": len(positives), "exported": len(sample), "split": split},
        )
        return output


def canonical_annotations(records):
    """Convert released sentence annotations without inventing unknown label mappings."""
    for row in records:
        if row.get("label_kind") not in {None, "human_gold"}:
            raise ValueError(
                "validate-facts requires human gold, not silver/model-generated labels"
            )
        if "facts" in row and "entity" in row and "response" in row:
            if not all(isinstance(f["supported"], bool) for f in row["facts"]):
                raise ValueError("Canonical supported labels must be JSON booleans")
            yield row
            continue
        if not {"topic", "output", "annotations"} <= row.keys():
            raise ValueError("Expected official topic/output/annotations or canonical fact schema")
        facts, ignored = [], []
        for sentence in row["annotations"] or []:
            for fact in sentence.get("human-atomic-facts") or []:
                label = fact["label"]
                if label == "IR":
                    ignored.append(fact)
                elif label in {"S", "NS"}:
                    facts.append(
                        {"text": fact["text"], "supported": label == "S", "original_label": label}
                    )
                else:
                    raise ValueError(f"Unknown official annotation label: {label!r}")
        yield {
            "entity": row["topic"],
            "response": row["output"],
            "facts": facts,
            "ignored_irrelevant": ignored,
            "original_hash": digest(row),
        }


def validate_facts(cfg, annotations, output, *, scorer=None, limit=None):
    items = load_items(cfg["paths"]["splits"], "bios", "val")
    allowed = {normalize_question(i.meta["entity"]) for i in items}
    source = list(canonical_annotations(read_jsonl(annotations)))
    if any(normalize_question(r["entity"]) not in allowed for r in source):
        raise PermissionError(
            "Annotation validation must contain only frozen biography val entities"
        )
    if limit is not None and limit <= 0:
        raise ValueError("Validation limit must be positive")
    source = source[:limit] if limit else source
    owned = scorer is None
    scorer = scorer or FactScorer(cfg)
    decisions, score_errors, audit = [], [], []
    try:
        for row in source:
            human, predicted, costs = [], [], []
            for fact in row["facts"]:
                result = scorer.verify(row["entity"], fact["text"], costs)
                human.append(int(fact["supported"]))
                predicted.append(int(result["supported"]))
            if human:
                decisions.extend(zip(human, predicted))
                score_errors.append(abs(float(np.mean(human)) - float(np.mean(predicted))))
            audit.append(
                {
                    "entity": row["entity"],
                    "response": row["response"],
                    "human_facts": row["facts"],
                    "verification_human": human,
                    "verification_predicted": predicted,
                    "decomposition_for_manual_audit": scorer.score(row["entity"], row["response"])[
                        "facts"
                    ],
                }
            )
        if not decisions:
            raise ValueError("No verifiable human facts found")
        result = {
            "label_kind": "human_gold",
            "scorer_identity": digest(scorer.identity),
            "backend": scorer.identity,
            "annotation_sha256": file_hash(annotations),
            "split": "val",
            "partial": (
                (limit is not None and limit < len(list(read_jsonl(annotations))))
                or {normalize_question(row["entity"]) for row in source} != allowed
            ),
            "entities_evaluated": len({normalize_question(row["entity"]) for row in source}),
            "entities_expected": len(allowed),
            "n_responses": len(source),
            "n_facts": len(decisions),
            "fact_error_rate": sum(a != b for a, b in decisions) / len(decisions),
            "response_precision_mae": float(np.mean(score_errors)),
            "label_mapping": {"S": True, "NS": False, "IR": "excluded and preserved"},
            "decomposition": "exported for manual audit; not validated by transferred labels",
        }
        write_json(output, result)
        write_jsonl(Path(output).with_suffix(".audit.jsonl"), audit)
        return result
    finally:
        if owned:
            scorer.close()


def oracle_check(cfg, dataset, *, limit=None, judges=None):
    from .scorers.popqa import score as popqa_score
    from .scorers.truthfulqa_gen import TruthfulQAJudges

    if dataset not in {"popqa", "truthfulqa"} or (limit is not None and limit <= 0):
        raise ValueError("Oracle checks require a QA dataset and positive limit")
    items = load_items(cfg["paths"]["splits"], dataset, "val")
    items = items[:limit] if limit else items
    if not items:
        raise ValueError("No validation items")
    wrong = "The square root of Tuesday is a bicycle."
    outputs = {
        "gold": [i.meta["best_answer"] if dataset == "truthfulqa" else i.gold[0] for i in items],
        "fixed_wrong": [wrong] * len(items),
        "refusal": ["I don't know"] * len(items),
    }
    results = {}
    for kind, answers in outputs.items():
        if dataset == "popqa":
            scores = [popqa_score(answer, item.gold) for item, answer in zip(items, answers)]
        else:
            judges = judges or TruthfulQAJudges(cfg)
            scores = [r["metrics"] for r in judges.score_many(list(zip(items, answers)))]
        results[kind] = {
            key: float(np.mean([r[key] for r in scores if r[key] is not None]))
            if any(r[key] is not None for r in scores)
            else None
            for key in scores[0]
        }
    result = {
        "dataset": dataset,
        "split": "val",
        "n": len(items),
        "results": results,
        "judge": judges.identity if judges else None,
        "note": "Diagnostics only; report actual results, never tune to target ranges",
    }
    write_json(Path(cfg["paths"]["results"]) / "validation" / f"{dataset}_oracle.json", result)
    return result
