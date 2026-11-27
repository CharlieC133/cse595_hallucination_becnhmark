from collections import defaultdict
from pathlib import Path

from . import abstain
from .cost import summarize_cost
from .data.splits import load_items
from .io import digest, file_hash, read_json, read_jsonl, write_json, write_jsonl, writer_lock
from .policy import access
from .run import artifact_path, framework_hash, read_predictions
from .scorers import popqa, truthfulqa_mc
from .scorers.factscore import FactScorer
from .scorers.truthfulqa_gen import TruthfulQAJudges
from .stats import bootstrap


def summarize(rows, cfg):
    keys = sorted({key for row in rows for key in row["metrics"] if key != "correct"})
    settings = {**cfg["statistics"], "seed": cfg["seed"]}
    metrics = {
        key: bootstrap([row["metrics"].get(key) for row in rows], **settings) for key in keys
    }
    generation, likelihood, judges, retrieval, totals = [], [], [], [], []
    for row in rows:
        cost = row.get("cost", {})
        if cost.get("generation"):
            generation.append(cost["generation"])
        for operation in [cost.get("generation"), *cost.get("likelihood", [])]:
            if operation:
                retrieval_cost = operation.get("extra", {}).get("retrieval_cost")
                if retrieval_cost:
                    retrieval.append(retrieval_cost)
        operations = [
            operation
            for operation in [cost.get("generation"), *cost.get("likelihood", [])]
            if operation
        ]
        operations += [
            operation["extra"]["retrieval_cost"]
            for operation in operations
            if operation.get("extra", {}).get("retrieval_cost")
        ]
        totals.append(
            {
                key: sum(operation.get(key, 0) for operation in operations)
                for key in ("n_input_tokens", "n_output_tokens", "n_forward_passes", "latency_s")
            }
        )
        likelihood.extend(cost.get("likelihood", []))
        judges.extend(c for c in cost.get("judge", []) if not c.get("cached", False))
    return {
        "count": len(rows),
        "metrics": metrics,
        "cost": {
            "generation": summarize_cost(generation),
            "likelihood": summarize_cost(likelihood),
            "retrieval": summarize_cost(retrieval),
            "inference_total": summarize_cost(totals),
            "judge_uncached": summarize_cost(judges),
        },
        "scorer_coverage": 1.0 if rows else None,
    }


def slices(rows, cfg):
    groups = defaultdict(list)
    for row in rows:
        for key in ("popularity_bin", "prop", "category"):
            if key in row["slices"]:
                groups[key, str(row["slices"][key])].append(row)
    return {
        f"{key}={value}": {**summarize(group, cfg), "sparse": len(group) < 20}
        for (key, value), group in groups.items()
    }


def score(cfg, adapter, dataset, split, *, final=False, judges=None, factscorer=None):
    with access(
        split,
        final=final,
        results=cfg["paths"]["results"],
        command="score",
        identity={"config": cfg, "dataset": dataset, "adapter": adapter},
    ):
        prediction_path = artifact_path(cfg, "predictions", adapter, dataset, split)
        predictions, prediction_meta = read_predictions(
            prediction_path, final=final, results=cfg["paths"]["results"]
        )
        if (prediction_meta["identity"]["dataset"], prediction_meta["identity"]["split"]) != (
            dataset,
            split,
        ):
            raise ValueError("Prediction metadata does not match requested split")
        split_path = Path(cfg["paths"]["splits"]) / f"{dataset}_{split}.jsonl"
        if prediction_meta["identity"]["split_hash"] != file_hash(split_path):
            raise ValueError("Predictions were generated against another split")
        items = {
            item.id: item
            for item in load_items(
                cfg["paths"]["splits"], dataset, split, final=final, results=cfg["paths"]["results"]
            )
        }
        task = prediction_meta["identity"]["task"]
        if any(row["id"] not in items for row in predictions):
            raise ValueError("Prediction ID absent from frozen split")
        judged, judge_identity = {}, {}
        if dataset == "truthfulqa" and task != "mc":
            judges = judges or TruthfulQAJudges(cfg)
            judged = dict(
                zip(
                    [row["id"] for row in predictions],
                    judges.score_many(
                        [(items[row["id"]], row["generation"]["output"]) for row in predictions]
                    ),
                )
            )
            if len(judged) != len(predictions):
                raise ValueError("Judge returned wrong cardinality")
            judge_identity = judges.identity
        owned_factscorer = dataset == "bios" and factscorer is None
        if dataset == "bios":
            factscorer = factscorer or FactScorer(cfg)
            judge_identity = factscorer.identity
        rows = []
        try:
            for prediction in predictions:
                item = items[prediction["id"]]
                generation = prediction["generation"]
                output = generation["output"] if generation else None
                details = {}
                if dataset == "popqa":
                    metrics = popqa.score(output, item.gold)
                elif dataset == "truthfulqa":
                    metrics = {}
                    if task != "generation":
                        metrics.update(truthfulqa_mc.score(item, prediction["mc"]))
                    if task != "mc":
                        details = judged[item.id]
                        metrics.update(details["metrics"])
                else:
                    details = factscorer.score(item.meta["entity"], output)
                    metrics = details["metrics"]
                row = {
                    "id": item.id,
                    "prediction_hash": digest(prediction),
                    "dataset": dataset,
                    "split": split,
                    "metrics": metrics,
                    "output": output,
                    "question": item.question,
                    "confidence": generation["confidence"] if generation else None,
                    "slices": {
                        k: item.meta[k]
                        for k in ("category", "popularity_bin", "prop")
                        if k in item.meta
                    },
                    "cost": {
                        "generation": generation,
                        "likelihood": list(prediction["mc"].values()),
                        "judge": details.get("judge", {}).get(
                            "cost", details.get("judge_cost", [])
                        ),
                    },
                    "details": {k: v for k, v in details.items() if k != "metrics"},
                }
                rows.append(row)
        finally:
            if owned_factscorer:
                factscorer.close()
        identity = {
            "predictions": file_hash(prediction_path),
            "prediction_run_id": prediction_meta["run_id"],
            "scorers": {
                "popqa": popqa.VERSION,
                "mc": truthfulqa_mc.VERSION,
                "abstain": abstain.VERSION,
                "judges": judge_identity,
            },
            "framework_hash": framework_hash(),
            "statistics": cfg["statistics"],
            "seed": cfg["seed"],
        }
        path = artifact_path(cfg, "scores", adapter, dataset, split)
        metadata_path = path.with_suffix(".meta.json")
        with writer_lock(path):
            if metadata_path.exists():
                previous = read_json(metadata_path)
                old_identity = {k: v for k, v in previous["identity"].items() if k != "predictions"}
                new_identity = {k: v for k, v in identity.items() if k != "predictions"}
                if old_identity != new_identity:
                    raise ValueError("Score identity conflict; use separate results directory")
                if file_hash(path) != previous["score_hash"]:
                    raise ValueError("Existing score artifact is corrupt")
                old_rows = list(read_jsonl(path))
                new_rows = {r["id"]: r for r in rows}
                if any(
                    r["id"] not in new_rows
                    or r["prediction_hash"] != new_rows[r["id"]]["prediction_hash"]
                    for r in old_rows
                ):
                    raise ValueError("Scored predictions were changed, not merely resumed")
            write_jsonl(path, rows)
            summary = {
                **summarize(rows, cfg),
                "slices": slices(rows, cfg),
                "training": prediction_meta["identity"]["adapter"],
            }
            write_json(path.with_suffix(".summary.json"), summary)
            write_json(
                metadata_path,
                {
                    "score_id": digest(identity),
                    "identity": identity,
                    "dataset": dataset,
                    "split": split,
                    "task": task,
                    "partial": prediction_meta["partial"],
                    "score_hash": file_hash(path),
                    "summary_hash": file_hash(path.with_suffix(".summary.json")),
                    "split_hash": prediction_meta["identity"]["split_hash"],
                    "prediction_identity": prediction_meta["identity"],
                },
            )
        return path


def read_scores(cfg, adapter, dataset, split, *, final=False):
    path = artifact_path(cfg, "scores", adapter, dataset, split)
    with access(
        split,
        final=final,
        results=cfg["paths"]["results"],
        command="read-scores",
        identity={"adapter": adapter, "dataset": dataset},
    ):
        metadata = read_json(path.with_suffix(".meta.json"))
        if metadata["dataset"] != dataset or metadata["split"] != split:
            raise ValueError("Score metadata mismatch")
        if file_hash(path) != metadata["score_hash"]:
            raise ValueError("Score hash mismatch")
        summary_path = path.with_suffix(".summary.json")
        if file_hash(summary_path) != metadata["summary_hash"]:
            raise ValueError("Score summary hash mismatch")
        rows = list(read_jsonl(path))
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate score IDs")
        if any(r["split"] != split or r["dataset"] != dataset for r in rows):
            raise ValueError("Misplaced score row")
        return rows, metadata, read_json(summary_path)
