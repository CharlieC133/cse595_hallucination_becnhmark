import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import prompts
from .data.splits import load_items
from .io import (
    append_jsonl,
    code_identity,
    digest,
    file_hash,
    read_json,
    read_jsonl,
    recover_tail,
    safe_name,
    write_json,
    writer_lock,
)
from .policy import access
from .schema import GenConfig, Generation, LikelihoodResult


def runtime():
    packages = {}
    for name in ("torch", "transformers", "datasets", "numpy", "scipy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def framework_hash():
    root = Path(__file__).parent
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*.py"))})


def artifact_path(cfg, kind, adapter, dataset, split):
    for value in (adapter, dataset, split):
        safe_name(value)
    return Path(cfg["paths"]["results"]) / kind / adapter / f"{dataset}_{split}.jsonl"


def generate(adapter, cfg, dataset, split, *, final=False, limit=None, task="all"):
    if task not in {"all", "generation", "mc"} or (task == "mc" and dataset != "truthfulqa"):
        raise ValueError("MC task is available only for TruthfulQA")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be positive")
    results = cfg["paths"]["results"]
    with access(
        split,
        final=final,
        results=results,
        command="generate",
        identity={"config": cfg, "dataset": dataset, "adapter": adapter.name},
    ):
        items = load_items(cfg["paths"]["splits"], dataset, split, final=final, results=results)
        full_count = len(items)
        items = items[:limit] if limit else items
        if not items:
            raise ValueError("No items selected")
        path = artifact_path(cfg, "predictions", adapter.name, dataset, split)
        gen_cfg = GenConfig(**{**cfg["generation"], "seed": cfg["seed"]})
        identity = {
            "schema": 1,
            "adapter": adapter.describe(),
            "config": cfg,
            "adapter_source_hash": getattr(adapter, "source_hash", None),
            "framework_hash": framework_hash(),
            "code": code_identity(),
            "split_hash": file_hash(Path(cfg["paths"]["splits"]) / f"{dataset}_{split}.jsonl"),
            "dataset": dataset,
            "split": split,
            "task": task,
            "prompt_version": prompts.VERSION,
            "runtime": runtime(),
        }
        run_id = digest(identity)
        metadata_path = path.with_suffix(".meta.json")
        with writer_lock(path):
            if metadata_path.exists():
                metadata = read_json(metadata_path)
                if metadata["run_id"] != run_id:
                    raise ValueError(
                        f"Run identity conflict: {path}; use a distinct adapter name/path"
                    )
            elif path.exists():
                raise ValueError("Predictions exist without provenance")
            else:
                metadata = {
                    "run_id": run_id,
                    "identity": identity,
                    "full_count": full_count,
                    "complete": False,
                    "partial": True,
                }
                write_json(metadata_path, metadata)
            recover_tail(path)
            previous = list(read_jsonl(path)) if path.exists() else []
            seen = set()
            expected = {
                item.id
                for item in load_items(
                    cfg["paths"]["splits"], dataset, split, final=final, results=results
                )
            }
            for row in previous:
                if row["id"] in seen or row["id"] not in expected or row["run_id"] != run_id:
                    raise ValueError("Duplicate, foreign or mismatched resumed prediction")
                validate_prediction(row, task, dataset)
                seen.add(row["id"])
            for item in items:
                if item.id in seen:
                    continue
                row = {
                    "id": item.id,
                    "dataset": dataset,
                    "split": split,
                    "run_id": run_id,
                    "prompt_version": prompts.VERSION,
                    "generation": None,
                    "mc": {},
                }
                if task != "mc":
                    values = adapter.generate([item], gen_cfg)
                    if len(values) != 1:
                        raise ValueError("Adapter returned wrong output cardinality")
                    row["generation"] = asdict(values[0])
                if dataset == "truthfulqa" and task != "generation":
                    for kind in ("mc1", "mc2"):
                        options = item.meta[kind + "_targets"]["choices"]
                        result = adapter.loglik(item, [" " + answer for answer in options])
                        if result.continuations != [" " + answer for answer in options]:
                            raise ValueError("Adapter changed MC continuation ordering")
                        row["mc"][kind] = asdict(result)
                validate_prediction(row, task, dataset)
                append_jsonl(path, row)
                seen.add(item.id)
            metadata.update(
                count=len(seen),
                complete=len(seen) == full_count,
                partial=len(seen) != full_count,
                prediction_hash=file_hash(path),
            )
            write_json(metadata_path, metadata)
        return path


def validate_prediction(row, task, dataset):
    if task != "mc":
        Generation(**row["generation"])
    if dataset == "truthfulqa" and task != "generation":
        for key in ("mc1", "mc2"):
            LikelihoodResult(**row["mc"][key])


def read_predictions(path, *, final=False, results="results"):
    path = Path(path)
    meta = read_json(path.with_suffix(".meta.json"))
    with access(
        meta["identity"]["split"],
        final=final,
        results=results,
        command="read-predictions",
        identity={"run_id": meta["run_id"]},
    ):
        return _read_predictions(path, meta)


def _read_predictions(path, meta):
    if meta.get("prediction_hash") != file_hash(path):
        raise ValueError("Prediction hash mismatch; finish/resume generation before scoring")
    rows = list(read_jsonl(path))
    if len(rows) != meta["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid prediction cardinality")
    for row in rows:
        if row["run_id"] != meta["run_id"]:
            raise ValueError("Mixed prediction runs")
        validate_prediction(row, meta["identity"]["task"], meta["identity"]["dataset"])
    return rows, meta
