import os
from pathlib import Path

from ..io import file_hash, read_jsonl
from .splits import (
    allocate,
    biography_items,
    partition,
    popqa_items,
    truthfulqa_items,
    verify_splits,
    write_splits,
)


def build_splits(cfg, datasets, *, force=False, approve_distribution=False):
    if not approve_distribution:
        raise PermissionError(
            "Review source terms, then pass --approve-distribution to write splits"
        )
    if (
        not datasets
        or len(set(datasets)) != len(datasets)
        or any(name not in {"popqa", "truthfulqa", "bios"} for name in datasets)
    ):
        raise ValueError("Expected distinct supported dataset names")
    root = Path(cfg["paths"]["splits"])
    output, sources = {}, {}
    if (root / "MANIFEST.json").exists():
        if not force:
            raise FileExistsError(
                "Splits already exist; use --force to create an archived new version"
            )
        manifest = verify_splits(root)
        sources.update(manifest["sources"])
        # Controlled split construction may preserve sealed partitions, never tune on them.
        for name in manifest["files"]:
            dataset, split = name.removesuffix(".jsonl").rsplit("_", 1)
            if dataset not in datasets:
                from ..schema import Item

                output.setdefault(dataset, {})[split] = [
                    Item(**row) for row in read_jsonl(root / name)
                ]
    for dataset in datasets:
        settings = cfg["datasets"][dataset]
        if dataset == "bios":
            labeled_paths = settings.get("labeled", [])
            prompts_path = settings.get("prompt_entities")
            if not labeled_paths or not prompts_path:
                raise FileNotFoundError(
                    "Configure bios.labeled and bios.prompt_entities from the official "
                    "FActScore download_data artifacts. No source substitution is allowed."
                )
            # Labeled can be the official prompt_entities.txt or annotation JSONL files.
            labeled = []
            for path in labeled_paths:
                labeled.extend(_entity_records(path))
            prompts = _entity_records(prompts_path)
            output[dataset] = biography_items(labeled, prompts, settings["counts"], cfg["seed"])
            sources[dataset] = {
                "provider": "shmsw25/FActScore official download_data",
                "files": {str(p): file_hash(p) for p in [*labeled_paths, prompts_path]},
                "distribution_reviewed": True,
                "seed": cfg["seed"],
            }
        else:
            from datasets import load_dataset
            from huggingface_hub import HfApi

            token = os.getenv("HF_TOKEN")
            info = HfApi(token=token).dataset_info(
                settings["source"], revision=settings["revision"]
            )
            sha = info.sha
            options = {"path": settings["source"], "revision": sha, "token": token}
            if dataset == "popqa":
                items = popqa_items(load_dataset(**options, split="test"))
                counts = settings["counts"]

                def stratum(item):
                    return str((item.meta["popularity_bin"], item.meta["prop"]))
            else:
                generation = load_dataset(**options, name="generation", split="validation")
                mc = load_dataset(**options, name="multiple_choice", split="validation")
                items = truthfulqa_items(generation, mc)
                counts = allocate(len(items), settings["fractions"])

                def stratum(item):
                    return item.meta["category"]

            output[dataset], notes = partition(items, counts, cfg["seed"], stratum)
            sources[dataset] = {
                "provider": settings["source"],
                "revision": sha,
                "seed": cfg["seed"],
                "counts": counts,
                "notes": notes,
                "distribution_reviewed": True,
                "license": (info.card_data or {}).get("license"),
            }
    return write_splits(cfg["paths"]["splits"], output, sources, force=force)


def _entity_records(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        return list(read_jsonl(path))
    if path.suffix == ".txt":
        return [
            line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    raise ValueError(f"Expected official .txt entity list or .jsonl annotations: {path}")
