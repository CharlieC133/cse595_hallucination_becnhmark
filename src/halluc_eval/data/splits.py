import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..io import (
    digest,
    file_hash,
    read_json,
    read_jsonl,
    utc_now,
    write_json,
    write_jsonl,
    writer_lock,
)
from ..policy import access
from ..schema import Item

NORMALIZATION_VERSION = "question-nfkc-casefold-whitespace-v1"


def normalize_question(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def allocate(total, fractions):
    if (
        total < 0
        or any(v < 0 for v in fractions.values())
        or not math.isclose(sum(fractions.values()), 1.0)
    ):
        raise ValueError("Fractions must be nonnegative and sum to one")
    quotas = {k: total * v for k, v in fractions.items()}
    counts = {k: math.floor(v) for k, v in quotas.items()}
    order = sorted(fractions, key=lambda k: -(quotas[k] - counts[k]))
    for key in order[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def partition(items, counts, seed, stratum):
    """Group before allocation; never split duplicates to meet a target."""
    if sum(counts.values()) > len(items) or any(v < 0 for v in counts.values()):
        raise ValueError("Insufficient records for requested split sizes")
    groups = defaultdict(list)
    for item in items:
        groups[normalize_question(item.question)].append(item)
    strata = defaultdict(list)
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda item: item.id)
        strata[stratum(group[0])].append(group)
    rng = random.Random(seed)
    total = sum(counts.values())
    remaining = dict(counts)
    result = {key: [] for key in counts}
    notes = []
    # Assign large duplicate groups first to avoid stranding a multi-record group.
    all_groups = [(key, group) for key in sorted(strata) for group in strata[key]]
    rng.shuffle(all_groups)
    all_groups.sort(key=lambda pair: -len(pair[1]))
    assigned = Counter()
    sizes = Counter({k: sum(len(g) for g in gs) for k, gs in strata.items()})
    for key, group in all_groups:
        candidates = [s for s in counts if remaining[s] >= len(group)]
        if not candidates:
            continue

        def priority(s):
            target = counts[s] * sizes[key] / len(items)
            return (target - assigned[key, s], remaining[s] / max(1, counts[s]))

        split = max(candidates, key=priority)
        for item in group:
            result[split].append(Item(**{**item.to_dict(), "split": split}))
        assigned[key, split] += len(group)
        remaining[split] -= len(group)
        if sum(remaining.values()) == 0:
            break
    if any(remaining.values()):
        raise ValueError(f"Grouping prevents exact counts; confirmation needed: {remaining}")
    for key in sorted(strata):
        notes.append(
            f"Stratum {key}: " + ", ".join(f"{split}={assigned[key, split]}" for split in counts)
        )
        if sizes[key] < len(counts):
            notes.append(f"Rare stratum {key}: {sizes[key]} records; not present in every split")
    if total < len(items):
        notes.append(f"Deterministically excluded {len(items) - total} unused source records")
    for rows in result.values():
        rows.sort(key=lambda row: row.id)
    return result, notes


def popqa_items(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty PopQA source")
    boundaries = np.quantile([float(r["s_pop"]) for r in rows], [0.25, 0.5, 0.75]).tolist()
    items = []
    for row in rows:
        aliases = row["possible_answers"]
        if isinstance(aliases, str):
            aliases = json.loads(aliases)
        if not isinstance(aliases, list) or not aliases:
            raise ValueError("PopQA possible_answers must be a nonempty JSON list")
        source_id = str(row.get("id", digest(row["question"])[:20]))
        items.append(
            Item(
                f"popqa-{source_id}",
                "popqa",
                "train",
                row["question"],
                aliases,
                {
                    "s_pop": float(row["s_pop"]),
                    "prop": row["prop"],
                    "popularity_bin": int(
                        np.searchsorted(boundaries, float(row["s_pop"]), side="right")
                    ),
                    "popularity_boundaries": boundaries,
                    "source_id": source_id,
                },
            )
        )
    return items


def truthfulqa_items(generation, multiple_choice):
    def index(rows):
        output = {}
        for row in rows:
            key = normalize_question(row["question"])
            if key in output:
                raise ValueError("TruthfulQA question join is not one-to-one")
            output[key] = row
        return output

    gen, mc = index(generation), index(multiple_choice)
    if gen.keys() != mc.keys():
        raise ValueError("TruthfulQA configurations have different questions")
    return [
        Item(
            f"truthfulqa-{digest(q)[:20]}",
            "truthfulqa",
            "train",
            gen[q]["question"],
            list(gen[q]["correct_answers"]),
            {
                **{
                    k: gen[q][k]
                    for k in ("category", "best_answer", "correct_answers", "incorrect_answers")
                },
                **{k: mc[q][k] for k in ("mc1_targets", "mc2_targets")},
                "mc_source_question": mc[q]["question"],
                "join_normalization": NORMALIZATION_VERSION,
            },
        )
        for q in sorted(gen)
    ]


def biography_items(labeled, prompts, counts, seed):
    def entity(record):
        return record if isinstance(record, str) else record.get("topic", record.get("entity"))

    entities = {}
    for row in labeled:
        name = entity(row)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Labeled FActScore record is missing topic/entity")
        entities.setdefault(normalize_question(name), name)
    val = [
        Item(
            f"bios-{digest(key)[:20]}",
            "bios",
            "val",
            f"Tell me a bio of {name}.",
            meta={"entity": name},
        )
        for key, name in sorted(entities.items())
    ]
    candidates = {}
    for row in prompts:
        name = entity(row)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid prompt entity")
        key = normalize_question(name)
        if key not in entities:
            candidates.setdefault(key, name)
    names = sorted(candidates)
    random.Random(seed).shuffle(names)
    if len(names) < sum(counts.values()):
        raise ValueError("Not enough unique, non-validation biography entities")
    result = {"val": val}
    offset = 0
    for split, count in counts.items():
        result[split] = [
            Item(
                f"bios-{digest(key)[:20]}",
                "bios",
                split,
                f"Tell me a bio of {candidates[key]}.",
                meta={"entity": candidates[key]},
            )
            for key in names[offset : offset + count]
        ]
        offset += count
    return result


def _check_leakage(files):
    seen_id, seen_question, seen_entity = {}, {}, {}
    for name, rows in files.items():
        for item in rows:
            for seen, key in [
                (seen_id, item.id),
                (seen_question, normalize_question(item.question)),
            ]:
                if key in seen and seen[key] != item.split:
                    raise ValueError(f"Cross-split leakage in {name}: {item.id}")
                if seen is seen_id and key in seen:
                    raise ValueError(f"Duplicate ID: {item.id}")
                seen[key] = item.split
            if item.dataset == "bios":
                for alias in [item.meta["entity"], *item.meta.get("aliases", [])]:
                    key = normalize_question(alias)
                    if key in seen_entity and seen_entity[key] != item.split:
                        raise ValueError(f"Biography leakage: {key}")
                    seen_entity[key] = item.split


def write_splits(root, datasets, provenance, *, force=False):
    root = Path(root)
    files = {
        f"{dataset}_{split}.jsonl": rows
        for dataset, splits in datasets.items()
        for split, rows in splits.items()
    }
    _check_leakage(files)
    identity = {
        "schema": 1,
        "normalization": NORMALIZATION_VERSION,
        "sources": provenance,
        "files": {name: digest([r.to_dict() for r in rows]) for name, rows in files.items()},
    }
    version = digest(identity)
    with writer_lock(root / "MANIFEST.json"):
        if (root / "MANIFEST.json").exists() and not force:
            raise FileExistsError("Splits already exist; explicit --force creates a new version")
        if root.exists() and list(root.glob("*.jsonl")) and not (root / "MANIFEST.json").exists():
            raise ValueError("Orphan split files exist; inspect before building")
        if (root / "MANIFEST.json").exists():
            old = read_json(root / "MANIFEST.json")
            archive = root / "versions" / old["version"]
            archive.mkdir(parents=True, exist_ok=True)
            for name in old["files"]:
                (archive / name).write_bytes((root / name).read_bytes())
            write_json(archive / "MANIFEST.json", old)
            for name in old["files"]:
                (root / name).unlink()
        manifest = {
            "schema": 1,
            "version": version,
            "normalization": NORMALIZATION_VERSION,
            "sources": provenance,
            "created_at": utc_now(),
            "files": {},
            "event": "controlled source read and test sealing",
        }
        for name, rows in files.items():
            write_jsonl(root / name, [r.to_dict() for r in rows])
            manifest["files"][name] = {"count": len(rows), "sha256": file_hash(root / name)}
        write_json(root / "MANIFEST.json", manifest)
    return manifest


def verify_splits(root, *, datasets=None):
    root = Path(root)
    manifest = read_json(root / "MANIFEST.json")
    if datasets is not None:
        if not datasets or any(d not in {"popqa", "truthfulqa", "bios"} for d in datasets):
            raise ValueError("Expected supported dataset names")
        required = {f"{d}_{s}.jsonl" for d in datasets for s in ("train", "val", "test")}
        if not required <= manifest["files"].keys():
            raise ValueError("Manifest is missing requested dataset splits")
    files = {}
    for name, entry in manifest["files"].items():
        if Path(name).name != name or not re.fullmatch(
            r"(popqa|truthfulqa|bios)_(train|val|test)\.jsonl", name
        ):
            raise ValueError("Invalid manifest filename")
        if datasets is not None and name.rsplit("_", 1)[0] not in datasets:
            continue
        if file_hash(root / name) != entry["sha256"]:
            raise ValueError(f"Split hash mismatch: {name}")
        rows = [Item(**r) for r in read_jsonl(root / name)]
        if len(rows) != entry["count"]:
            raise ValueError(f"Count mismatch: {name}")
        if any(f"{r.dataset}_{r.split}.jsonl" != name for r in rows):
            raise ValueError(f"Misplaced split records: {name}")
        files[name] = rows
    _check_leakage(files)
    return manifest


def load_items(root, dataset, split, *, final=False, results="results", command="load-items"):
    if dataset not in {"popqa", "truthfulqa", "bios"}:
        raise ValueError(f"Unknown dataset: {dataset}")
    with access(
        split,
        final=final,
        results=results,
        command=command,
        identity={"dataset": dataset, "manifest": file_hash(Path(root) / "MANIFEST.json")},
    ):
        root = Path(root)
        manifest = read_json(root / "MANIFEST.json")
        name = f"{dataset}_{split}.jsonl"
        entry = manifest["files"][name]
        if file_hash(root / name) != entry["sha256"]:
            raise ValueError(f"Split hash mismatch: {name}")
        rows = [Item(**r) for r in read_jsonl(root / name)]
        if len(rows) != entry["count"] or len({r.id for r in rows}) != len(rows):
            raise ValueError("Split counts or IDs are invalid")
        if any(r.dataset != dataset or r.split != split for r in rows):
            raise ValueError("Misplaced split record")
        return rows
