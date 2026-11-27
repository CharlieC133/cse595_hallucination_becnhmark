import math
from pathlib import Path

from ..config import merge
from ..io import digest, file_hash, read_json, read_jsonl, write_json, write_jsonl, writer_lock
from ..policy import train_only
from ..run import generate, read_predictions
from ..score import read_scores, score
from .splits import load_items

FRACTIONS = (0.1, 0.25, 0.5, 1.0)


def subsets(ids, seed=595):
    ranked = sorted(set(ids), key=lambda key: digest([seed, key]))
    return {str(fraction): ranked[: math.ceil(len(ranked) * fraction)] for fraction in FRACTIONS}


def views(rows, kind):
    if kind not in {"iti", "rtuning", "dpo"}:
        raise ValueError(f"Unknown pool view: {kind}")
    output, excluded = [], {}

    def exclude(reason):
        excluded[reason] = excluded.get(reason, 0) + 1

    for row in rows:
        if row["split"] != "train":
            raise PermissionError("Pool view contains non-train record")
        samples = row["samples"]
        common = {"id": row["id"], "dataset": row["dataset"], "question": row["question"]}
        if kind == "rtuning":
            if row["dataset"] == "bios":
                exclude("biography_not_binary")
                continue
            for sample in samples:
                output.append(
                    {**common, "answer": sample["output"], "correct": sample["metrics"]["correct"]}
                )
        elif kind == "iti":
            if row["dataset"] == "bios":
                exclude("biography_not_binary")
                continue
            true = set(row["gold"])
            false = set(row["meta"].get("incorrect_answers", []))
            for sample in samples:
                (true if sample["metrics"]["correct"] else false).add(sample["output"])
            ambiguous = true & false
            true, false = sorted(true - ambiguous), sorted(false - ambiguous)
            if not true or not false:
                exclude("no_unambiguous_contrast")
                continue
            output.append({**common, "true_answers": true, "false_answers": false})
        else:
            metric = "factscore" if row["dataset"] == "bios" else "correct"
            candidates = {}
            for sample in samples:
                text, value = sample["output"], sample["metrics"].get(metric)
                if value is not None:
                    candidates.setdefault(text, set()).add(value)
            candidates = [
                (next(iter(scores)), text)
                for text, scores in candidates.items()
                if len(scores) == 1 and text.strip()
            ]
            if len(candidates) < 2:
                exclude("insufficient_distinct_labeled_answers")
                continue
            candidates.sort()
            if candidates[0][0] == candidates[-1][0]:
                exclude("tied_scores")
                continue
            output.append(
                {
                    **common,
                    "chosen": candidates[-1][1],
                    "rejected": candidates[0][1],
                    "chosen_score": candidates[-1][0],
                    "rejected_score": candidates[0][0],
                }
            )
    return output, excluded


def load_view(root, stage, kind, fraction=1.0):
    root = Path(root)
    if str(float(fraction)) not in {str(f) for f in FRACTIONS}:
        raise ValueError("Pool fraction must be 0.1, 0.25, 0.5 or 1.0")
    manifest = read_json(root / f"{stage}_MANIFEST.json")
    path = root / manifest["file"]
    if file_hash(path) != manifest["sha256"]:
        raise ValueError("Pool hash mismatch")
    ids = set(manifest["subsets"][str(float(fraction))])
    rows = [r for r in read_jsonl(path) if r["id"] in ids]
    return views(rows, kind)


class _PoolAdapter:
    def __init__(self, adapter, index):
        self.adapter = adapter
        self.name = f"pool_{adapter.name}_sample{index}"
        self.source_hash = getattr(adapter, "source_hash", None)

    def describe(self):
        return {**self.adapter.describe(), "name": self.name}

    def generate(self, items, gen_cfg):
        return self.adapter.generate(items, gen_cfg)

    def loglik(self, item, continuations):
        return self.adapter.loglik(item, continuations)


def build_pool(cfg, adapter, stage, *, datasets=None, limit=None, judges=None, factscorer=None):
    if stage not in {"qa", "bios"}:
        raise ValueError("Unknown pool stage")
    datasets = datasets or (["popqa", "truthfulqa"] if stage == "qa" else ["bios"])
    if any(d not in ({"popqa", "truthfulqa"} if stage == "qa" else {"bios"}) for d in datasets):
        raise ValueError("Dataset does not belong to requested pool stage")
    validation_reference = None
    if stage == "bios":
        validation = read_json(cfg["factscore"]["validation"])
        if factscorer is None:
            from ..scorers.factscore import FactScorer

            factscorer = FactScorer(cfg)
            owned = True
        else:
            owned = False
        if (
            validation["scorer_identity"] != digest(factscorer.identity)
            or validation.get("split") != "val"
            or validation.get("partial", True)
            or validation.get("label_kind") != "human_gold"
        ):
            if owned:
                factscorer.close()
            raise ValueError(
                "Biography pool requires full human-gold validation of the same scorer"
            )
        validation_reference = {
            "label_kind": "human_gold",
            "manifest_sha256": file_hash(cfg["factscore"]["validation"]),
        }
    else:
        owned = False
    root = Path(cfg["paths"]["pools"])
    path = root / f"pool_{stage}.jsonl"
    try:
        with writer_lock(path):
            grouped = {}
            provenance = {}
            for dataset in datasets:
                items = load_items(cfg["paths"]["splits"], dataset, "train")
                train_only(items)
                items = items[:limit] if limit else items
                for item in items:
                    grouped[item.id] = {**item.to_dict(), "samples": []}
                for index in range(6):
                    named = _PoolAdapter(adapter, index)
                    if stage == "bios":
                        factscorer.backend.close()
                    sampled = stage == "bios" or index > 0
                    run_cfg = merge(
                        cfg,
                        {
                            "paths": {"results": str(root / "staging" / stage)},
                            "generation": {
                                "do_sample": sampled,
                                "temperature": 1.0,
                                "sample_index": index,
                            },
                        },
                    )
                    pred_path = generate(
                        named, run_cfg, dataset, "train", limit=limit, task="generation"
                    )
                    if hasattr(adapter, "close"):
                        adapter.close()
                    score(
                        run_cfg, named.name, dataset, "train", judges=judges, factscorer=factscorer
                    )
                    predictions, pred_meta = read_predictions(pred_path)
                    scores, score_meta, _ = read_scores(run_cfg, named.name, dataset, "train")
                    mapping = {r["id"]: r for r in scores}
                    for prediction in predictions:
                        if prediction["id"] not in grouped:
                            raise ValueError("Resume includes items beyond requested pool limit")
                        grouped[prediction["id"]]["samples"].append(
                            {
                                "index": index,
                                "sampled": sampled,
                                "label_kind": "silver",
                                "output": prediction["generation"]["output"],
                                "generation": prediction["generation"],
                                "metrics": mapping[prediction["id"]]["metrics"],
                            }
                        )
                    provenance[f"{dataset}:{index}"] = {
                        "prediction_run_id": pred_meta["run_id"],
                        "score_id": score_meta["score_id"],
                    }
            rows = sorted(grouped.values(), key=lambda r: r["id"])
            if any(len(r["samples"]) != 6 for r in rows):
                raise ValueError("Pool sample cardinality mismatch")
            identity = {
                "runs": provenance,
                "stage": stage,
                "seed": cfg["seed"],
                "datasets": datasets,
                "limit": limit,
                "label_kind": "silver",
                "validation_reference": validation_reference,
            }
            manifest_path = root / f"{stage}_MANIFEST.json"
            previous = read_json(manifest_path) if manifest_path.exists() else None
            if previous is not None and previous["identity"] != identity:
                raise ValueError("Pool identity conflict; use a new versioned pool directory")
            write_jsonl(path, rows)
            nested = subsets([r["id"] for r in rows], cfg["seed"])
            manifest = {
                "schema": 1,
                "label_kind": "silver",
                "validation_reference": validation_reference,
                "identity": identity,
                "file": path.name,
                "sha256": file_hash(path),
                "count": len(rows),
                "subsets": nested,
                "subset_hashes": {key: digest(ids) for key, ids in nested.items()},
                "external_uri": previous["external_uri"] if previous else None,
                "partial": any(
                    limit is not None
                    and limit < len(load_items(cfg["paths"]["splits"], d, "train"))
                    for d in datasets
                ),
                "distribution": (
                    previous["distribution"]
                    if previous
                    else "local-only; upload after source-term review"
                ),
                "views": {
                    kind: {"count": len(views(rows, kind)[0]), "exclusions": views(rows, kind)[1]}
                    for kind in ("iti", "rtuning", "dpo")
                },
            }
            write_json(manifest_path, manifest)
            return path
    finally:
        if owned:
            factscorer.close()


def register_external(root, stage, uri):
    root = Path(root)
    if stage not in {"qa", "bios"} or not uri.strip():
        raise ValueError("Expected pool stage and immutable artifact URI")
    from urllib.parse import urlsplit

    address = urlsplit(uri)
    if (
        not address.scheme
        or address.username
        or address.password
        or address.query
        or address.fragment
    ):
        raise ValueError(
            "Use an external artifact URI without embedded credentials or signed queries"
        )
    manifest_path = root / f"{stage}_MANIFEST.json"
    with writer_lock(root / f"pool_{stage}.jsonl"):
        manifest = read_json(manifest_path)
        if file_hash(root / manifest["file"]) != manifest["sha256"]:
            raise ValueError("Pool hash mismatch")
        if manifest.get("partial", True):
            raise ValueError("Do not publish partial development pools")
        manifest.update(
            external_uri=uri, distribution="externally versioned; verify SHA-256 on fetch"
        )
        write_json(manifest_path, manifest)
