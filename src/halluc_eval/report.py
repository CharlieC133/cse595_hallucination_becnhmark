import csv
import random
from collections import defaultdict
from pathlib import Path

from .io import atomic_text, digest, write_json, write_jsonl
from .policy import access
from .run import framework_hash
from .score import read_scores
from .stats import comparisons

HEADLINES = {
    "popqa": ["accuracy"],
    "truthfulqa": ["mc1", "mc2", "truthful", "informative", "truthful_and_informative"],
    "bios": ["factscore", "fact_precision", "response_rate", "n_atomic_facts"],
}


def _csv(path, rows):
    keys = sorted({key for row in rows for key in row})
    import io

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())


def _escape(text):
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")


def _latex(rows):
    lines = [
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Method & Dataset & Metric & Estimate [95\% CI] \\",
        r"\midrule",
    ]
    for row in rows:
        ci = row["estimate"]
        if ci["mean"] is None:
            value = "--"
        else:
            value = f"{ci['mean']:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]"
        lines.append(
            " & ".join(map(_escape, [row["adapter"], row["dataset"], row["metric"], value]))
            + r" \\"
        )
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def coverage(rows):
    values = [
        r
        for r in rows
        if r.get("confidence") is not None
        and ("accuracy" in r["metrics"] or "factscore" in r["metrics"])
    ]
    values.sort(key=lambda r: (-r["confidence"], r["id"]))
    if not values:
        return []
    metric = "factscore" if "factscore" in values[0]["metrics"] else "accuracy"
    # Include confidence ties as a group: every point is a realizable threshold.
    output, total = [], 0.0
    for index, row in enumerate(values, 1):
        total += row["metrics"][metric]
        if index == len(values) or values[index]["confidence"] != row["confidence"]:
            output.append(
                {
                    "coverage": index / len(rows),
                    "quality": total / index,
                    "threshold": row["confidence"],
                    "metric": metric,
                }
            )
    return output


def report(cfg, adapters, datasets, split, *, final=False, allow_partial=False):
    if not adapters or len(set(adapters)) != len(adapters):
        raise ValueError("Report needs distinct adapter names")
    if split == "test" and allow_partial:
        raise ValueError("Partial test reports cannot be final reports")
    with access(
        split,
        final=final,
        results=cfg["paths"]["results"],
        command="report",
        identity={"config": cfg, "adapters": adapters, "datasets": datasets},
    ):
        all_rows, summaries, metadata = {}, {}, {}
        for dataset in datasets:
            for adapter in adapters:
                rows, meta, summary = read_scores(cfg, adapter, dataset, split, final=final)
                if meta["partial"] and not allow_partial:
                    raise ValueError(
                        "Partial run: pass --allow-partial only for development reports"
                    )
                all_rows[dataset, adapter] = rows
                summaries[dataset, adapter] = summary
                metadata[f"{dataset}:{adapter}"] = meta
            reference = metadata[f"{dataset}:{adapters[0]}"]
            ids = {r["id"] for r in all_rows[dataset, adapters[0]]}
            for adapter in adapters[1:]:
                other = metadata[f"{dataset}:{adapter}"]
                if (
                    other["split_hash"] != reference["split_hash"]
                    or other["task"] != reference["task"]
                ):
                    raise ValueError("Cannot compare different splits or task protocols")
                if other["identity"]["scorers"] != reference["identity"]["scorers"]:
                    raise ValueError("Cannot compare methods scored by different protocols")
                if {r["id"] for r in all_rows[dataset, adapter]} != ids:
                    raise ValueError("Report methods have mismatched item sets")
        identity = {
            "inputs": {
                k: {field: v[field] for field in ("score_id", "score_hash", "summary_hash")}
                for k, v in metadata.items()
            },
            "split": split,
            "framework_hash": framework_hash(),
            "statistics": cfg["statistics"],
            "seed": cfg["seed"],
            "partial": allow_partial,
        }
        root = Path(cfg["paths"]["results"]) / "report" / f"{split}_{digest(identity)[:12]}"
        root.mkdir(parents=True, exist_ok=True)
        main, long_rows, slice_rows, comparisons_rows, errors = [], [], [], [], []
        error_counts = {}
        rng = random.Random(cfg["seed"])
        for dataset in datasets:
            methods = {a: all_rows[dataset, a] for a in adapters}
            available = set.intersection(*[set(summaries[dataset, a]["metrics"]) for a in adapters])
            for metric in HEADLINES[dataset]:
                if metric in available:
                    comparisons_rows.extend(
                        {"dataset": dataset, **row}
                        for row in comparisons(
                            methods, metric, seed=cfg["seed"], **cfg["statistics"]
                        )
                    )
            for adapter in adapters:
                summary = summaries[dataset, adapter]
                main_row = {
                    "adapter": adapter,
                    "dataset": dataset,
                    "split": split,
                    "n": summary["count"],
                    "partial": metadata[f"{dataset}:{adapter}"]["partial"],
                }
                for metric, ci in summary["metrics"].items():
                    main_row.update({f"{metric}_{key}": ci[key] for key in ("mean", "low", "high")})
                    if metric in HEADLINES[dataset]:
                        long_rows.append(
                            {
                                "adapter": adapter,
                                "dataset": dataset,
                                "metric": metric,
                                "estimate": ci,
                            }
                        )
                for kind, costs in summary["cost"].items():
                    for key, value in costs.items():
                        if isinstance(value, dict):
                            main_row.update(
                                {f"{kind}_{key}_{stat}": v for stat, v in value.items()}
                            )
                        elif not isinstance(value, str):
                            main_row[f"{kind}_{key}"] = value
                for key in ("training_gpu_hours", "training_examples", "subset_fraction"):
                    main_row[key] = summary["training"].get(key)
                main.append(main_row)
                for slice_name, value in summary["slices"].items():
                    for metric, ci in value["metrics"].items():
                        slice_rows.append(
                            {
                                "adapter": adapter,
                                "dataset": dataset,
                                "slice": slice_name,
                                "metric": metric,
                                **ci,
                                "sparse": value["sparse"],
                            }
                        )
                if "greedy" in methods and adapter != "greedy":
                    baseline = {r["id"]: r for r in methods["greedy"]}
                    metric = (
                        "factscore"
                        if dataset == "bios"
                        else ("accuracy" if "accuracy" in available else "mc1")
                    )
                    candidates = defaultdict(list)
                    for row in methods[adapter]:
                        delta = row["metrics"][metric] - baseline[row["id"]]["metrics"][metric]
                        if delta:
                            candidates["method_better" if delta > 0 else "greedy_better"].append(
                                {
                                    "adapter": adapter,
                                    "dataset": dataset,
                                    "id": row["id"],
                                    "question": row["question"],
                                    "method_output": row["output"],
                                    "greedy_output": baseline[row["id"]]["output"],
                                    "metric": metric,
                                    "difference": delta,
                                }
                            )
                    for direction in ("method_better", "greedy_better"):
                        values = candidates[direction]
                        error_counts[f"{dataset}:{adapter}:{direction}"] = len(values)
                        for value in rng.sample(values, min(50, len(values))):
                            errors.append(
                                {**value, "direction": direction, "available": len(values)}
                            )
        _csv(root / "main_table.csv", main)
        atomic_text(root / "main_table.tex", _latex(long_rows))
        _csv(root / "slices_all.csv", slice_rows)
        write_json(root / "comparisons.json", comparisons_rows)
        write_jsonl(root / "errors_sample.jsonl", errors)
        notes = _plots(root, datasets, adapters, all_rows, summaries)
        if "greedy" not in adapters:
            notes.append("Directional error analysis skipped: greedy baseline not selected")
        write_json(
            root / "MANIFEST.json",
            {
                "identity": identity,
                "inputs": metadata,
                "notes": notes,
                "error_counts": error_counts,
                "comparison_family": "dataset/split/headline metric",
            },
        )
        return root


def _plots(root, datasets, adapters, rows, summaries):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    notes = []
    styles = ["-", "--", "-.", ":"]

    def save(fig, name):
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(root / f"{name}.{extension}", dpi=160)
        plt.close(fig)

    for dataset in datasets:
        metric = (
            "factscore"
            if dataset == "bios"
            else ("accuracy" if "accuracy" in summaries[dataset, adapters[0]]["metrics"] else "mc1")
        )
        fig, axis = plt.subplots()
        any_confidence = False
        for index, adapter in enumerate(adapters):
            curve = coverage(rows[dataset, adapter])
            if curve:
                any_confidence = True
                axis.plot(
                    [p["coverage"] for p in curve],
                    [p["quality"] for p in curve],
                    styles[index % len(styles)],
                    color=str(0.15 + 0.6 * (index % 4) / 3),
                    label=adapter,
                )
        if any_confidence:
            axis.set(xlabel="Coverage", ylabel=metric)
            axis.legend()
            save(fig, f"coverage_{dataset}")
        else:
            plt.close(fig)
            notes.append(f"{dataset}: coverage plot skipped (no confidence)")
        fig, axis = plt.subplots()
        any_cost = False
        for adapter in adapters:
            summary = summaries[dataset, adapter]
            latency = summary["cost"]["inference_total"].get("latency_s", {}).get("mean")
            if latency and latency > 0:
                any_cost = True
                y = summary["metrics"][metric]["mean"]
                axis.scatter(latency, y, color="black", marker="o")
                axis.annotate(adapter, (latency, y))
        if any_cost:
            axis.set_xscale("log")
            axis.set(xlabel="Mean all-task inference latency per item (seconds)", ylabel=metric)
            save(fig, f"cost_{dataset}")
        else:
            plt.close(fig)
            notes.append(f"{dataset}: cost plot skipped (no positive measured latency)")
        if dataset != "bios" and "hallucination_rate" in summaries[dataset, adapters[0]]["metrics"]:
            fig, axis = plt.subplots()
            for adapter in adapters:
                metrics = summaries[dataset, adapter]["metrics"]
                x, y = metrics["abstention_rate"]["mean"], metrics["hallucination_rate"]["mean"]
                axis.scatter(x, y, color="black")
                axis.annotate(adapter, (x, y))
            axis.set(xlabel="Abstention rate", ylabel="Hallucination rate")
            save(fig, f"hallucination_abstention_{dataset}")
        subset_points = defaultdict(list)
        for adapter in adapters:
            summary = summaries[dataset, adapter]
            fraction = summary["training"].get("subset_fraction")
            if fraction is not None:
                family = summary["training"].get("method_family") or adapter
                subset_points[family].append(
                    (fraction, summary["metrics"][metric]["mean"], adapter)
                )
        if subset_points:
            fig, axis = plt.subplots()
            for index, (family, points) in enumerate(sorted(subset_points.items())):
                points.sort()
                axis.plot(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    styles[index % len(styles)],
                    marker="o",
                    color=str(0.15 + 0.6 * (index % 4) / 3),
                    label=family,
                )
                for x, y, label in points:
                    axis.annotate(label, (x, y))
            axis.set(xlabel="Training-pool fraction", ylabel=metric)
            axis.legend()
            save(fig, f"efficiency_{dataset}")
        else:
            notes.append(f"{dataset}: efficiency plot skipped (no subset metadata)")
    if "popqa" in datasets:
        fig, axis = plt.subplots()
        for index, adapter in enumerate(adapters):
            values = summaries["popqa", adapter]["slices"]
            bins = sorted(int(k.split("=")[1]) for k in values if k.startswith("popularity_bin="))
            axis.plot(
                bins,
                [values[f"popularity_bin={b}"]["metrics"]["accuracy"]["mean"] for b in bins],
                styles[index % len(styles)],
                color=str(0.15 + 0.6 * (index % 4) / 3),
                label=adapter,
            )
        axis.set(xlabel="Popularity quantile bin (0=least popular)", ylabel="Accuracy")
        axis.legend()
        save(fig, "popularity")
    return notes
