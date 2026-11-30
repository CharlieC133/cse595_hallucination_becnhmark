import argparse
import json
import sys
from pathlib import Path

from .adapter import load_adapter
from .config import load_config
from .data.pool import build_pool, register_external
from .data.sources import build_splits
from .data.splits import verify_splits
from .policy import access
from .preflight import preflight
from .report import report
from .run import generate
from .score import score
from .validation import (
    export_abstentions,
    export_judge_validation,
    judge_agreement,
    oracle_check,
)

ACTIVE_DATASETS = ("popqa", "truthfulqa")


def _csv_list(value):
    values = value.split(",")
    if not all(values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Expected distinct comma-separated names")
    return values


def _qa_datasets(value):
    values = _csv_list(value)
    if any(name not in ACTIVE_DATASETS for name in values):
        raise argparse.ArgumentTypeError("Active datasets are popqa and truthfulqa only")
    return values


def parser():
    root = argparse.ArgumentParser(description="Shared hallucination evaluation pipeline")
    root.add_argument("--config", default="configs/default.yaml")
    sub = root.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "preflight", help="Inspect dependencies and optionally upstream metadata/CUDA"
    )
    p.add_argument("--remote", action="store_true")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--output")
    p = sub.add_parser("build-splits")
    p.add_argument("--datasets", type=_qa_datasets, default=list(ACTIVE_DATASETS))
    p.add_argument("--force", action="store_true")
    p.add_argument("--approve-distribution", action="store_true")
    sub.add_parser(
        "verify-splits", help="Integrity-only controlled access; never prints test samples"
    )
    for name in ("generate", "evaluate", "score"):
        p = sub.add_parser(name)
        p.add_argument(
            "--adapter",
            required=True,
            help="Python adapter module path, or artifact name for score",
        )
        p.add_argument("--dataset", choices=ACTIVE_DATASETS)
        p.add_argument("--split", choices=["train", "val", "test"], default="val")
        p.add_argument("--final", action="store_true")
        if name != "score":
            p.add_argument("--limit", type=int)
            p.add_argument("--task", choices=["all", "generation", "mc"], default="all")
    p = sub.add_parser("build-pool")
    p.add_argument("--adapter", required=True)
    p.add_argument("--stage", choices=["qa"], required=True)
    p.add_argument("--datasets", type=_qa_datasets)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("publish-pool", help="Register immutable external URI after upload/review")
    p.add_argument("--stage", choices=["qa"], required=True)
    p.add_argument("--uri", required=True)
    p = sub.add_parser("report")
    p.add_argument("--adapters", type=_csv_list, required=True)
    p.add_argument("--datasets", type=_qa_datasets, default=list(ACTIVE_DATASETS))
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--final", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    p = sub.add_parser("export-judge-validation")
    p.add_argument("--adapters", type=_csv_list, required=True)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--final", action="store_true")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--output", default="results/judge_validation.csv")
    p = sub.add_parser("judge-agreement")
    p.add_argument("--input", required=True)
    p.add_argument("--final", action="store_true")
    p = sub.add_parser("export-abstentions")
    p.add_argument("--adapter", required=True)
    p.add_argument("--dataset", choices=ACTIVE_DATASETS, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--output", required=True)
    p.add_argument("--final", action="store_true")
    p = sub.add_parser("oracle-check", help="Val-only gold/fixed-wrong/refusal scorer diagnostics")
    p.add_argument("--dataset", choices=["popqa", "truthfulqa"], required=True)
    p.add_argument("--limit", type=int)
    return root


def execute(args, cfg):
    command = args.command
    if command == "preflight":
        value = preflight(cfg, remote=args.remote, gpu=args.gpu)
        if args.output:
            from .io import write_json

            write_json(args.output, value)
        return value
    if command == "build-splits":
        return build_splits(
            cfg, args.datasets, force=args.force, approve_distribution=args.approve_distribution
        )
    if command == "verify-splits":
        manifest = verify_splits(cfg["paths"]["splits"], datasets=ACTIVE_DATASETS)
        files = {
            name: entry
            for name, entry in manifest["files"].items()
            if name.rsplit("_", 1)[0] in ACTIVE_DATASETS
        }
        return {
            "manifest_version": manifest["version"],
            "verified_files": files,
            "unverified_archived_files": sorted(manifest["files"].keys() - files.keys()),
        }
    if command in {"generate", "evaluate", "score"}:
        datasets = (
            [args.dataset]
            if args.dataset
            else (list(ACTIVE_DATASETS) if command == "evaluate" else None)
        )
        if datasets is None:
            raise ValueError("--dataset is required except for evaluate")
        with access(
            args.split,
            final=args.final,
            results=cfg["paths"]["results"],
            command=command,
            identity={"config": cfg, "adapter": args.adapter},
        ):
            adapter = None if command == "score" else load_adapter(args.adapter, cfg)
            paths = []
            try:
                for dataset in datasets:
                    if command != "score":
                        paths.append(
                            str(
                                generate(
                                    adapter,
                                    cfg,
                                    dataset,
                                    args.split,
                                    final=args.final,
                                    limit=args.limit,
                                    task=args.task,
                                )
                            )
                        )
                    if command != "generate":
                        if adapter is not None and hasattr(adapter, "close"):
                            adapter.close()
                        paths.append(
                            str(
                                score(
                                    cfg,
                                    args.adapter if command == "score" else adapter.name,
                                    dataset,
                                    args.split,
                                    final=args.final,
                                )
                            )
                        )
            finally:
                if adapter is not None and hasattr(adapter, "close"):
                    adapter.close()
            return paths
    if command == "build-pool":
        adapter = load_adapter(args.adapter, cfg)
        try:
            return build_pool(cfg, adapter, args.stage, datasets=args.datasets, limit=args.limit)
        finally:
            if hasattr(adapter, "close"):
                adapter.close()
    if command == "publish-pool":
        register_external(cfg["paths"]["pools"], args.stage, args.uri)
        return "Registered external pool reference; artifact SHA-256 retained"
    if command == "report":
        return report(
            cfg,
            args.adapters,
            args.datasets,
            args.split,
            final=args.final,
            allow_partial=args.allow_partial,
        )
    if command == "export-judge-validation":
        return export_judge_validation(
            cfg, args.adapters, args.split, args.output, final=args.final, count=args.count
        )
    if command == "judge-agreement":
        return judge_agreement(cfg, args.input, final=args.final)
    if command == "export-abstentions":
        return export_abstentions(
            cfg, args.adapter, args.dataset, args.split, args.output, final=args.final
        )
    if command == "oracle-check":
        return oracle_check(cfg, args.dataset, limit=args.limit)
    raise ValueError(f"Unknown command: {command}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = execute(args, load_config(args.config))
        print(json.dumps(result, indent=2, default=lambda x: str(x) if isinstance(x, Path) else x))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as exc:
        print(f"halluc-eval: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
