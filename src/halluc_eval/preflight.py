import importlib.metadata
import os
import platform
import subprocess
import sys

from .io import file_hash


def preflight(cfg, *, remote=False, gpu=False):
    checks = {
        "python": platform.python_version(),
        "python_311": sys.version_info[:2] == (3, 11),
        "hf_token_present": bool(os.getenv("HF_TOKEN")),
        "packages": {},
    }
    for name in (
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "PyYAML",
        "torch",
        "transformers",
        "sentencepiece",
        "protobuf",
        "datasets",
        "accelerate",
    ):
        try:
            checks["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            checks["packages"][name] = None
    if gpu:
        # A broken native runtime must not take down the preflight command.
        script = (
            "import json,torch; print(json.dumps({'cuda':torch.cuda.is_available(),"
            "'bf16':torch.cuda.is_bf16_supported(including_emulation=False) "
            "if torch.cuda.is_available() else False}))"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
            )
            checks["gpu"] = {
                "returncode": result.returncode,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr[-3000:],
            }
        except subprocess.TimeoutExpired:
            checks["gpu"] = {"error": "Native runtime preflight timed out"}
    if remote:
        from huggingface_hub import HfApi

        api = HfApi(token=os.getenv("HF_TOKEN"))
        checks["sources"] = {}
        sources = [("model", cfg["model"])]
        sources += [("model", v) for v in cfg.get("judges", {}).values()]
        sources += [
            ("dataset", {"name": v["source"], "revision": v["revision"]})
            for v in cfg.get("datasets", {}).values()
            if "source" in v
        ]
        for kind, source in sources:
            key = source["name"]
            try:
                info = (api.model_info if kind == "model" else api.dataset_info)(
                    key, revision=source["revision"]
                )
                checks["sources"][key] = {
                    "revision": info.sha,
                    "gated": info.gated,
                    "license": (info.card_data or {}).get("license"),
                    "status": "metadata accessible; weights not loaded",
                }
            except Exception as exc:
                # Do not log request headers, tokens or exception URLs.
                checks["sources"][key] = {"error_type": type(exc).__name__}
    database = cfg.get("factscore", {}).get("database")
    if database:
        from pathlib import Path

        checks["database"] = {"exists": Path(database).is_file()}
        if Path(database).is_file():
            checks["database"]["sha256"] = file_hash(database)
    return checks
