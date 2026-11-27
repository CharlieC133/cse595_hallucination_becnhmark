from copy import deepcopy
from pathlib import Path

import yaml

DEFAULTS = {
    "seed": 595,
    "model": {
        "name": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": "main",
        "dtype": "bfloat16",
        "device": "auto",
        "max_input_tokens": 4096,
    },
    "generation": {
        "max_new_tokens": 256,
        "do_sample": False,
        "temperature": 1.0,
        "sample_index": 0,
    },
    "paths": {
        "splits": "data/splits",
        "pools": "data/train_pool",
        "results": "results",
        "cache": "data/cache",
    },
    "statistics": {"resamples": 1000, "confidence": 0.95},
}


def merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        result[key] = (
            merge(result[key], value)
            if (isinstance(value, dict) and isinstance(result.get(key), dict))
            else value
        )
    return result


def load_config(path="configs/default.yaml"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping")
    cfg = merge(DEFAULTS, values)
    if not isinstance(cfg["seed"], int):
        raise ValueError("seed must be an integer")
    if not isinstance(cfg["model"], dict) or not isinstance(cfg["generation"], dict):
        raise ValueError("model and generation must be mappings")
    from .schema import GenConfig

    GenConfig(**{**cfg["generation"], "seed": cfg["seed"]})
    return cfg
