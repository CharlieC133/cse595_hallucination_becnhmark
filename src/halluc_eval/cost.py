import time
from contextlib import contextmanager

import numpy as np


@contextmanager
def measure(model, torch):
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    result = {"n_forward_passes": 0}

    def count(*_):
        result["n_forward_passes"] += 1

    handle = model.register_forward_pre_hook(count)
    start = time.perf_counter()
    try:
        yield result
    finally:
        if cuda:
            torch.cuda.synchronize()
        result["latency_s"] = time.perf_counter() - start
        result["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated() if cuda else None
        handle.remove()


def summarize_cost(records):
    for record in records:
        for key in ("n_input_tokens", "n_output_tokens", "n_forward_passes", "latency_s"):
            value = record.get(key)
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"Invalid cost measurement: {key}")
    output = {}
    for key in ("n_input_tokens", "n_output_tokens", "n_forward_passes", "latency_s"):
        values = [r[key] for r in records if r.get(key) is not None]
        if values:
            output[key] = {
                "mean": float(np.mean(values)),
                "p95": float(np.percentile(values, 95)),
                "total": float(sum(values)),
            }
    peaks = [
        r["peak_gpu_memory_bytes"] for r in records if r.get("peak_gpu_memory_bytes") is not None
    ]
    output["peak_gpu_memory_bytes"] = max(peaks) if peaks else None
    seconds = sum(r.get("latency_s", 0) for r in records)
    output["output_tokens_per_second"] = (
        sum(r.get("n_output_tokens", 0) for r in records) / seconds if seconds else None
    )
    output["timing"] = "serial, batch_size=1; excludes model loading and filesystem IO"
    return output
