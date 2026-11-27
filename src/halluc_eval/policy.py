from contextlib import contextmanager
from pathlib import Path

from .io import append_jsonl, digest, utc_now, writer_lock


@contextmanager
def access(split, *, final=False, results="results", command, identity=None):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split: {split}")
    if split != "test":
        yield
        return
    if not final:
        raise PermissionError(f"{command}: consuming test data requires --final")
    log = Path(results) / "test_runs.log"
    event = {"time": utc_now(), "command": command, "identity": identity or {}}
    event["access_id"] = digest(event)
    with writer_lock(log):
        append_jsonl(log, {**event, "outcome": "started"})
    try:
        yield
    except BaseException as exc:
        with writer_lock(log):
            append_jsonl(
                log,
                {**event, "time": utc_now(), "outcome": "failed", "error_type": type(exc).__name__},
            )
        raise
    else:
        with writer_lock(log):
            append_jsonl(log, {**event, "time": utc_now(), "outcome": "completed"})


def train_only(items):
    if any(item.split != "train" for item in items):
        raise PermissionError("Training pools accept train records only, even with --final")
