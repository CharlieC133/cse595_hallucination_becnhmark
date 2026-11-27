import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    atomic_text(path, "".join(canonical(row) + "\n" for row in rows))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{number}: empty record")
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: corrupt JSON") from exc


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def recover_tail(path):
    """Only an invalid, unterminated final JSON fragment can be discarded."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("rb+") as stream:
        data = stream.read()
        if not data or data.endswith(b"\n"):
            return
        last_newline = data.rfind(b"\n") + 1
        try:
            json.loads(data[last_newline:])
        except (json.JSONDecodeError, UnicodeDecodeError):
            stream.seek(last_newline)
            stream.truncate()
        else:
            stream.seek(0, 2)
            stream.write(b"\n")


@contextmanager
def writer_lock(path):
    lock = Path(str(path) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"Writer lock exists: {lock}; inspect owner before removing") from exc
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        yield
    finally:
        lock.unlink()


def code_identity():
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-pager", *args], stderr=subprocess.DEVNULL, text=True
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "worktree": digest(git("diff", "HEAD"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "worktree": None}


def safe_name(value):
    import re

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe artifact name: {value!r}")
    return value
