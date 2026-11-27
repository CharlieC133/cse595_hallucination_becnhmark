from pathlib import Path

from .io import digest, read_json, write_json, writer_lock


class DiskCache:
    def __init__(self, root, identity):
        self.root = Path(root)
        self.identity = identity

    def get_or_compute(self, key, compute):
        full_key = {"identity": self.identity, "key": key}
        hashed = digest(full_key)
        path = self.root / hashed[:2] / (hashed + ".json")
        with writer_lock(path):
            if path.exists():
                entry = read_json(path)
                if entry["key"] != full_key or digest(entry["value"]) != entry["value_hash"]:
                    raise ValueError(f"Corrupt cache: {path}")
                return entry["value"], True
            value = compute()
            write_json(path, {"key": full_key, "value": value, "value_hash": digest(value)})
            return value, False
