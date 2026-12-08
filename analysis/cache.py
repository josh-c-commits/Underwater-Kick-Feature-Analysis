"""Portable fingerprints and atomic writes for derived per-clip files."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=128)
def _file_hash(path, size, modified, changed):
    sha = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fingerprint(path):
    path = Path(path)
    stat = path.stat()
    return _file_hash(path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def atomic_target(path):
    """A partial CSV, video, or native model result must never look complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".pending-") as folder:
        temporary = Path(folder) / path.name
        yield temporary
        os.replace(temporary, path)


def write_json(path, data):
    with atomic_target(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


class Records:
    """Reuse a stage only when its inputs AND complete outputs match."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.data = read_json(path) if self.path.is_file() else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid stage record {path}; preserve your manual data/ inputs "
                             "and remove this derived record to rebuild.") from exc

    def current(self, stage, inputs, outputs):
        record = self.data.get(stage, {})
        return (record.get("inputs") == digest(inputs)
                and all(Path(p).is_file() for p in outputs)
                and record.get("outputs") == [fingerprint(p) for p in outputs])

    def done(self, stage, inputs, outputs):
        self.data[stage] = {"inputs": digest(inputs), "outputs": [fingerprint(p) for p in outputs]}
        write_json(self.path, self.data)
