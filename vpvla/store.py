"""Files that appear only when they are complete, and derived data addressed by everything that made it.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        before = os.fstat(fh.fileno())
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed while hashing {path}")
    return digest.hexdigest()


def atomic_write(path: Path, data: str | bytes) -> None:
    """Replace a file in one step, so an interrupted write leaves its previous contents readable."""
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def published(out: Path) -> Iterator[Path]:
    """A new folder that gets the name `out` when the block ends without an error. Fails if `out` holds files."""
    folder = out.with_name(f".{out.name}.{uuid.uuid4().hex[:8]}")
    folder.mkdir(parents=True)
    try:
        yield folder
        os.rename(folder, out)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def artifact(store: Path, kind: str, inputs: dict[str, Any], build: Callable[[Path], None]) -> Path:
    """The folder that `build` fills, made once for these `inputs` and this version of the module of `build`.

    `inputs` must name all that the result depends on, with contents as digests. inputs.json in the folder lists them.
    """
    code = hashlib.sha256(Path(build.__code__.co_filename).read_bytes()).hexdigest()
    text = json.dumps({"inputs": inputs, "code": code}, indent=1, sort_keys=True)
    out = store / kind / hashlib.sha256(text.encode()).hexdigest()[:24]
    if not out.exists():
        try:
            with published(out) as folder:
                build(folder)
                (folder / "inputs.json").write_text(text)
        except OSError:
            if not out.exists():  # otherwise another process published the same first
                raise
    return out


def listing(root: Path, files: Iterable[Path]) -> str:
    """Identify files that are too many or too large to read at every start, by name, size and time of change."""
    rows = sorted((f.relative_to(root).as_posix(), f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
