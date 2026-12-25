"""Which code ran, and who may write a run."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from vpvla.spec import Source
from vpvla.store import file_digest


def _git(root: Path, *command: str) -> str | None:
    try:
        return subprocess.run(["git", *command], cwd=root, text=True, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def changed_files(root: Path, packages: Sequence[str]) -> list[str] | None:
    """The modified files of a checkout and the new ones in its packages, or None when git cannot tell.

    A new file elsewhere is no code of a run, but a run file, a model or a result. A package can be in a submodule.
    """
    if _git(root, "rev-parse", "--verify", "HEAD") is None:
        return None
    found: dict[str, None] = {}
    for folder, new in ((root, "no"), *((root / package, "all") for package in packages)):
        status = _git(folder, "status", "--porcelain", f"--untracked-files={new}", "--", ".")
        if status is None:
            return None
        found |= dict.fromkeys(line[3:] for line in status.splitlines())
    return list(found)


def read_source(root: Path, packages: Sequence[str]) -> Source:
    """The commit of a checkout, and a digest of its source files with uncommitted edits but without results."""
    digest = hashlib.sha256()
    for package in sorted(packages):
        for path in sorted((root / package).rglob("*")):
            if path.suffix in {".py", ".json", ".yaml", ".toml", ".yml"} and path.is_file():
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(file_digest(path).encode())
    commit, changed = _git(root, "rev-parse", "--verify", "HEAD"), changed_files(root, packages)
    dirty = None if changed is None else bool(changed)
    return Source(commit=(commit or "unknown").strip(), dirty=dirty, sha256=digest.hexdigest())


@contextmanager
def run_lock(run_dir: Path) -> Iterator[int]:
    """One writer per run, including simultaneous resumptions.

    The lock is free once this process and all that inherited the yielded descriptor have exited. A worker that
    outlives a killed launcher for a moment therefore still blocks a resume.
    """
    import fcntl

    run_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {run_dir}") from exc
        yield fd
    finally:
        os.close(fd)
