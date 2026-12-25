#!/usr/bin/env python3
"""Fetch immutable, checksummed experiment metadata, excluding weights, video and service logs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

FILES = {
    "run.json",
    "episodes.jsonl",
    "config.json",
    "train_episodes.jsonl",
    "live_curve.jsonl",
    "causal_rerouting.json",
    "idle_power.json",
    "solo_audit.json",
    "smoke_report.json",
    "results_summary.json",
    "winning_profile.json",
    "tasks.jsonl",
    "info.json",
    "action_probes.jsonl",
    "summary.jsonl",
    "dataset_statistics.json",
    "config.yaml",
    "launch.txt",
    "contract.json",
}
MANIFEST = "checksums.json"


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paths(root: Path, folder: str):
    base = root / folder
    if (
        not base.is_dir()
        or not base.resolve().is_relative_to(root)
        or Path(folder).is_absolute()
        or ".." in Path(folder).parts
    ):
        raise ValueError(f"Invalid result folder {folder!r}")
    for directory, children, files in os.walk(base):
        parent = Path(directory)
        children[:] = [
            d
            for d in children
            if d not in {"logs", "videos", "demos", "checkpoints", ".git"}
            and not d.startswith(("interrupted-", "."))
            and not (parent / d).is_symlink()
        ]
        for name in files:
            path = parent / name
            if (
                not path.is_symlink()
                and path.is_file()
                and (name in FILES or (parent.name in ("models", "configs") and name.endswith(".json")))
            ):
                yield path


def pack(root: Path, folders: list[str]) -> None:
    """Runs on YiLab, streaming directly to stdout without writing server-side archives."""
    root = root.resolve()
    paths = set()
    for folder in folders:
        found = set(_paths(root, folder))
        if not found:
            raise ValueError(f"No result metadata in {folder}")
        paths.update(found)
    before = {p: p.stat() for p in paths}
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for path in sorted(paths):
            archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
        checksums = {p.relative_to(root).as_posix(): _hash(p) for p in sorted(paths)}
        for path, initial in before.items():
            final = path.stat()
            if (
                initial.st_mtime_ns != final.st_mtime_ns
                or initial.st_size != final.st_size
                or not os.path.samestat(initial, final)
            ):
                raise RuntimeError(f"{path} changed during collection, retry after the run finishes")
        if {p for folder in folders for p in _paths(root, folder)} != paths:
            raise RuntimeError("The set of result files changed during collection, retry after the run finishes")
        import io

        payload = json.dumps(checksums, indent=2, sort_keys=True).encode() + b"\n"
        entry = tarfile.TarInfo(MANIFEST)
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))


def verify(folder: Path) -> str:
    """Check completeness and content even when the VPN is unavailable."""
    if any(p.is_symlink() for p in folder.rglob("*")):
        raise ValueError("Unexpected symlink in experiment snapshot")
    hashes = json.loads((folder / MANIFEST).read_bytes())
    actual = {
        p.relative_to(folder).as_posix(): _hash(p)
        for p in folder.rglob("*")
        # Finder adds .DS_Store files. `pack` never includes that name.
        if p.is_file() and p != folder / MANIFEST and p.name != ".DS_Store"
    }
    if not hashes or hashes != actual:
        diff = [n for n in sorted(set(actual) | set(hashes)) if actual.get(n) != hashes.get(n)]
        raise ValueError(f"Invalid snapshot. Changed or missing files: {diff[:8]}")
    digest = _hash(folder / MANIFEST)
    if len(folder.name) == 64 and all(c in "0123456789abcdef" for c in folder.name) and folder.name != digest:
        raise ValueError("Snapshot name does not match its checksum manifest")
    return digest


def collect(stream, destination: Path) -> str:
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for entry in archive:
            path = destination / entry.name
            if not entry.isfile() or not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Unexpected path or link in result stream")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                shutil.copyfileobj(archive.extractfile(entry), out)
    return verify(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("pack", "fetch"):
        p = sub.add_parser(action)
        p.add_argument("folders", nargs="+")
        p.add_argument("--root", type=Path, default=Path("/data2/noah"))
        if action == "fetch":
            p.add_argument("--host", default="yilab")
            p.add_argument("--out", type=Path, default=Path("output/snapshots"))
    sub.add_parser("verify").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "pack":
        pack(args.root, args.folders)
    elif args.action == "verify":
        print(verify(args.folder))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        command = shlex.join(["python3", "-", "pack", "--root", str(args.root), "--", *args.folders])
        with tempfile.TemporaryDirectory(dir=args.out) as tmp:
            stage = Path(tmp) / "data"
            with (
                Path(__file__).open("rb") as code,
                subprocess.Popen(  # noqa: TID251 - this script runs without vpvla
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", args.host, command],
                    stdin=code,
                    stdout=subprocess.PIPE,
                ) as proc,
            ):
                broken = None
                try:
                    digest = collect(proc.stdout, stage)
                except (tarfile.TarError, EOFError, OSError) as exc:
                    # Usually the remote command failed. Read the rest of its output to learn the exit status.
                    broken = exc
                    while proc.stdout.read(1024**2):
                        pass
                if status := proc.wait():
                    raise RuntimeError(f"Remote collection failed (exit {status})") from broken
                if broken:
                    raise broken
            target = args.out / digest
            if target.exists():
                if verify(target) != digest:
                    raise ValueError(f"Unexpected snapshot contents in {target}")
            else:
                stage.rename(target)
            print(target)


if __name__ == "__main__":
    main()
