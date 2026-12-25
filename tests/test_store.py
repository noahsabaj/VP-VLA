"""Exports and derived data appear only when they are complete, and derived data only for its own inputs."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import time
from pathlib import Path

import pytest

from vpvla.store import artifact, atomic_write, listing, published


def test_atomic_write_replaces_text_and_bytes(tmp_path, monkeypatch) -> None:
    path = tmp_path / "state.json"
    atomic_write(path, "é\n")
    assert path.read_bytes() == "é\n".encode()
    atomic_write(path, b"\x00\x01")
    assert path.read_bytes() == b"\x00\x01"

    def fail(*paths):
        raise OSError("disk full")

    monkeypatch.setattr("vpvla.store.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        atomic_write(path, "new")
    assert path.read_bytes() == b"\x00\x01"
    assert list(tmp_path.iterdir()) == [path]


def test_an_interrupted_export_leaves_nothing_and_a_finished_one_stays(tmp_path) -> None:
    out = tmp_path / "exports" / "set"
    with pytest.raises(KeyboardInterrupt), published(out) as folder:
        (folder / "a").write_text("half")
        assert not out.exists()
        raise KeyboardInterrupt
    assert list(out.parent.iterdir()) == []
    with published(out) as folder:
        (folder / "a").write_text("first")
    with pytest.raises(OSError), published(out) as folder:
        (folder / "a").write_text("second")
    assert [p.name for p in out.parent.iterdir()] == ["set"] and (out / "a").read_text() == "first"


def _collect(store: Path, seed: int, files: int, seconds: float = 0.0) -> Path:
    def build(out: Path) -> None:
        for i in range(files):
            (out / str(i)).write_text(str(seed))
        time.sleep(seconds)

    return artifact(store, "numbers", {"seed": seed}, build)


def test_derived_data_is_made_once_for_each_input(tmp_path) -> None:
    first = _collect(tmp_path, 1, 2)
    assert (first / "0").read_text() == "1" and json.loads((first / "inputs.json").read_text())["inputs"] == {"seed": 1}
    assert _collect(tmp_path, 1, 9) == first and len(list(first.iterdir())) == 3  # not built again
    assert (_collect(tmp_path, 2, 2) / "0").read_text() == "2"

    def broken(out: Path) -> None:
        (out / "half").touch()
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        artifact(tmp_path, "broken", {}, broken)
    assert list((tmp_path / "broken").iterdir()) == []


def test_parallel_and_killed_builders_never_publish_a_partial_folder(tmp_path) -> None:
    fork = multiprocessing.get_context("fork")
    builders = [fork.Process(target=_collect, args=(tmp_path, 1, 50, 0.2)) for _ in range(4)]
    killed = fork.Process(target=_collect, args=(tmp_path, 2, 50, 60))
    for process in (*builders, killed):
        process.start()
    for process in builders:
        process.join()
        assert process.exitcode == 0
    os.kill(killed.pid, signal.SIGKILL)
    killed.join()
    (folder,) = (p for p in (tmp_path / "numbers").iterdir() if not p.name.startswith("."))
    assert len(list(folder.iterdir())) == 51 and (folder / "0").read_text() == "1"


def test_a_listing_notices_new_changed_and_renamed_files(tmp_path) -> None:
    file = tmp_path / "a"
    file.write_text("1")
    os.utime(file, (0, 0))
    seen = {listing(tmp_path, tmp_path.iterdir())}
    (tmp_path / "b").touch()
    seen.add(listing(tmp_path, tmp_path.iterdir()))
    os.utime(file, (1, 1))
    seen.add(listing(tmp_path, tmp_path.iterdir()))
    file.rename(tmp_path / "c")
    seen.add(listing(tmp_path, tmp_path.iterdir()))
    assert len(seen) == 4
