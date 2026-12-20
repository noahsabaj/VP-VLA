"""Offline integration checks for the Mac, GitHub and YiLab reconciliation workflow."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.snapshot import collect, verify

ROOT = Path(__file__).resolve().parents[1]


def test_sync_keeps_running_checkouts_detached_and_refuses_drift(tmp_path):
    local, lab, origin = tmp_path / "author", tmp_path / "compute node" / "repo", tmp_path / "origin.git"
    tools = tmp_path / "bin"
    tools.mkdir()
    # The SSH fixture runs the same remote shell body in another local clone.
    ssh = tools / "ssh"
    ssh.write_text('#!/bin/bash\nexec bash -c "${!#}"\n')
    ssh.chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{tools}:{os.environ['PATH']}",
        YILAB_REPO=str(lab),
        YILAB_HOST="fixture",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Fixture",
        GIT_COMMITTER_NAME="Fixture",
        GIT_AUTHOR_EMAIL="fixture@example.org",
        GIT_COMMITTER_EMAIL="fixture@example.org",
    )

    def run(cwd, *cmd, success=True):
        result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=20)
        assert (result.returncode == 0) == success, result.stderr
        return result.stdout.strip()

    def sync(action, **kwargs):
        return run(local, "bash", "scripts/yilab.sh", action, **kwargs)

    run(tmp_path, "git", "init", "--bare", "--initial-branch=main", origin)
    run(tmp_path, "git", "clone", origin, local)
    (local / "scripts").mkdir()
    shutil.copyfile(ROOT / "scripts/yilab.sh", local / "scripts/yilab.sh")
    env_check = local / "scripts/gpu0.sh"
    env_check.write_text('#!/bin/bash\n[[ "$*" == "environment --check docs/yilab-stack.json" ]] && echo matched\n')
    env_check.chmod(0o700)
    (local / ".gitignore").write_text("/playground\n")
    run(local, "git", "add", ".")
    run(local, "git", "commit", "-m", "Initial")
    run(local, "git", "push", "origin", "main")
    run(tmp_path, "git", "clone", origin, lab)
    (lab / "playground").mkdir()
    sync("status")
    assert sync("env") == "matched"
    pinned = Path(sync("pin"))
    original = run(pinned, "git", "rev-parse", "HEAD")
    assert pinned.name == original
    assert run(pinned, "git", "branch", "--show-current") == ""
    assert (pinned / "playground").samefile(lab / "playground")
    assert Path(sync("pin")) == pinned
    (local / "new").write_text("edit")
    sync("env", success=False)
    sync("sync", success=False)
    run(local, "git", "add", "new")
    run(local, "git", "commit", "-m", "Update")
    sync("pin", success=False)
    run(local, "git", "push", "origin", "main")
    sync("status", success=False)
    (lab / "uncommitted").write_text("local work")
    sync("env", success=False)
    sync("sync", success=False)
    assert (lab / "uncommitted").read_text() == "local work"
    (lab / "uncommitted").unlink()
    assert Path(sync("sync")).samefile(lab)
    sync("status")
    assert run(pinned, "git", "rev-parse", "HEAD") == original and not (pinned / "new").exists()
    run(lab, "git", "switch", "-c", "other")
    sync("status", success=False)
    sync("sync", success=False)
    run(lab, "git", "switch", "main")
    run(lab, "git", "commit", "--allow-empty", "-m", "Only in lab")
    lab_tip = run(lab, "git", "rev-parse", "HEAD")
    sync("sync", success=False)
    assert run(lab, "git", "rev-parse", "HEAD") == lab_tip


def test_result_snapshot_omits_heavy_files_and_binds_its_name(tmp_path):
    lab = tmp_path / "lab"
    run = lab / "run"
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}")
    (run / "episodes.jsonl").write_text('{"success":true}\n')
    (run / "checkpoint.pt").write_bytes(b"weights")
    (run / "logs").mkdir()
    (run / "logs" / "config.json").write_text("private diagnostic")
    (run / "config.json").symlink_to(run / "run.json")
    raw = subprocess.check_output([sys.executable, ROOT / "scripts/snapshot.py", "pack", "run", "--root", lab])
    stage = tmp_path / "stage"
    digest = collect(io.BytesIO(raw), stage)
    target = stage.rename(tmp_path / digest)
    assert verify(target) == digest
    assert {p.name for p in (target / "run").iterdir()} == {"run.json", "episodes.jsonl"}
    (target / "run" / "extra").symlink_to(run / "run.json")
    with pytest.raises(ValueError, match="symlink"):
        verify(target)
    (target / "run" / "extra").unlink()
    manifest = target / "checksums.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="name"):
        verify(target)
    (target / "run/episodes.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Changed"):
        verify(target)
