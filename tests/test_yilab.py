"""Test deployment using local Git repositories, without connecting to the lab."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


def _command(args, cwd, **kwargs):
    return subprocess.run(args, cwd=cwd, text=True, capture_output=True, **kwargs)


@pytest.mark.skipif(os.name != "posix", reason="YiLab uses bash and symbolic links")
def test_pin_and_fast_forward_never_replace_edits(tmp_path):
    origin, mac, lab = (tmp_path / name for name in ("origin", "mac", "lab"))
    _command(["git", "init", "--bare", "--initial-branch=main", str(origin)], tmp_path, check=True)
    _command(["git", "clone", str(origin), str(mac)], tmp_path, check=True)
    for config in ("user.name=Tester", "user.email=test@example.invalid", "commit.gpgSign=false"):
        _command(["git", "config", *config.split("=")], mac, check=True)
    (mac / "scripts").mkdir()
    script = "scripts/yilab.sh"
    shutil.copy(Path(__file__).resolve().parents[1] / script, mac / script)
    (mac / ".gitignore").write_text("/playground\n")
    (mac / "source").write_text("v1")
    _command(["git", "add", "."], mac, check=True)
    _command(["git", "commit", "-m", "v1"], mac, check=True)
    _command(["git", "push", "origin", "main"], mac, check=True)
    _command(["git", "clone", str(origin), str(lab)], tmp_path, check=True)
    (lab / "playground").mkdir()
    shim = tmp_path / "ssh"
    shim.write_text('#!/usr/bin/env bash\nexec bash -c "${!#}"\n')
    shim.chmod(0o700)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "YILAB_REPO": str(lab)}

    def launch(mode, *, ok=True):
        result = _command(["bash", script, mode], mac, env=env)
        assert (result.returncode == 0) == ok, result.stderr
        return result.stdout.strip()

    launch("status")
    (mac / "source").write_text("v2")
    launch("pin", ok=False)
    _command(["git", "commit", "-am", "v2"], mac, check=True)
    launch("sync", ok=False)
    _command(["git", "push", "origin", "main"], mac, check=True)
    launch("status", ok=False)
    target = Path(launch("pin"))
    assert (target / "source").read_text() == "v2" and (lab / "source").read_text() == "v1"
    assert (target / "playground").samefile(lab / "playground")
    assert Path(launch("pin")) == target
    (target / "source").write_text("dirty")
    launch("pin", ok=False)
    assert (target / "source").read_text() == "dirty"
    (lab / "source").write_text("unsaved")
    launch("sync", ok=False)
    assert (lab / "source").read_text() == "unsaved"
    (lab / "source").write_text("v1")
    launch("sync")
    launch("status")
    assert (lab / "source").read_text() == "v2"
