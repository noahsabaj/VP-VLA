"""Test deployment using local Git repositories, without connecting to the lab."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
    guard = mac / "scripts/gpu0.sh"
    guard.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'if [[ "$1" == environment ]]; then\n'
        '    [[ "$2" == --check && "$3" == docs/yilab-stack.json && -z "${BAD_ENV:-}" ]]\n'
        "    exit\n"
        "fi\n"
        '[[ "$1" == eval && -z "$(git branch --show-current)" ]] || exit 1\n'
        'git rev-parse HEAD\nprintf "%s\\n" "$@"\n'
    )
    guard.chmod(0o700)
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

    def launch(mode, *args, ok=True):
        result = _command(["bash", script, mode, *args], mac, env=env)
        assert (result.returncode == 0) == ok, result.stderr
        return result.stdout.strip()

    launch("status")
    launch("eval", ok=False)
    launch("sync", "unexpected", ok=False)
    (mac / "source").write_text("v2")
    launch("pin", ok=False)
    launch("eval", "--dry-run", ok=False)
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

    (mac / "source").write_text("v3")
    _command(["git", "commit", "-am", "v3"], mac, check=True)
    _command(["git", "push", "origin", "main"], mac, check=True)
    argv = ["--dry-run", "--name", "space ' $HOME ; $(exit 1)"]
    (lab / "source").write_text("new work")
    launch("eval", *argv, ok=False)
    assert (lab / "source").read_text() == "new work"
    (lab / "source").write_text("v2")
    env["BAD_ENV"] = "1"
    assert not launch("eval", *argv, ok=False)
    del env["BAD_ENV"]
    sha = _command(["git", "rev-parse", "HEAD"], mac, check=True).stdout.strip()
    assert launch("eval", *argv).splitlines() == [sha, "eval", *argv]
    assert (lab / "source").read_text() == "v3"
    assert (target / "source").read_text() == "dirty"
    launch("status")
    _command(["git", "switch", "-c", "study/one"], mac, check=True)
    (mac / "source").write_text("v4")
    _command(["git", "commit", "-am", "v4"], mac, check=True)
    _command(["git", "push", "origin", "HEAD"], mac, check=True)
    feature = _command(["git", "rev-parse", "HEAD"], mac, check=True).stdout.strip()
    assert launch("eval", *argv).splitlines() == [feature, "eval", *argv]
    assert (lab / "source").read_text() == "v3"


def test_result_snapshot_round_trip_and_tamper_detection(tmp_path):
    import io

    from scripts.snapshot import collect, verify

    base = tmp_path / "root"
    root = base / "study"
    root.mkdir(parents=True)
    (root / "video.mp4").write_bytes(b"not for transfer")
    (root / "weights.pt").write_bytes(b"not for transfer")
    (root / "episodes.jsonl").write_bytes(b"{}\n")
    (root / "run.json").write_bytes(b"{}")
    (root / "logs").mkdir()
    (root / "logs" / "config.json").write_text("ignored")
    script = Path(__file__).resolve().parents[1] / "scripts/snapshot.py"
    result = subprocess.run(
        [sys.executable, str(script), "pack", "--root", str(base), "study"], check=True, capture_output=True
    )
    dest = tmp_path / "collected"
    digest = collect(io.BytesIO(result.stdout), dest)
    assert digest == verify(dest)
    assert {x.name for x in (dest / "study").iterdir()} == {"run.json", "episodes.jsonl"}
    (dest / "study" / "episodes.jsonl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match=r"episodes\.jsonl"):
        verify(dest)
    with pytest.raises(subprocess.CalledProcessError):
        _command([sys.executable, str(script), "pack", "--root", str(base), "../"], tmp_path, check=True)


@pytest.mark.skipif(os.name != "posix", reason="YiLab uses bash and symbolic links")
def test_guarded_preview_stays_local_without_occupying_gpu(tmp_path):
    root = tmp_path / "personal"
    root.mkdir()
    (root / "vpvla-env.sh").write_text('export SIMPLER_PYTHON="$TEST_PYTHON"\n')
    script = Path(__file__).resolve().parents[1] / "scripts/gpu0.sh"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(root),
        "VPVLA_ROOT": str(root),
        "TEST_PYTHON": sys.executable,
    }
    if sys.platform == "darwin":
        # The lab has GNU realpath. Emulate its missing-leaf option on macOS.
        tool = tmp_path / "realpath"
        tool.write_text(f"#!{sys.executable}\nimport os, sys\nprint(os.path.realpath(sys.argv[-1]))\n")
        tool.chmod(0o700)
        env["PATH"] = f"{tmp_path}:{env['PATH']}"
    args = ["bash", str(script), "eval", "--dry-run", "--name", "preview", "--episodes", "1"]
    result = _command(args, root, env=env, check=True)
    assert "DRY RUN: preview" in result.stdout
    assert not (root / "gpu0_queue").exists() and not (root / "runs").exists()
    (root / "runs").symlink_to(tmp_path, target_is_directory=True)
    assert _command(args, root, env=env).returncode != 0
    assert not (tmp_path / "preview").exists()
