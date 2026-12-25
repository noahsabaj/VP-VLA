"""Test deployment using local Git repositories, without connecting to the lab."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import SPOON_TASK, make_manifest, make_spec, make_trial, write_run

from scripts.snapshot import verify
from vpvla import resolve
from vpvla.__main__ import main
from vpvla.machine import Machine

REPO = Path(__file__).resolve().parents[1]
RUN_REMOTE_COMMAND = 'exec bash -c "${!#}"'


def _command(args, cwd, **kwargs):
    return subprocess.run(args, cwd=cwd, text=True, capture_output=True, **kwargs)


def _tool(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/usr/bin/env bash\n{body}\n")
    path.chmod(0o700)


@pytest.fixture
def checkouts(tmp_path):
    """Mac and lab clones of one origin. The ssh stand-in runs the remote command in the lab clone."""
    if os.name != "posix":
        pytest.skip("YiLab uses bash and symbolic links")
    origin, mac, lab, tools = (tmp_path / name for name in ("origin.git", "mac", "compute node/repo", "bin"))
    env = {
        **os.environ,
        "PATH": f"{tools}:{os.environ['PATH']}",
        "YILAB_REPO": str(lab),
        "YILAB_HOST": "fixture",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        **{f"GIT_{role}_NAME": "Tester" for role in ("AUTHOR", "COMMITTER")},
        **{f"GIT_{role}_EMAIL": "test@example.invalid" for role in ("AUTHOR", "COMMITTER")},
    }

    def git(folder, *args):
        return _command(["git", *args], folder, env=env, check=True).stdout.strip()

    def publish(text, branch="main"):
        (mac / "source").write_text(text)
        git(mac, "add", ".")
        git(mac, "commit", "-m", text)
        git(mac, "push", "origin", branch)
        return git(mac, "rev-parse", "HEAD")

    def launch(mode, *args, error=None):
        result = _command(["bash", "scripts/yilab.sh", mode, *args], mac, env=env, timeout=60)
        if error is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0 and error in result.stderr and not result.stdout, result
        return result.stdout.strip()

    _tool(tools / "ssh", RUN_REMOTE_COMMAND)
    git(tmp_path, "init", "--bare", "--initial-branch=main", str(origin))
    git(tmp_path, "clone", str(origin), str(mac))
    _tool(
        mac / "scripts/gpu0.sh",
        """set -eu
        if [[ "$1" == environment ]]; then
            shift
            if [[ "$1" == --verify-inputs ]]; then printf '%s\\n' "$@"; exit; fi
            if [[ "$1" == --core ]]; then echo core; shift; fi
            [[ "$*" == '--check docs/yilab-stack.json' && -z "${BAD_ENV:-}" ]] || { echo 'other versions' >&2; exit 1; }
            echo matched
            exit
        fi
        [[ "$1" == eval && -z "$(git branch --show-current)" ]] || exit 1
        git rev-parse HEAD
        printf '%s\\n' "$@\"""",
    )
    shutil.copy(REPO / "scripts/yilab.sh", mac / "scripts")
    (mac / ".gitignore").write_text("/playground\n")
    first = publish("v1")
    git(tmp_path, "clone", str(origin), str(lab))
    (lab / "playground").mkdir()
    return SimpleNamespace(mac=mac, lab=lab, env=env, first=first, git=git, publish=publish, launch=launch)


def test_sync_and_pin_never_replace_edits(checkouts):
    mac, lab, git, launch = checkouts.mac, checkouts.lab, checkouts.git, checkouts.launch
    launch("status")
    pinned = Path(launch("pin"))
    assert pinned.name == checkouts.first == git(pinned, "rev-parse", "HEAD")
    assert git(pinned, "branch", "--show-current") == ""
    assert (pinned / "playground").samefile(lab / "playground")
    assert Path(launch("pin")) == pinned

    (mac / "source").write_text("v2")
    launch("status", error="M source")
    for mode in (["pin"], ["sync"], ["env"], ["eval", "--dry-run"]):
        launch(*mode, error="Mac must be clean and match the pushed branch")
    git(mac, "commit", "-am", "not pushed")
    launch("sync", error="Mac must be clean and match the pushed branch")
    second = checkouts.publish("v2 published")
    launch("status", error="checkouts differ")
    target = Path(launch("pin"))
    assert target.name == second
    assert (target / "source").read_text() == "v2 published" and (lab / "source").read_text() == "v1"

    (target / "source").write_text("dirty")
    launch("pin", error="uncommitted edits on YiLab")
    assert (target / "source").read_text() == "dirty"
    for name in ("source", "untracked"):
        (lab / name).write_text("unsaved")
        launch("sync", error="YiLab main is dirty")
        launch("env", error="checkouts differ")
        assert (lab / name).read_text() == "unsaved"
        git(lab, "stash", "--include-untracked")
    assert Path(launch("sync")).samefile(lab)
    launch("status")
    assert (lab / "source").read_text() == "v2 published"
    assert git(pinned, "rev-parse", "HEAD") == checkouts.first and (pinned / "source").read_text() == "v1"
    assert Path(launch("pin", checkouts.first[:10])) == Path(launch("pin", checkouts.first)) == pinned
    assert (lab / "source").read_text() == "v2 published"

    git(lab, "switch", "-c", "other")
    launch("status", error="checkouts differ")
    launch("sync", error="another branch is checked out")
    git(lab, "switch", "main")
    git(lab, "commit", "--allow-empty", "-m", "Only in lab")
    lab_tip = git(lab, "rev-parse", "HEAD")
    launch("sync", error="YiLab has divergent commits")
    assert git(lab, "rev-parse", "HEAD") == lab_tip


def test_eval_runs_the_published_revision_with_checked_versions(checkouts):
    mac, lab, launch = checkouts.mac, checkouts.lab, checkouts.launch
    assert launch("env") == "matched"
    assert launch("env", "--core") == "core\nmatched"
    assert launch("inputs").splitlines() == ["--verify-inputs", str(lab.parent.resolve()), "docs/yilab-inputs.json"]

    sha = checkouts.publish("v2")
    # A run file on the lab, and values with spaces, quotes and JSON
    argv = ["/data2/my runs/a.json", "--set", "name=space ' $HOME ; $(exit 1)", "--dry-run"]
    argv += ["--set", 'execution={"kind": "Parallel", "workers": 2}', "--set", "controller.model=~/models/a b.json"]
    (lab / "source").write_text("new work")
    launch("eval", *argv, error="YiLab main is dirty")
    assert (lab / "source").read_text() == "new work"
    (lab / "source").write_text("v1")
    checkouts.env["BAD_ENV"] = "1"
    launch("eval", *argv, error="other versions")
    del checkouts.env["BAD_ENV"]
    assert launch("eval", *argv).splitlines() == [sha, "eval", *argv]
    assert launch("eval", "--core", *argv).splitlines() == [sha, "eval", "--core", *argv]
    assert (lab / "source").read_text() == "v2"
    launch("status")

    checkouts.git(mac, "switch", "-c", "study/one")
    for mode in (["status"], ["pin"], ["eval", *argv]):
        launch(*mode, error="Branch study/one is not on origin")
    feature = checkouts.publish("v3", "study/one")
    launch("sync", error="Sync only advances main")
    assert launch("eval", *argv).splitlines() == [feature, "eval", *argv]
    assert (lab / "source").read_text() == "v2"
    checkouts.git(mac, "switch", "main")
    launch("pin", feature, error="must be in the published history of main")


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["sync", "unexpected"], "Unexpected arguments for sync"),
        (["env", "--unexpected"], "Expected env [--core]"),
        (["eval"], "Pass a run file"),
        (["eval", "--core"], "Pass a run file"),
        (["pin", "HEAD~1"], "Expected pin [COMMIT]"),
        (["pin", "--help"], "Expected pin [COMMIT]"),
        (["unknown"], "Usage:"),
    ],
)
def test_invalid_deployment_arguments_stop_before_any_connection(args, error):
    result = _command(["bash", "scripts/yilab.sh", *args], REPO, env={**os.environ, "YILAB_HOST": "lab.invalid"})
    assert result.returncode == 2 and error in result.stderr


@pytest.fixture
def fetch(tmp_path):
    """Run `snapshot.py fetch` with an ssh stand-in. Results lie in tmp_path/lab and snapshots in tmp_path/out."""
    if os.name != "posix":
        pytest.skip("The ssh stand-in is a bash script")
    tools = tmp_path / "bin"
    _tool(tools / "python3", f'exec "{sys.executable}" "$@"')
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
    folders = ["--root", str(tmp_path / "lab"), "--out", str(tmp_path / "out")]

    def run(*names, ssh=RUN_REMOTE_COMMAND):
        _tool(tools / "ssh", ssh)
        return _command([sys.executable, REPO / "scripts/snapshot.py", "fetch", *names, *folders], tmp_path, env=env)

    return run


def _write_files(folder, *names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(f"{name}\n")


def test_snapshot_holds_only_metadata_and_detects_changes(tmp_path, fetch):
    lab = tmp_path / "lab"
    evaluation = ["run.json", "episodes.jsonl"]
    training = ["action_probes.jsonl", "summary.jsonl", "dataset_statistics.json", "config.yaml", "launch.txt"]
    training += ["contract.json"]
    _write_files(lab / "study", *evaluation, "video.mp4", "weights.pt", "logs/config.json")
    (lab / "study/config.json").symlink_to(lab / "study/run.json")
    _write_files(lab / "tuned", *training, "train.log", "checkpoints/steps_9_pytorch_model.pt", "final_model/model.pt")
    result = fetch("study", "tuned")
    snapshot = Path(result.stdout.strip())
    assert snapshot.parent == tmp_path / "out", result.stderr
    assert verify(snapshot) == snapshot.name
    copied = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    assert copied == {"checksums.json", *(f"study/{n}" for n in evaluation), *(f"tuned/{n}" for n in training)}

    # Finder adds these files when a folder is opened.
    _write_files(snapshot, ".DS_Store", "study/.DS_Store")
    assert verify(snapshot) == snapshot.name
    assert fetch("study", "tuned").stdout.strip() == str(snapshot)
    assert list((tmp_path / "out").iterdir()) == [snapshot]

    extra = snapshot / "study/extra"
    extra.write_text("added")
    with pytest.raises(ValueError, match=r"Changed or missing files.*study/extra"):
        verify(snapshot)
    extra.unlink()
    extra.symlink_to(lab / "study/run.json")
    with pytest.raises(ValueError, match="symlink"):
        verify(snapshot)
    extra.unlink()
    manifest = snapshot / "checksums.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="name does not match"):
        verify(snapshot)
    (snapshot / "study/episodes.jsonl").write_text("changed")
    with pytest.raises(ValueError, match=r"Changed or missing files.*episodes\.jsonl"):
        verify(snapshot)


@pytest.mark.parametrize(
    ("folder", "ssh", "error"),
    [
        ("study", "exit 255", "RuntimeError: Remote collection failed (exit 255)"),
        ("study", 'bash -c "${!#}" | head -c 60; exit 255', "RuntimeError: Remote collection failed (exit 255)"),
        ("missing", RUN_REMOTE_COMMAND, "RuntimeError: Remote collection failed (exit 1)"),
        ("../", RUN_REMOTE_COMMAND, "ValueError: Invalid result folder '../'"),
        # The remote command succeeded, so the message must describe the local problem.
        ("study", "echo welcome", "tarfile.ReadError"),
    ],
)
def test_failed_snapshot_fetch_names_the_failed_side(tmp_path, fetch, folder, ssh, error):
    _write_files(tmp_path / "lab/study", "run.json")
    result = fetch(folder, ssh=ssh)
    assert result.returncode != 0 and not result.stdout and error in result.stderr
    assert ("Remote collection failed" in result.stderr) == (ssh != "echo welcome")
    assert not list((tmp_path / "out").iterdir())


@pytest.mark.skipif(os.name != "posix", reason="The setup script needs bash")
def test_sam_setup_uses_the_pinned_checkpoint_and_requires_a_detection(tmp_path):
    prefix, tools = tmp_path / "sam31", tmp_path / "bin"
    # Runs the script's Python snippets with stand-ins for the model and without any download library.
    snippets = tmp_path / "snippets.py"
    snippets.write_text(
        "import os, sys, types\n"
        "from vpvla import resolve\n"
        "for name in ('torch', 'huggingface_hub', 'vpvla.services.sam31'):\n"
        "    sys.modules[name] = types.ModuleType(name)\n"
        "def download(model, file, revision, cache_dir):\n"
        "    folder = cache_dir / f'models--{model.replace(\"/\", \"--\")}' / 'snapshots' / revision\n"
        "    folder.mkdir(parents=True, exist_ok=True)\n"
        "    (folder / file).write_text(os.environ['WEIGHTS'])\n"
        "    return str(folder / file)\n"
        "sys.modules['huggingface_hub'].hf_hub_download = download\n"
        "resolve.SAM_SHA256 = os.environ['PINNED']\n"
        "sys.modules['torch'].cuda = types.SimpleNamespace(is_available=lambda: False)\n"
        "result = {'num_masks': int(os.environ['DETECTIONS'])}\n"
        "model = types.SimpleNamespace(segment=lambda image, prompt: result)\n"
        "def load(checkpoint, device):\n"
        "    print('loaded', open(checkpoint).read())\n"
        "    return model\n"
        "sys.modules['vpvla.services.sam31'].SAM31Model = load\n"
        "del sys.argv[0]\n"  # as after `python -`
        "exec(sys.stdin.read())\n"
    )
    _tool(
        prefix / "bin/python",
        f'[[ "$2 $3" != "vpvla.gpu_guard 1" ]] || exit 1\n[[ "$1" == -m ]] || exec "{sys.executable}" "{snippets}" "$@"',
    )
    _tool(tools / "git", "exit 0")
    env = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "SAM31_ENV_PREFIX": str(prefix)}
    env |= {"HF_HOME": str(tmp_path / "hf"), "WEIGHTS": "pinned", "PINNED": sha256(b"pinned").hexdigest()}
    script = ["bash", REPO / "scripts/build_env_sam31.sh"]
    result = _command(script, tmp_path, env={**env, "DETECTIONS": "1"})
    assert "loaded pinned" in result.stdout and "SMOKE TEST: PASS" in result.stdout
    # A guard that cannot block the other card stops the test before a model loads.
    guarded = _command(script, tmp_path, env={**env, "DETECTIONS": "1", "OFF_LIMITS_GPUS": "1"})
    assert guarded.returncode != 0 and "FAILED: smoke test" in guarded.stdout and "loaded" not in guarded.stdout
    folder, _ = resolve.model_folder(resolve.SAM_MODEL, Machine(hf_home=tmp_path / "hf"), resolve.SAM_REVISION)
    assert str(folder / resolve.SAM_FILE) in result.stdout.splitlines()  # where the launcher looks for it
    result = _command(script, tmp_path, env={**env, "DETECTIONS": "0"})
    assert result.returncode != 0 and "FAILED: smoke test" in result.stdout and "PASS" not in result.stdout
    result = _command(script, tmp_path, env={**env, "DETECTIONS": "1", "WEIGHTS": "other"})
    assert result.returncode != 0 and "FAILED: download" in result.stdout and "loaded" not in result.stdout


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
    run = root / "my runs" / "a.json"  # on the lab, and not in the repository
    run.parent.mkdir()
    shutil.copy(REPO / "configs/sweep_handoff_on.json", run)
    options = ["--set", "name=pre view", "--set", "layouts.episodes=1", "--dry-run"]
    options += ["--set", 'layouts={"kind": "IidLayouts", "seed": 3, "episodes": 2}']
    args = ["bash", str(script), "eval", str(run), *options]
    result = _command(args, root, env=env, check=True)
    assert f"DRY RUN: pre view (EpisodeSelector) -> {root}/runs/pre view" in result.stdout
    assert "pending_episodes=4 " in result.stdout and "servers: policy, sam, vlm" in result.stdout
    wrong = _command([*args, "--set", "controller.stride=2"], root, env=env)
    assert (wrong.returncode, wrong.stdout) == (1, "")
    assert wrong.stderr == "vpvla eval: There is no controller.stride. Did you mean controller.policy.action_stride?\n"
    merged = [*args[:3], "--core", *args[3:]]
    assert _command(merged, root, env=env).returncode != 0
    core = root / "iros27/runtime/core-310/bin/python"
    core.parent.mkdir(parents=True)
    core.write_text(
        "#!/usr/bin/env bash\nset -eu\n"
        '[[ "$SIMPLER_PYTHON" == "$0" && "$STARVLA_PYTHON" == "$0" && "$PYTHONNOUSERSITE" == 1 ]]\n'
        '[[ -z "$CUDA_VISIBLE_DEVICES" ]]\n'
        'exec "$TEST_PYTHON" "$@"\n'
    )
    core.chmod(0o700)
    assert "DRY RUN: pre view" in _command(merged, root, env=env, check=True).stdout
    assert _command(["bash", str(script), "finetune", "--core"], root, env=env).returncode != 0
    preview = ["finetune", "configs/finetune/vla_p.json", "--dry-run", "--set", "ckpt=/none/checkpoints/a.pt"]
    missing = "vpvla finetune: VP-VLA needs files that do not exist: /none/checkpoints/a.pt, /none/config.yaml\n"
    assert _command(["bash", str(script), *preview], root, env=env).stderr == missing
    assert "Usage" in _command(["bash", str(script), "serve", "--dry-run"], root, env=env).stderr
    assert not (root / "gpu0_queue").exists() and not (root / "runs").exists()
    (root / "runs").symlink_to(tmp_path, target_is_directory=True)
    assert _command(args, root, env=env).returncode != 0
    assert not (tmp_path / "pre view").exists()


@pytest.mark.skipif(os.name != "posix", reason="YiLab uses bash and symbolic links")
def test_queue_job_requires_an_identified_clean_checkout(tmp_path):
    root, copy, tools = (tmp_path / name for name in ("personal", "copy", "tools"))
    for folder in (root, copy / "scripts", tools):
        folder.mkdir(parents=True)
    script = shutil.copy(Path(__file__).resolve().parents[1] / "scripts/gpu0.sh", copy / "scripts")
    launched = root / "launched"
    # The Python stand-in records each command, and the GPU looks idle.
    for name, body in (
        (
            "python",
            f'echo "$@" >> "{launched}"\necho "$CUDA_DEVICE_ORDER $CUDA_VISIBLE_DEVICES" >> "{root}/devices"\n'
            f'[[ "$*" != *gpu_guard* || ! -e "{root}/unguarded" ]]\n',
        ),
        (
            "nvidia-smi",
            f'if [[ -e "{root}/edit" ]]; then echo edited > "{copy}/README.md"; fi\n'
            'if [[ "$*" == *memory.used* ]]; then echo 0; fi\n',
        ),
        ("flock", f'echo "$1" >> "{root}/locks"\n'),
        ("realpath", f'exec "{sys.executable}" -c "import os, sys; print(os.path.realpath(sys.argv[-1]))" "$@"\n'),
    ):
        (tools / name).write_text("#!/usr/bin/env bash\n" + body)
        (tools / name).chmod(0o700)
    (copy / "vpvla").mkdir()
    (copy / "vpvla/a.py").touch()
    (copy / "README.md").touch()
    (root / "vpvla-env.sh").write_text(f'export SIMPLER_PYTHON="{tools}/python"\n')
    env = {
        "PATH": f"{tools}:{os.environ['PATH']}",
        "HOME": str(root),
        "VPVLA_ROOT": str(root),
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
    }
    args = ["bash", script, "eval", "configs/a.json", "--set", "name=my demo"]
    result = _command(args, root, env=env)
    assert result.returncode != 0 and "not a git repository" in result.stderr
    assert not launched.exists()

    _command(["git", "init"], copy, env=env, check=True)
    assert "fatal: Needed a single revision" in _command(args, root, env=env).stderr
    assert not launched.exists()
    identity = ["-c", "user.name=Tester", "-c", "user.email=test@example.invalid", "-c", "commit.gpgSign=false"]
    _command(["git", "add", "."], copy, env=env, check=True)
    _command(["git", *identity, "commit", "-m", "v1"], copy, env=env, check=True)
    result = _command(args, root, env=env, check=True)
    assert _command(["git", "rev-parse", "HEAD"], copy, env=env).stdout.strip() in result.stdout
    # The other card is off limits, and a guard that cannot block it stops the job.
    assert launched.read_text().splitlines() == [
        "-m vpvla.gpu_guard 1",
        "-m vpvla eval configs/a.json --set name=my demo",
    ]
    (root / "unguarded").touch()
    assert _command(args, root, env=env).returncode == 1
    assert launched.read_text().splitlines()[2:] == ["-m vpvla.gpu_guard 1"]

    # CUDA must number the GPUs like nvidia-smi, which chose the idle one.
    assert set((root / "devices").read_text().splitlines()) == {"PCI_BUS_ID 0"}

    # File descriptor 8 is the main lock and 9 the paper lock. Any other order can deadlock two queued jobs.
    locks = (root / "locks").read_text().split()
    assert locks == ["8", "9"] * (len(locks) // 2)
    before = launched.read_text()

    # New files count only in the code. A modified checkout is refused before the wait, and again after it.
    (root / "unguarded").unlink()
    (copy / "my_run.json").touch()
    assert _command(args, root, env=env).returncode == 0
    waited, before = (root / "locks").read_text(), launched.read_text()
    for name, undo in (("vpvla/new.py", ["clean", "-fq", "vpvla"]), ("README.md", ["checkout", "README.md"])):
        (copy / name).write_text("edited")
        refused = _command(args, root, env=env)
        assert refused.returncode == 1 and "clean revision" in refused.stderr and name in refused.stderr
        assert (root / "locks").read_text() == waited
        _command(["git", *undo], copy, env=env, check=True)
    (root / "edit").touch()
    refused = _command(args, root, env=env)
    assert refused.returncode == 1 and " M README.md" in refused.stderr and launched.read_text() == before
    assert (root / "locks").read_text() != waited
    (root / "edit").unlink()
    (copy / "README.md").write_text("")

    (root / "gpu0_queue/STOP").touch()
    assert _command(args, root, env=env).returncode == 125
    assert launched.read_text() == before


def test_only_the_queue_script_takes_locks():
    repo = Path(__file__).resolve().parents[1]
    scripts = _command(["git", "ls-files", "*.sh"], repo, check=True).stdout.splitlines()
    assert [name for name in scripts if "flock" in (repo / name).read_text()] == ["scripts/gpu0.sh"]
    source = (repo / "scripts/gpu0.sh").read_text()
    assert 'exec 8>>"$queue/lock"\nexec 9>>"$queue/paper/lock"\nflock 8\nflock 9\n' in source


def test_combined_evaluation_pilot_matches_published_counts():
    import csv
    import json
    from statistics import mean, median

    from vpvla.analysis.compare import compare_arms
    from vpvla.provenance import file_digest
    from vpvla.scenes import suite_tasks

    root = Path(__file__).resolve().parents[1] / "docs/runtime"
    report = json.loads((root / "comparison.json").read_text())
    for name in ("paired.csv", "core-packages.txt"):
        assert file_digest(root / name) == report["sha256"][name]
    with (root / "paired.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 32
    for arm in ("selector", "vla"):
        records = [r for r in rows if r["kind"] == arm]
        result = report[arm]
        assert len(records) == result["n"] == 16
        counts = {}
        for label in ("legacy", "core"):
            counts[label] = {(r["task"], int(r["index"])): int(r[label + "_ok"]) for r in records}
            assert set(counts[label]) == {(t, i) for t in suite_tasks("simpler") for i in range(4)}
            assert sum(counts[label].values()) == result[label]["ok"]
            times = [float(r[label + "_wall_s"]) for r in records]
            assert round(mean(times), 4) == result[label]["mean_s"]
            assert round(median(times), 4) == result[label]["median_s"]
        assert sum(r["legacy_choice"] != r["core_choice"] for r in records) == result["choice_disagreements"]
        assert sum(r["same_language"] == "0" for r in records) == result["language_disagreements"]
        stats = compare_arms(counts["core"], counts["legacy"], unit_mode="index")
        assert result["success_disagreements"] == sum(r["legacy_ok"] != r["core_ok"] for r in records)
        assert result["change_pp"] == stats.diff * 100
        assert result["ci_pp"] == [stats.ci_low * 100, stats.ci_high * 100]


@pytest.mark.skipif(os.name != "posix", reason="YiLab checks file ownership")
def test_offline_model_verification_checks_bytes_and_scopes_symlinks(tmp_path):
    import json

    from vpvla.environment import verify_inputs
    from vpvla.provenance import file_digest

    root = tmp_path / "private"
    root.mkdir()
    target = root / "weights"
    target.write_bytes(b"orig")
    link = root / "model"
    link.symlink_to(target)
    manifest = root / "inventory.json"
    spec = {"bytes": 4, "sha256": file_digest(target)}
    manifest.write_text(json.dumps({"model": spec}))
    verify_inputs(root, manifest)
    target.write_bytes(b"edit")
    with pytest.raises(ValueError, match="changed"):
        verify_inputs(root, manifest)
    other = tmp_path / "outside"
    other.write_bytes(b"orig")
    link.unlink()
    link.symlink_to(other)
    with pytest.raises(ValueError, match="outside the account"):
        verify_inputs(root, manifest)
    manifest.write_text(json.dumps({"../outside": spec}))
    with pytest.raises(ValueError, match="relative"):
        verify_inputs(root, manifest)
    assert other.read_bytes() == b"orig"


def test_the_lab_inventories_name_what_the_launcher_uses() -> None:
    import json

    from vpvla.environment import PACKAGES, ROLES

    inputs = json.loads((REPO / "docs/yilab-inputs.json").read_text())
    sam = f"hf/hub/models--facebook--sam3.1/snapshots/{resolve.SAM_REVISION}/{resolve.SAM_FILE}"
    assert inputs[sam]["sha256"] == resolve.SAM_SHA256
    assert f"{resolve.VLM_MODEL}/config.json" in inputs
    stack = json.loads((REPO / "docs/yilab-stack.json").read_text())
    assert stack.keys() == set(ROLES)
    # run.json still records every package that the inventory of the lab has.
    interpreter = {"python", "implementation", "architecture", "system"}
    assert set().union(*stack.values()) - interpreter <= set(PACKAGES)
    vlapl = resolve.read_spec(REPO / "configs/t5_vla.json").policy.ckpt
    assert vlapl.relative_to("/data2/noah").as_posix() in inputs


def test_a_snapshot_of_a_new_run_can_be_summarized_and_compared(tmp_path, fetch, capsys) -> None:
    for name, success in (("new", True), ("base", False)):
        run = write_run(
            tmp_path / "lab/runs" / name,
            make_manifest(make_spec(name=name), {"sam": "1"}),
            [make_trial(SPOON_TASK, i, 16, success=success) for i in range(8)],
        )
        (run / "logs/attempt_001").mkdir(parents=True)
        shutil.copy(run / "run.json", run / "logs/attempt_001")
    snapshot = Path(fetch("runs/new", "runs/base").stdout.strip())
    assert verify(snapshot) == snapshot.name
    main(["summarize", str(snapshot / "runs/new")])
    assert "Run: new (Planner) \u2014 8/8 (100.0%)" in capsys.readouterr().out
    main(["compare", str(snapshot / "runs/new"), str(snapshot / "runs/base")])
    assert "[SIGNIFICANT]" in capsys.readouterr().out


def test_an_inventory_of_packages_matches_itself(tmp_path) -> None:
    pythons = {f"{role}_PYTHON": sys.executable for role in ("SIMPLER", "STARVLA", "SAM31", "VLM", "MIMIC")}
    command = [sys.executable, "-m", "vpvla.environment"]
    found = _command(command, REPO, env={**os.environ, **pythons}, check=True).stdout
    (tmp_path / "stack.json").write_text(found)
    command += ["--check", tmp_path / "stack.json"]
    assert "Matched" in _command(command, REPO, env={**os.environ, **pythons}, check=True).stdout
    changed = _command(command, REPO, env={**os.environ, **pythons, "VLM_PYTHON": "/nowhere"})
    assert changed.returncode == 1 and "vlm.numpy" in changed.stderr and "sam31" not in changed.stderr
