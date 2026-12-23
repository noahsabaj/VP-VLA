"""Start, stop and interrupt real child processes through the evaluation and live runners."""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from vpvla.config import REPO_ROOT, EvalConfig, LayoutConfig, MachineConfig, PlannerConfig
from vpvla.provenance import run_lock
from vpvla.runner import orchestrator, servers
from vpvla.runner.live_runs import launch_live, live_run
from vpvla.schema import load_episodes, read_manifest

# Stands in for every configured interpreter: a model server listens on its socket, a worker writes its episodes.
STUB = """#!{python} -S
import json, os, pathlib, socket, sys, time
args = sys.argv[1:]
if "-c" in args:  # package inventory
    print("{{}}")
    sys.exit()
module = args[args.index("-m") + 1]
state = pathlib.Path(os.environ["STUB_STATE"])
part = state / f"{{os.getpid()}}.part"
part.write_text(json.dumps({{"pid": os.getpid(), "module": module, "args": args, "env": dict(os.environ)}}))
part.rename(part.with_suffix(".json"))
print("started", module, flush=True)
if os.environ.get("STUB_FAIL") and os.environ["STUB_FAIL"] in " ".join(args):
    sys.exit(3)
if "--unix-socket" in args:
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(args[args.index("--unix-socket") + 1])
    listener.listen()
    time.sleep(60)
if os.environ.get("STUB_SLEEP"):
    time.sleep(60)
if "--job" in args:
    job = json.loads(pathlib.Path(args[args.index("--job") + 1]).read_text())
    with open(job["run_dir"] + "/episodes.jsonl", "a") as out:
        for task, i in job["items"]:
            out.write(json.dumps({{"episode_key": f"{{task}}/e22/{{i}}", "task": task, "episode_id": i, "steps": 1,
                "layout_seed": 22, "layout_per_episode": True, "instruction": "move", "success": True}}) + "\\n")
"""


def executable(path: Path, text: str) -> str:
    path.write_text(text)
    path.chmod(0o755)
    return str(path)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(condition, seconds: float = 15.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A machine whose interpreters are the stub. `started()` lists its processes, and none outlives the test."""
    state = tmp_path / "state"
    state.mkdir()
    simulator = tmp_path / "sim"
    simulator.mkdir()
    python = executable(tmp_path / "python", STUB.format(python=sys.executable))
    monkeypatch.setenv("STUB_STATE", str(state))
    monkeypatch.setattr(orchestrator, "WORKER_STAGGER_SECONDS", 0)
    for name in servers.WORKER_THREADS:
        monkeypatch.delenv(name, raising=False)
    socket_dirs = []
    make_socket_dir = servers.make_socket_dir

    def recorded(prefix):
        socket_dirs.append(make_socket_dir(prefix))
        return socket_dirs[-1]

    monkeypatch.setattr(servers, "make_socket_dir", recorded)
    monkeypatch.setattr("vpvla.runner.live_runs.make_socket_dir", recorded)

    def started() -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted(state.glob("*.json"))]

    def assert_clean() -> None:
        assert not [p["module"] for p in started() if alive(p["pid"])]
        assert not [d for d in socket_dirs if d.exists()]

    machine = MachineConfig(
        simpler_python=python,
        sam31_python=python,
        vlm_python=python,
        starvla_python=python,
        simplerenv_path=str(simulator),
        runs_dir=str(tmp_path / "runs"),
    )
    yield SimpleNamespace(machine=machine, started=started, assert_clean=assert_clean, socket_dirs=socket_dirs)
    for process in started():
        if alive(process["pid"]):
            os.kill(process["pid"], signal.SIGKILL)
        if "--unix-socket" in process["args"]:  # an orchestrator that was killed leaves its socket folder
            shutil.rmtree(socket_folder(process), ignore_errors=True)


def socket_folder(process: dict) -> Path:
    return Path(process["args"][process["args"].index("--unix-socket") + 1]).parent


def planner_eval(**kwargs) -> EvalConfig:
    return EvalConfig(name="demo", layouts=LayoutConfig.parse("iid22", episodes=1), workers=2, **kwargs)


def check_env(processes: list[dict], machine: MachineConfig, *, gpu: int) -> None:
    for process in processes:
        env = process["env"]
        assert (env["CUDA_DEVICE_ORDER"], env["CUDA_VISIBLE_DEVICES"]) == ("PCI_BUS_ID", str(gpu))
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(REPO_ROOT)
        assert env["SIMPLERENV_PATH"] == machine.simplerenv_path
        limits = {k: env[k] for k in servers.WORKER_THREADS if k in env}
        assert limits == (servers.WORKER_THREADS if "worker" in process["module"] else {})


def test_eval_runs_servers_and_workers_then_stops_them(host) -> None:
    run_dir = orchestrator.run_eval(planner_eval(gpu=1), host.machine)
    assert len(load_episodes(run_dir)) == 4
    host.assert_clean()
    assert len(host.socket_dirs) == 1
    processes = host.started()
    assert sorted(p["module"] for p in processes) == ["vpvla.runner.worker"] * 2 + ["vpvla.services.sam31"]
    check_env(processes, host.machine, gpu=1)


def test_worker_threads_keep_explicit_settings(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    env = servers.child_env(MachineConfig(), worker=True)
    assert (env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"]) == ("7", "2")


def test_failed_worker_lets_siblings_finish_and_resume_keeps_its_log(host, monkeypatch) -> None:
    monkeypatch.setenv("STUB_FAIL", "worker_0.json")
    with pytest.raises(RuntimeError, match=r"worker_0 \(exit 3\); see .*attempt_001"):
        orchestrator.run_eval(planner_eval(), host.machine)
    host.assert_clean()
    logs = host.machine.run_dir("demo") / "logs"
    first_log = (logs / "attempt_001/worker_0.log").read_text()
    first_job = (logs / "attempt_001/jobs/worker_0.json").read_text()
    assert "started vpvla.runner.worker" in first_log
    assert len(load_episodes(logs.parent)) == 2

    monkeypatch.delenv("STUB_FAIL")
    orchestrator.run_eval(planner_eval(resume=True), host.machine)
    assert len(load_episodes(logs.parent)) == 4
    assert (logs / "attempt_001/worker_0.log").read_text() == first_log
    assert (logs / "attempt_001/jobs/worker_0.json").read_text() == first_job
    assert (logs / "attempt_002/planner_sam31.log").is_file()


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_interrupted_startup_leaves_nothing_behind(host, tmp_path, monkeypatch, error) -> None:
    def interrupted(*_args, **_kwargs):
        wait_until(lambda: len(host.started()) == 2)
        assert all(alive(p["pid"]) for p in host.started())
        raise error

    monkeypatch.setattr(servers, "wait_port", interrupted)
    cfg = planner_eval(planner=PlannerConfig(task_source="vlm"))
    with pytest.raises(error), servers.model_servers(cfg, host.machine, tmp_path):
        pytest.fail("servers were not ready")
    assert len(host.started()) == 2
    host.assert_clean()


def test_server_that_dies_early_stops_the_others(host, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("STUB_FAIL", "services.vlm")
    cfg = planner_eval(planner=PlannerConfig(task_source="vlm"))
    with pytest.raises(RuntimeError, match="exited early with code 3"):
        with servers.model_servers(cfg, host.machine, tmp_path):
            pytest.fail("servers were not ready")
    assert len(host.started()) == 2
    host.assert_clean()


@pytest.mark.parametrize("broken", ["nvidia-smi", "nvidia-cuda-mps-control", None])
def test_mps_failure_and_shutdown(host, tmp_path, monkeypatch, caplog, broken) -> None:
    tools = tmp_path / "bin"
    tools.mkdir()
    calls = tmp_path / "calls"
    if broken != "nvidia-smi":
        executable(tools / "nvidia-smi", "#!/bin/sh\necho GPU-uuid\n")
    executable(
        tools / "nvidia-cuda-mps-control",
        f'#!/bin/sh\n[ "$1" = -d ] || read -r line\n'
        f'echo "$1$line $CUDA_VISIBLE_DEVICES $CUDA_MPS_PIPE_DIRECTORY" >> {calls}\nexit {int(broken is not None)}\n',
    )
    monkeypatch.setenv("PATH", f"{tools}:/bin:/usr/bin" if broken != "nvidia-smi" else str(tools))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cfg = planner_eval(mps=True, gpu=3)
    if broken:
        with caplog.at_level(logging.WARNING), pytest.raises((FileNotFoundError, subprocess.CalledProcessError)):
            with servers.model_servers(cfg, host.machine, tmp_path):
                pytest.fail("MPS was not ready")
        assert not host.started()
        assert ("may still be running" in caplog.text) == (broken == "nvidia-cuda-mps-control")
    else:
        with servers.model_servers(cfg, host.machine, tmp_path):
            (server,) = host.started()
            pipe = server["env"]["CUDA_MPS_PIPE_DIRECTORY"]
            assert server["env"]["CUDA_VISIBLE_DEVICES"] == "0" and Path(pipe).is_dir()
        assert calls.read_text().splitlines() == [f"-d GPU-uuid {pipe}", f"quit 3 {pipe}"]
        assert "may still be running" not in caplog.text
    assert len(host.socket_dirs) == 1 and not list(tmp_path.glob("vpvla_mps_*"))
    host.assert_clean()


RUN_EVAL = """
import json, signal, sys
signal.signal(signal.SIGHUP, signal.SIG_DFL)  # pytest may run under nohup
from vpvla.config import EvalConfig, MachineConfig
from vpvla.runner import orchestrator
orchestrator.WORKER_STAGGER_SECONDS = 0
cfg, machine = json.loads(sys.argv[1])
orchestrator.run_eval(EvalConfig.from_dict(cfg), MachineConfig(**machine))
"""


@pytest.fixture
def running_eval(host, monkeypatch):
    """An orchestrator in its own process, whose two workers are running."""
    monkeypatch.setenv("STUB_SLEEP", "1")
    payload = json.dumps([planner_eval().to_dict(), asdict(host.machine)])
    proc = subprocess.Popen([sys.executable, "-c", RUN_EVAL, payload], cwd=REPO_ROOT)

    def workers():
        return [p["pid"] for p in host.started() if p["module"] == "vpvla.runner.worker"]

    wait_until(lambda: len(workers()) == 2)
    yield proc, workers()
    if proc.poll() is None:
        proc.kill()
    proc.wait()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_terminated_orchestrator_stops_its_children(host, running_eval, number) -> None:
    proc, _workers = running_eval
    proc.send_signal(number)
    assert proc.wait(timeout=15) == 128 + number
    host.assert_clean()
    for process in host.started():
        if "--unix-socket" in process["args"]:
            assert not socket_folder(process).exists()


def test_surviving_workers_block_a_resume(host, running_eval) -> None:
    proc, workers = running_eval
    proc.kill()
    proc.wait()
    assert all(map(alive, workers))
    with pytest.raises(RuntimeError, match="Another process"):
        orchestrator.run_eval(planner_eval(resume=True), host.machine)
    # An orphaned model server must not keep the run locked, so only the workers are stopped here.
    for pid in workers:
        os.kill(pid, signal.SIGKILL)
    wait_until(lambda: not any(map(alive, workers)))
    with run_lock(host.machine.run_dir("demo")):
        pass
    for process in host.started():
        if "--unix-socket" in process["args"]:
            assert alive(process["pid"])


def test_signal_handlers_are_restored_and_ignored_signals_stay_ignored() -> None:
    before = signal.getsignal(signal.SIGTERM)
    hangup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with pytest.raises(SystemExit) as stopped, servers.exit_on_signals():
            os.kill(os.getpid(), signal.SIGHUP)
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(1)
            finally:
                os.kill(os.getpid(), signal.SIGTERM)  # a second signal must not interrupt cleanup
        assert stopped.value.code == 128 + signal.SIGTERM
        assert signal.getsignal(signal.SIGTERM) is before
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, hangup)


def test_wait_port_rejects_a_foreign_listener() -> None:
    import socket

    own = subprocess.Popen(["false"])
    own.wait()
    with socket.socket() as foreign:
        foreign.bind(("127.0.0.1", 0))
        foreign.listen()
        port = foreign.getsockname()[1]
        servers.wait_port(port)
        with pytest.raises(RuntimeError, match="exited early with code 1"):
            servers.wait_port(port, proc=own)


def test_server_that_lost_its_port_is_noticed_once_all_are_open(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(servers, "wait_port", lambda port, proc, unix_socket: proc.wait())
    spec = servers.ServerSpec("policy", 1, ["false"], tmp_path / "policy.log")
    with pytest.raises(RuntimeError, match="Server policy exited with code 1"):
        with servers.running_servers([spec], MachineConfig(), dict(os.environ)):
            pytest.fail("a foreign listener was accepted")


def test_process_that_survives_sigkill_does_not_stop_the_cleanup() -> None:
    calls = []

    def process(pid, *, stuck):
        def wait(timeout):
            calls.append((pid, "wait"))
            if stuck:
                raise subprocess.TimeoutExpired("server", timeout)

        return SimpleNamespace(
            pid=pid, poll=lambda: None, wait=wait, terminate=lambda: None, kill=lambda: calls.append((pid, "kill"))
        )

    servers.stop_processes([process(1, stuck=True), process(2, stuck=False)])
    assert calls == [(1, "wait"), (1, "kill"), (1, "wait"), (2, "wait")]


def test_gpu_guard_check_works_from_any_folder(host, monkeypatch, tmp_path) -> None:
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(orchestrator.subprocess, "run", run)
    host.machine.off_limits_gpus = [1, 2]
    orchestrator._verify_gpu_guard(host.machine)
    ((cmd, kwargs),) = calls
    assert cmd == [host.machine.simpler_python, "-m", "vpvla.runner.gpu_guard", "true"]
    assert kwargs["cwd"] == kwargs["env"]["PYTHONPATH"] == str(REPO_ROOT)
    assert kwargs["env"]["OFF_LIMITS_GPUS"] == "1,2"


@pytest.mark.parametrize("fail", [None, "services.vlm", "demo.worker"])
def test_live_launcher(host, tmp_path, monkeypatch, fail) -> None:
    if fail:
        monkeypatch.setenv("STUB_FAIL", fail)
    cfg = SimpleNamespace(gpu=1, to_dict=lambda: {"name": "live"})
    machine = host.machine

    def learner(port, sock):
        return [machine.starvla_python, "-m", "demo.learner", "--port", str(port), "--unix-socket", sock]

    def launch():
        launch_live(cfg, machine, tmp_path, learner, "demo.worker", need_sam=True, need_vlm=True)

    if fail:
        with pytest.raises(RuntimeError, match="exited"):
            launch()
    else:
        launch()
    host.assert_clean()
    check_env(host.started(), machine, gpu=1)
    log_dir = tmp_path / "logs/attempt_001"
    job = json.loads((log_dir / "worker_job.json").read_text())
    assert job["config"] == {"name": "live"} and job["machine"] == asdict(machine) and job["run_dir"] == str(tmp_path)
    ends = job["endpoints"]
    assert set(ends) == {"host"} | {f"{r}_{k}" for r in ("learner", "sam", "vlm") for k in ("port", "socket")}
    commands = {p["module"]: p["args"] for p in host.started()}
    assert ("demo.worker" in commands) == (fail != "services.vlm")
    for role, module, flags in (
        ("learner", "demo.learner", []),
        ("sam", "vpvla.services.sam31", ["--tf32"]),
        ("vlm", "vpvla.services.vlm", ["--attn", "sdpa", "--tf32"]),
    ):
        port, sock = str(ends[f"{role}_port"]), ends[f"{role}_socket"]
        assert commands[module] == ["-m", module, "--port", port, "--unix-socket", sock, *flags]


def test_live_run_records_its_inputs_and_rejects_ignored_offline_options(tmp_path, monkeypatch) -> None:
    from experiments.ark_memory.run_ark_live import ArkLiveRunConfig

    monkeypatch.chdir(tmp_path)  # a relative selector starts at the repository, as it does in the worker
    cfg = ArkLiveRunConfig(
        name="a", out_root=str(tmp_path), backbone="dinov2", target_source="sim", selector_path="pyproject.toml"
    )
    before = signal.getsignal(signal.SIGTERM)
    with live_run(cfg, MachineConfig(), "ark_memory") as root:
        assert signal.getsignal(signal.SIGTERM) is not before
    inputs = read_manifest(root).provenance["inputs"]
    assert inputs.pop("selector")["path"] == str(REPO_ROOT / "pyproject.toml")
    assert inputs == {"vision": {"model_id": "facebook/dinov2-base", "sha256": None}}
    for option in (
        {"handback_mode": "after_lift"},
        {"trigger_mode": "curriculum_random"},
        {"selector_path": "pyproject.toml"},
    ):
        offline = ArkLiveRunConfig(name="b", out_root=str(tmp_path), update_mode="offline", **option)
        with pytest.raises(ValueError, match="Offline"), live_run(offline, MachineConfig(), "ark_memory"):
            pytest.fail("ignored option accepted")
