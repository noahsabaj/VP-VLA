"""Start, stop, lose and kill the real processes of an evaluation. Only the interpreters and the GPU tools are fake."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import make_spec, write_checkpoint

from vpvla import resolve
from vpvla.codec import encode
from vpvla.machine import Machine
from vpvla.processes import Processes
from vpvla.provenance import run_lock
from vpvla.runner import orchestrator, servers
from vpvla.scenes import suite_tasks
from vpvla.schema import load_episodes, read_manifest
from vpvla.spec import EvalSpec, IidLayouts, Parallel, Planner, VpVla
from vpvla.store import REPO_ROOT

# Stands in for every configured interpreter: a model server names its socket, a worker writes its episodes.
# $STUB_<WHAT> holds a part of the arguments of the processes that shall do <WHAT>.
STUB = """#!{python} -S
import json, os, pathlib, sys, threading, time
args = sys.argv[1:]
if "-c" in args:  # package inventory
    print('{{"python": "3"}}')
    sys.exit()
module, state = args[args.index("-m") + 1], pathlib.Path(os.environ["STUB_STATE"])
def shall(what):
    return os.environ.get("STUB_" + what, "nobody") in " ".join(args)
def stop_slowly():
    os.read(0, 1)
    (state / "stopping").touch()
    time.sleep(1)
    os._exit(1)
if shall("STOP_SLOWLY"):
    threading.Thread(target=stop_slowly, daemon=True).start()
elif not shall("OUTLIVE"):
    from vpvla.processes import exit_with_launcher
    exit_with_launcher()
part = state / f"{{os.getpid()}}.part"
part.write_text(json.dumps({{"pid": os.getpid(), "module": module, "args": args, "env": dict(os.environ)}}))
part.rename(part.with_suffix(".json"))
print("started", module, flush=True)
if shall("FAIL"):
    sys.exit(3)
if shall("HANG"):
    time.sleep(60)
if "--socket" in args:
    pathlib.Path(args[args.index("--socket") + 1]).touch()
    time.sleep(1 if shall("CRASH") else 60)
    sys.exit(4)
with open(args[args.index("--out") + 1] + "/episodes.jsonl", "a") as out:
    for task, i in json.loads(pathlib.Path(args[args.index("--items") + 1]).read_text()):
        out.write(json.dumps({{"episode_key": f"{{task}}/e22/{{i}}", "task": task, "episode_id": i, "steps": 1,
            "layout_seed": 22, "layout_per_episode": True, "instruction": "move", "success": True}}) + "\\n")
"""
# Like the real tool: `-d` returns when a daemon in a session of its own runs, and `quit` ends the one that uses the
# same folder.
MPS_CONTROL = """#!/bin/sh
pid="$CUDA_MPS_PIPE_DIRECTORY/nvidia-cuda-mps-control.pid"
if [ "$1" = -d ]; then
  echo "start $CUDA_VISIBLE_DEVICES $CUDA_MPS_PIPE_DIRECTORY" >> "$MPS_CALLS"
  sleep "${{MPS_DELAY:-0}}"
  {python} -S -c '
import os, sys, time
if os.fork():
    os._exit(0)
os.setsid()
with open(sys.argv[1], "w") as out:
    out.write(str(os.getpid()))
os.closerange(0, 3)
time.sleep(60)' "$pid"
  while [ ! -s "$pid" ]; do sleep 0.01; done
  cat "$pid" >> "$MPS_CALLS.pids"; echo >> "$MPS_CALLS.pids"
else
  read -r word
  echo "$word $CUDA_VISIBLE_DEVICES $CUDA_MPS_PIPE_DIRECTORY" >> "$MPS_CALLS"
  [ -z "$MPS_STUCK" ] || exec sleep 30
  kill "$(cat "$pid")"
fi
"""
# Stands in for this interpreter, which starts the guard of each child.
GUARD = """#!/bin/sh
[ "$1 $2" = "-m vpvla.gpu_guard" ] || exit 9
echo "$3 $4" >> "$STUB_STATE/guarded"
export GUARDED="$3"
shift 3
exec "$@"
"""


def executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o755)
    return path


def alive(pid: int) -> bool:
    """Whether a process runs. One that has ended and waits for its parent does not."""
    status = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(status) and not status.startswith("Z")


def wait_until(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A machine whose interpreters are the stub, and what its evaluations have started and left."""
    state, tools = tmp_path / "state", tmp_path / "bin"
    for folder in (state, tools, tmp_path / "sim", tmp_path / "vlm"):
        folder.mkdir()
    (tmp_path / "vlm/config.json").touch()
    (tmp_path / "detector.pt").touch()
    python = executable(tmp_path / "python", STUB.format(python=sys.executable))
    executable(tools / "nvidia-smi", "#!/bin/sh\necho GPU-uuid\n")
    executable(tools / "nvidia-cuda-mps-control", MPS_CONTROL.format(python=sys.executable))
    temporary = Path(tempfile.mkdtemp(prefix="vpvla_p_", dir="/tmp"))
    monkeypatch.setenv("STUB_STATE", str(state))
    monkeypatch.setenv("MPS_CALLS", str(tmp_path / "mps"))
    monkeypatch.setenv("PATH", f"{tools}:/bin:/usr/bin")
    monkeypatch.setenv("TMPDIR", str(temporary))
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    monkeypatch.setattr(orchestrator, "WORKER_STAGGER_SECONDS", 0)
    monkeypatch.setattr(resolve, "VLM_MODEL", str(tmp_path / "vlm"))
    for name in servers.WORKER_THREADS:
        monkeypatch.delenv(name, raising=False)

    def started(module: str = "") -> list[dict]:
        return [p for file in sorted(state.glob("*.json")) if module in (p := json.loads(file.read_text()))["module"]]

    def running() -> list[str]:
        """Servers, workers and the keeper, by the folders that their arguments name, and the MPS daemons."""
        listed = subprocess.check_output(["ps", "-Awwo", "stat=,args="], text=True).splitlines()
        marks = (f"{tmp_path}/python", f"{temporary}/")
        found = [line for line in listed if any(mark in line for mark in marks) and not line.startswith("Z")]
        return found + [f"MPS daemon {pid}" for pid in daemons() if alive(pid)]

    def daemons() -> list[int]:
        pids = tmp_path / "mps.pids"
        return [int(pid) for pid in pids.read_text().split()] if pids.exists() else []

    def assert_clean() -> None:
        assert (running(), list(temporary.iterdir())) == ([], [])

    machine = Machine(
        simpler_python=python,
        sam31_python=python,
        vlm_python=python,
        starvla_python=python,
        simplerenv_path=tmp_path / "sim",
        sam31_checkpoint=tmp_path / "detector.pt",
        runs_dir=tmp_path / "runs",
    )

    def evaluation(controller: str = "planner", plan: str = "rule") -> EvalSpec:
        """Four episodes for two workers. The planner needs `sam`, and VP-VLA `policy`, `sam`, `vlm` and MPS."""
        chosen = Planner(plan=plan) if controller == "planner" else VpVla(ckpt=checkpoint)
        trials = {"tasks": suite_tasks("simpler"), "layouts": IidLayouts(seed=22, episodes=1)}
        return make_spec(chosen, name="demo", **trials, execution=Parallel(workers=2))

    checkpoint = write_checkpoint(tmp_path / "policy")
    yield SimpleNamespace(
        machine=machine,
        evaluation=evaluation,
        run_dir=machine.run_dir("demo"),
        started=started,
        running=running,
        temporary=temporary,
        assert_clean=assert_clean,
        mps_calls=lambda: (tmp_path / "mps").read_text().splitlines(),
    )
    for pid in [p["pid"] for p in started()] + daemons():
        if alive(pid):
            os.kill(pid, signal.SIGKILL)
    shutil.rmtree(temporary, ignore_errors=True)


def test_eval_runs_servers_and_workers_then_stops_them(host) -> None:
    assert orchestrator.run_eval(host.evaluation(), host.machine, gpu=1) == host.run_dir
    assert len(load_episodes(host.run_dir)) == 4
    host.assert_clean()
    assert sorted(p["module"] for p in host.started()) == ["vpvla.runner.worker"] * 2 + ["vpvla.services.sam31"]
    attempt = host.run_dir / "logs/attempt_001"
    assert (attempt / "run.json").read_text() == (host.run_dir / "run.json").read_text()
    for process in host.started():
        env, (_, _, *args) = process["env"], process["args"]
        assert (env["CUDA_DEVICE_ORDER"], env["CUDA_VISIBLE_DEVICES"]) == ("PCI_BUS_ID", "1")
        assert env["PYTHONPATH"].split(os.pathsep)[0] == str(REPO_ROOT)
        assert args[:2] == ["--run", str(attempt / "run.json")]
        limits = {k: env[k] for k in servers.WORKER_THREADS if k in env}
        if "worker" in process["module"]:
            assert args[2::2] == ["--sockets", "--items", "--out"] and args[-1] == str(host.run_dir)
            assert limits == servers.WORKER_THREADS and env["DISPLAY"] == ""
        else:
            assert args[2::2] == ["--socket"] and Path(args[-1]).name == "sam.sock"
            assert limits == {} and env["HF_HUB_OFFLINE"] == "1"


def test_each_launch_records_what_its_processes_read(host) -> None:
    orchestrator.run_eval(host.evaluation(), host.machine, episode_range=(0, 1))
    first = (host.run_dir / "run.json").read_bytes()
    spec = host.evaluation()
    more = replace(spec, layouts=IidLayouts(seed=22, episodes=2))
    with pytest.raises(ValueError, match=r"Cannot resume with changes: layouts\.episodes 1 -> 2\."):
        orchestrator.run_eval(more, host.machine, resume=True)
    (host.run_dir / "episodes.jsonl").write_text("")  # as if all of its workers had failed
    orchestrator.run_eval(replace(spec, execution=Parallel(workers=1)), host.machine, gpu=2, resume=True)
    assert (host.run_dir / "run.json").read_bytes() == first
    second = read_manifest(host.run_dir / "logs/attempt_002")
    assert (second.gpu, second.spec.execution.workers) == (2, 1)
    assert {p["env"]["CUDA_VISIBLE_DEVICES"] for p in host.started() if "attempt_002" in " ".join(p["args"])} == {"2"}


def test_worker_threads_keep_explicit_settings(monkeypatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    env = servers.child_env(0, worker=True)
    assert (env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"]) == ("7", "2")
    # Four workers share the processors of the host, and the queue script sets the same limits.
    assert servers.WORKER_THREADS == {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}
    script = (REPO_ROOT / "scripts/gpu0.sh").read_text()
    for name, limit in servers.WORKER_THREADS.items():
        assert re.search(rf"\b{name}=(\"\$\{{{name}:-)?{limit}\b", script), name


def test_failed_worker_lets_siblings_finish_and_resume_keeps_its_log(host, monkeypatch) -> None:
    monkeypatch.setenv("STUB_FAIL", "worker_0.json")
    monkeypatch.setattr("vpvla.processes.BLAME_SECONDS", 0.1)
    with pytest.raises(RuntimeError, match=r"^worker_0 exited with code 3, see .*attempt_001/worker_0\.log$"):
        orchestrator.run_eval(host.evaluation(), host.machine)
    host.assert_clean()
    logs = host.run_dir / "logs"
    first = {path.name: path.read_text() for path in (logs / "attempt_001").iterdir()}
    assert "started vpvla.runner.worker" in first["worker_0.log"]
    assert len(load_episodes(host.run_dir)) == 2

    monkeypatch.delenv("STUB_FAIL")
    orchestrator.run_eval(host.evaluation(), host.machine, resume=True)
    assert len(load_episodes(host.run_dir)) == 4
    assert {path.name: path.read_text() for path in (logs / "attempt_001").iterdir()} == first
    assert (logs / "attempt_002/sam.log").is_file()


def test_a_server_that_fails_to_load_stops_the_others_and_leaves_no_run(host, monkeypatch) -> None:
    cfg = host.evaluation(plan="vlm")
    monkeypatch.setenv("STUB_FAIL", "services.vlm")
    monkeypatch.setenv("STUB_HANG", "services.sam31")
    with pytest.raises(RuntimeError, match=r"^vlm exited with code 3, see .*attempt_001/vlm\.log$"):
        orchestrator.run_eval(cfg, host.machine)
    assert not host.started("worker")
    host.assert_clean()
    assert not (host.run_dir / "run.json").exists()
    attempted = read_manifest(host.run_dir / "logs/attempt_001")

    monkeypatch.delenv("STUB_FAIL")
    monkeypatch.delenv("STUB_HANG")
    orchestrator.run_eval(cfg, host.machine)  # without --resume
    recorded = read_manifest(host.run_dir)
    assert recorded == read_manifest(host.run_dir / "logs/attempt_002")
    assert recorded == replace(attempted, created=recorded.created)


def test_run_json_appears_when_the_servers_are_ready_and_before_a_worker_starts(host, monkeypatch) -> None:
    start, seen = Processes.start, []

    def spy(self, name, *args, **kwargs):
        seen.append((name, (host.run_dir / "run.json").exists()))
        start(self, name, *args, **kwargs)

    monkeypatch.setattr(Processes, "start", spy)
    orchestrator.run_eval(host.evaluation(), host.machine)
    assert seen == [("keeper", False), ("sam", False), ("worker_0", True), ("worker_1", True)]


@pytest.mark.parametrize("workers", ["HANG", "FAIL"])
def test_server_lost_during_the_run_is_named_and_stops_the_workers(host, monkeypatch, workers) -> None:
    monkeypatch.setenv(f"STUB_{workers}", "runner.worker")
    monkeypatch.setenv("STUB_CRASH", "sam31")
    with pytest.raises(RuntimeError, match=r"^sam exited with code 4, see .*sam\.log$"):
        orchestrator.run_eval(host.evaluation(), host.machine)
    assert len(host.started()) == 3
    host.assert_clean()


def test_servers_of_vpvla_share_a_private_mps_daemon(host, tmp_path, monkeypatch) -> None:
    """Another job of the same user has a daemon in the folder that the launcher inherits."""
    other = tmp_path / "other"
    other.mkdir()
    control = shutil.which("nvidia-cuda-mps-control")
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(other), "MPS_CALLS": str(tmp_path / "other_calls")}
    subprocess.run([control, "-d"], env=env, check=True)
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(other))
    try:
        orchestrator.run_eval(host.evaluation("vla"), host.machine, gpu=3)
        host.assert_clean()
        (pipe,) = {p["env"]["CUDA_MPS_PIPE_DIRECTORY"] for p in host.started("services")}
        assert Path(pipe).is_relative_to(host.temporary)
        assert {p["env"]["CUDA_VISIBLE_DEVICES"] for p in host.started("services")} == {"0"}
        assert {p["env"]["CUDA_VISIBLE_DEVICES"] for p in host.started("worker")} == {"3"}
        assert host.mps_calls() == [f"start GPU-uuid {pipe}", f"quit 3 {pipe}"]
        assert alive(int((other / "nvidia-cuda-mps-control.pid").read_text()))
    finally:
        subprocess.run([control], env=env, input="quit\n", text=True, check=True)


def test_keeper_that_is_told_to_end_still_stops_its_daemon(host, tmp_path) -> None:
    (tmp_path / "logs").mkdir()
    with Processes() as children:
        run = resolve.make_manifest(host.evaluation("vla"), host.machine, 0)
        servers.start_servers(children, run, host.machine, tmp_path / "logs")
        os.killpg(children._children["keeper"][0].pid, signal.SIGTERM)
    assert [line.split()[0] for line in host.mps_calls()] == ["start", "quit"]
    host.assert_clean()


def test_a_daemon_that_does_not_quit_is_killed(host, tmp_path, monkeypatch) -> None:
    """Otherwise it stays on the GPU, and the queue waits for it for ever."""
    monkeypatch.setenv("MPS_STUCK", "1")
    (tmp_path / "logs").mkdir()
    with Processes() as children:
        run = resolve.make_manifest(host.evaluation("vla"), host.machine, 0)
        servers.start_servers(children, run, host.machine, tmp_path / "logs")
    host.assert_clean()
    assert "did not quit and is killed" in (tmp_path / "logs/keeper.log").read_text()


def test_resume_repeats_an_episode_whose_record_was_cut(host, capsys) -> None:
    run = orchestrator.run_eval(host.evaluation(), host.machine)
    path = run / "episodes.jsonl"
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(ValueError, match=r"episodes\.jsonl:4 is not a complete record"):
        load_episodes(run)
    orchestrator.run_eval(host.evaluation(), host.machine, resume=True)
    assert "Dropped an incomplete record" in capsys.readouterr().out
    assert len(load_episodes(run)) == 4


def test_keeper_leaves_a_folder_alone_that_it_did_not_make(tmp_path) -> None:
    (tmp_path / "file").touch()
    keeper = subprocess.run(["sh", "-c", servers.KEEPER, "keeper", tmp_path, ""], stdin=subprocess.DEVNULL)
    assert keeper.returncode and (tmp_path / "file").exists()


@pytest.mark.parametrize("broken", ["nvidia-smi", "nvidia-cuda-mps-control"])
def test_nothing_starts_without_the_gpu_tools(host, tmp_path, broken) -> None:
    executable(tmp_path / "bin" / broken, "#!/bin/sh\necho no driver >&2\nexit 1\n")
    with pytest.raises((RuntimeError, subprocess.CalledProcessError), match=r"keeper exited with code 1|nvidia-smi"):
        orchestrator.run_eval(host.evaluation("vla"), host.machine)
    assert not host.started() and not (host.run_dir / "run.json").exists()
    host.assert_clean()


def test_every_child_of_an_evaluation_is_guarded(host, tmp_path, monkeypatch) -> None:
    machine = replace(host.machine, off_limits_gpus=(1, 2))
    monkeypatch.setattr(sys, "executable", str(executable(tmp_path / "guard", GUARD)))
    orchestrator.run_eval(host.evaluation("vla"), machine)
    # The keeper, which starts the MPS daemon, then three servers and two workers
    guarded = (tmp_path / "state/guarded").read_text().splitlines()
    assert guarded == ["1,2 sh"] + [f"1,2 {host.machine.simpler_python}"] * 5
    assert [p["env"].get("GUARDED") for p in host.started()] == ["1,2"] * 5


def test_a_guard_that_fails_stops_the_run_before_a_server_starts(host) -> None:
    """The real guard cannot tell which device belongs to card 1."""
    machine = replace(host.machine, off_limits_gpus=(1,))
    with pytest.raises(RuntimeError, match=r"^keeper exited with code 1, see .*keeper\.log$"):
        orchestrator.run_eval(host.evaluation("vla"), machine)
    log = (host.run_dir / "logs/attempt_001/keeper.log").read_text()
    assert "nvidia-smi line is not INDEX, PCI ADDRESS: 'GPU-uuid'" in log
    assert not host.started() and not (host.run_dir / "run.json").exists()
    host.assert_clean()


RUN_EVAL = """
import json, signal, sys
for number, handler in ((signal.SIGHUP, signal.SIG_DFL), (signal.SIGINT, signal.default_int_handler)):
    signal.signal(number, handler)  # a test run in the background ignores them
from vpvla import resolve
from vpvla.codec import decode
from vpvla.machine import Machine
from vpvla.runner import orchestrator
from vpvla.spec import EvalSpec
orchestrator.WORKER_STAGGER_SECONDS = 0
spec, machine, resolve.VLM_MODEL = json.loads(sys.argv[1])
orchestrator.run_eval(decode(EvalSpec, spec), decode(Machine, machine))
"""


def launch(host, tmp_path, spec: EvalSpec) -> subprocess.Popen:
    job = json.dumps([encode(EvalSpec, spec), encode(Machine, host.machine), str(tmp_path / "vlm")])
    return subprocess.Popen([sys.executable, "-c", RUN_EVAL, job], cwd=REPO_ROOT)


@pytest.mark.parametrize(
    ("phase", "number"),
    [("running", number) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGKILL)]
    + [
        (phase, number)
        for phase in ("starting MPS", "loading", "stopping")
        for number in (signal.SIGTERM, signal.SIGKILL)
    ],
)
def test_launcher_that_ends_takes_everything_with_it(host, tmp_path, monkeypatch, phase, number) -> None:
    if phase == "starting MPS":
        monkeypatch.setenv("MPS_DELAY", "1")
        reached = (tmp_path / "mps").exists
    elif phase == "loading":
        monkeypatch.setenv("STUB_HANG", "services.policy")
        reached = lambda: len(host.started()) == 3  # noqa: E731
    elif phase == "running":
        monkeypatch.setenv("STUB_HANG", "runner.worker")
        reached = lambda: len(host.started("worker")) == 2  # noqa: E731
    else:
        monkeypatch.setenv("STUB_STOP_SLOWLY", "services.policy")
        reached = (tmp_path / "state/stopping").exists
    launcher = launch(host, tmp_path, host.evaluation("vla"))
    try:
        wait_until(reached)
        assert host.running()
        launcher.send_signal(number)
        assert launcher.wait(15) == -number
        wait_until(lambda: not host.running())
    finally:
        launcher.kill()
        launcher.wait()
    host.assert_clean()
    assert [line.split()[0] for line in host.mps_calls()] == ["start", "quit"]
    assert (host.run_dir / "run.json").exists() == (phase in ("running", "stopping"))
    with run_lock(host.run_dir):  # so a resume can start at once
        pass


def test_surviving_worker_blocks_a_resume(host, tmp_path, monkeypatch) -> None:
    """A worker inside a long call of a library ends only after it."""
    monkeypatch.setenv("STUB_HANG", "runner.worker")
    monkeypatch.setenv("STUB_OUTLIVE", "worker_1.json")
    launcher = launch(host, tmp_path, host.evaluation())
    wait_until(lambda: len(host.started("worker")) == 2)
    launcher.kill()
    launcher.wait()
    (survivor,) = (p["pid"] for p in host.started("worker") if "worker_1.json" in " ".join(p["args"]))
    wait_until(lambda: len(host.running()) == 1)
    with pytest.raises(RuntimeError, match="Another process is writing"):
        orchestrator.run_eval(host.evaluation(), host.machine, resume=True)
    os.kill(survivor, signal.SIGKILL)
    wait_until(lambda: not host.running())
    monkeypatch.delenv("STUB_HANG")
    orchestrator.run_eval(host.evaluation(), host.machine, resume=True)
    assert len(load_episodes(host.run_dir)) == 4
