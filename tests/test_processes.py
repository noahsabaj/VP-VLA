"""Children end with their launcher, a lost one stops the others, and none of them can open a forbidden GPU.

This file needs only pytest and the standard library, as the code that it tests.
"""

from __future__ import annotations

import ast
import json
import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vpvla import gpu_guard, processes
from vpvla.gpu_guard import allowed, gpu_nodes, off_limits
from vpvla.processes import Processes
from vpvla.store import REPO_ROOT

ENV = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}


def python(code: str, *args: object) -> list[str]:
    """A child of `Processes` that runs `code` after `exit_with_launcher`."""
    start = "from vpvla.processes import exit_with_launcher\nexit_with_launcher()\nimport os, sys, time\n"
    return [sys.executable, "-c", start + textwrap.dedent(code), *map(str, args)]


def wait_until(condition, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def group_is_gone(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # macOS, while a dead process waits for its parent
        return False
    return False


def test_a_program_started_by_hand_keeps_running_and_ends_nobody(tmp_path) -> None:
    program = shlex.join(python("time.sleep(1); open(sys.argv[1], 'w')", tmp_path / "done"))
    script = f"{program} & wait $!; echo after"
    out = subprocess.run(["sh", "-c", script], env=ENV, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert out.stdout == "after\n" and (tmp_path / "done").exists()


def test_every_child_program_ends_with_its_launcher() -> None:
    """The call comes first where a file runs as a program. In `main` it would end a test run, whose input is empty."""
    alone = {"vpvla/__main__.py", "vpvla/gpu_guard.py", "vpvla/environment.py"}  # started by a person or a script
    programs, calls = set(), []
    for path in (p for package in ("vpvla", "starVLA") for p in (REPO_ROOT / package).rglob("*.py")):
        name, tree = path.relative_to(REPO_ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8"))
        calls += [
            name for node in ast.walk(tree) if ast.unparse(node) == "exit_with_launcher()" and isinstance(node, ast.Call)
        ]
        for node in tree.body:
            if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'" and name not in alone:
                assert ast.unparse(node.body[0]) == "exit_with_launcher()", name
                programs.add(name)
    assert sorted(calls) == sorted(programs) and len(programs) == 7  # five servers, the worker and the trainer


def test_child_that_ends_normally_returns_its_own_code(tmp_path) -> None:
    with Processes() as children:
        children.start("worker", python("print('done')"), tmp_path / "log", ENV)
        children.wait(["worker"])  # raises for any code but 0, such as the -6 of a thread that still reads sys.stdin
    assert (tmp_path / "log").read_text() == "done\n"


def test_leaving_the_block_ends_every_child_and_the_first_one_last(tmp_path) -> None:
    with Processes() as children:
        children.start("keeper", ["sh", "-c", 'cat; ls "$1"', "keeper", tmp_path], tmp_path / "keeper.log", ENV)
        slow = 'cat; sleep 0.5; touch "$1"'
        for name in ("policy", "sam"):
            children.start(name, ["sh", "-c", slow, name, tmp_path / f"{name}.ended"], tmp_path / f"{name}.log", ENV)
        pids = [process.pid for process, _ in children._children.values()]
    assert {"policy.ended", "sam.ended"} <= set((tmp_path / "keeper.log").read_text().split())
    assert all(map(group_is_gone, pids))


def test_child_that_ignores_its_input_is_killed_with_its_group(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(processes, "STOP_SECONDS", 0.5)
    with Processes() as children:
        children.start("deaf", ["sh", "-c", "sleep 60 & sleep 60"], tmp_path / "log", ENV)
        process = children._children["deaf"][0]
    assert process.returncode == -signal.SIGKILL and "deaf did not end" in capsys.readouterr().err
    wait_until(lambda: group_is_gone(process.pid))


def test_child_that_survives_sigkill_does_not_stop_the_cleanup(monkeypatch) -> None:
    calls = []

    def child(pid: int, *, stuck: bool):
        def wait(timeout):
            calls.append((pid, "wait"))
            if stuck:
                raise subprocess.TimeoutExpired("server", timeout)

        close = SimpleNamespace(close=lambda: calls.append((pid, "close")))
        return SimpleNamespace(pid=pid, wait=wait, stdin=close), Path("log")

    monkeypatch.setattr(processes.os, "killpg", lambda pid, number: calls.append((pid, number)))
    children = Processes()
    children._children = {"keeper": child(1, stuck=False), "a": child(2, stuck=True), "b": child(3, stuck=False)}
    children.__exit__()
    kill = signal.SIGKILL
    assert calls == [
        (2, "close"),
        (3, "close"),
        (2, "wait"),
        (2, kill),
        (2, "wait"),
        (3, "wait"),
        (1, "close"),
        (1, "wait"),
    ]


def test_child_that_ends_while_others_load_is_named(tmp_path) -> None:
    ready = {name: tmp_path / f"{name}.sock" for name in ("a", "b")}
    with Processes() as children:
        children.start("b", ["cat"], tmp_path / "b.log", ENV)
        with pytest.raises(TimeoutError, match=r"^b not ready after 0 s$"):
            children.wait_ready({"b": ready["b"]}, 0)
        # It was ready, and the socket that it leaves must not count.
        children.start("a", ["sh", "-c", 'touch "$1"; exit 3', "a", ready["a"]], tmp_path / "a.log", ENV)
        with pytest.raises(RuntimeError, match=r"^a exited with code 3, see .*a\.log$"):
            children.wait_ready(ready, 30)
        ready["b"].touch()
        with pytest.raises(RuntimeError, match=r"^a exited with code 3"):
            children.wait_ready(ready, 30)


@pytest.mark.parametrize("worker", ["cat", "false"])
def test_lost_server_is_named_and_not_the_workers_that_it_broke(worker, tmp_path) -> None:
    with Processes() as children:
        children.start("server", ["sh", "-c", "sleep 1; exit 4"], tmp_path / "server.log", ENV)
        children.start("worker_0", [worker], tmp_path / "worker_0.log", ENV)
        while worker == "false" and not children._ended(["worker_0"]):  # before the launcher looks for the first time
            time.sleep(0.01)
        with pytest.raises(RuntimeError, match=r"^server exited with code 4, see .*server\.log$"):
            children.wait(["worker_0"], needs=["server"])


def test_failed_worker_is_named_after_its_siblings_have_finished(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(processes, "BLAME_SECONDS", 0.2)
    with Processes() as children:
        children.start("server", ["cat"], tmp_path / "server.log", ENV)
        children.start("worker_0", ["false"], tmp_path / "worker_0.log", ENV)
        children.start("worker_1", ["sh", "-c", 'sleep 1; touch "$1"', "_", tmp_path / "done"], tmp_path / "1.log", ENV)
        with pytest.raises(RuntimeError, match=r"^worker_0 exited with code 1, see .*worker_0\.log$"):
            children.wait(["worker_0", "worker_1"], needs=["server"])
        assert (tmp_path / "done").exists()


# A child as a trainer below torchrun: it has started a process in a session of its own, a fork and a foreign program,
# and it holds shared memory. `above` starts it like torchrun, which reads nothing itself.
TREE = """
    from multiprocessing import shared_memory
    from pathlib import Path
    import subprocess
    folder = Path(sys.argv[1])
    memory = shared_memory.SharedMemory(create=True, size=4096)
    (folder / "memory").write_text(memory.name)
    pids = [os.getppid(), os.getpid(), subprocess.Popen(["sleep", "60"]).pid]
    if not (pid := os.fork()):
        time.sleep(60)
    (folder / "pids.new").write_text(" ".join(map(str, [*pids, pid])))
    (folder / "pids.new").rename(folder / "pids")
    time.sleep(60)
"""
LAUNCH = """
import json, os, signal, sys
from pathlib import Path
from vpvla.processes import Processes
for number, handler in ((signal.SIGHUP, signal.SIG_DFL), (signal.SIGINT, signal.default_int_handler)):
    signal.signal(number, handler)  # a test run in the background ignores them
command, log = json.loads(sys.argv[1])
with Processes() as children:
    children.start("child", command, Path(log), dict(os.environ))
    children.wait(["child"])
"""


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGKILL])
def test_launcher_that_ends_takes_the_whole_tree_with_it(number, tmp_path) -> None:
    from multiprocessing import shared_memory

    above = "import subprocess, sys; sys.exit(subprocess.Popen(sys.argv[1:], start_new_session=True).wait())"
    command = [sys.executable, "-c", above, *python(TREE, tmp_path)]
    launcher = subprocess.Popen([sys.executable, "-c", LAUNCH, json.dumps([command, str(tmp_path / "log")])], env=ENV)
    try:
        wait_until((tmp_path / "pids").exists)
        pids = [int(pid) for pid in (tmp_path / "pids").read_text().split()]
        launcher.send_signal(number)
        assert launcher.wait(15) == -number
    finally:
        launcher.kill()
        launcher.wait()

    def running() -> list[str]:
        listed = subprocess.run(
            ["ps", "-o", "pid=,stat=", "-p", ",".join(map(str, pids))], capture_output=True, text=True
        )
        return [line for line in listed.stdout.splitlines() if "Z" not in line]

    wait_until(lambda: not running())

    def memory_is_free() -> bool:
        try:
            shared_memory.SharedMemory((tmp_path / "memory").read_text()).close()
        except FileNotFoundError:
            return True
        return False

    wait_until(memory_is_free)


def test_off_limits_gpus_and_their_device_nodes() -> None:
    assert off_limits("1, 3") == ("1", "3")
    for wrong in ("1,1", "a", "-1", "", ","):
        with pytest.raises(SystemExit):
            off_limits(wrong)

    # nvidia-smi and the driver number these cards differently.
    smi = "0, 00000000:01:00.0\n1, 00000000:02:00.0\n"
    info = {"0000:01:00.0": "Device Minor: \t 1\n", "0000:02:00.0": "Device Minor: \t 0\n"}
    assert gpu_nodes(smi, info.__getitem__, ("1",)) == (("/dev/nvidia0",), ("/dev/nvidia1",))
    for wrong in (("2",), ("0", "1")):  # an unknown card, and no card left
        with pytest.raises(SystemExit):
            gpu_nodes(smi, info.__getitem__, wrong)

    tree = {"/": ["dev", "usr", "tmp"], "/dev": ["nvidia0", "nvidia1", "null"]}
    paths = allowed(["/dev/nvidia0"], listdir=lambda d: tree[d], islink=lambda p: False)
    assert paths == ["/dev/null", "/dev/nvidia1", "/tmp", "/usr"]


def test_the_guard_restricts_itself_before_it_becomes_the_command(monkeypatch, capsys) -> None:
    calls = []
    monkeypatch.setattr(gpu_guard, "nodes", lambda off: calls.append(off) or (["/dev/nvidia1"], ["/dev/nvidia0"]))
    monkeypatch.setattr(gpu_guard, "restrict", lambda *nodes: calls.append(nodes))
    monkeypatch.setattr(gpu_guard.os, "execvp", lambda file, args: calls.append((file, args)) or sys.exit())
    monkeypatch.setattr(sys, "argv", ["gpu_guard", "1,2", "ls", "-l", "--check"])
    with pytest.raises(SystemExit):
        gpu_guard.main()
    assert calls == [("1", "2"), (["/dev/nvidia1"], ["/dev/nvidia0"]), ("ls", ["ls", "-l", "--check"])]
    calls.clear()
    monkeypatch.setattr(sys, "argv", ["gpu_guard", "1"])  # only shows what it would block
    gpu_guard.main()
    assert calls == [("1",)] and "forbidden: /dev/nvidia1 | stay open: /dev/nvidia0" in capsys.readouterr().out
    for argv in (["gpu_guard"], ["gpu_guard", "ls", "-l"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit, match="ff-limits"):
            gpu_guard.main()
    assert calls == [("1",)]


def test_a_guard_that_fails_never_starts_the_command(tmp_path) -> None:
    env = {**ENV, "PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": "0"}  # there is no nvidia-smi
    with Processes([1]) as children:
        children.start("keeper", ["touch", tmp_path / "started"], tmp_path / "log", env)
        with pytest.raises(RuntimeError, match="keeper exited with code 1"):
            children.wait_ready({"keeper": tmp_path / "started"}, 30)
    assert "nvidia-smi failed" in (tmp_path / "log").read_text() and not (tmp_path / "started").exists()


# Stands in for this interpreter, which starts the guard: `Processes` runs it as `python -m vpvla.gpu_guard 1 COMMAND`.
GUARD = """#!{python}
import sys
from vpvla import gpu_guard
assert sys.argv[1:3] == ["-m", "vpvla.gpu_guard"]
gpu_guard.nodes = lambda off: (("/dev/full",), ("/dev/null",)) if off == ("1",) else sys.exit("wrong GPU")
sys.argv[1:3] = []
gpu_guard.main()
"""
GUARDED = """
    import subprocess
    from pathlib import Path
    def opens(path):
        try:
            os.close(os.open(path, os.O_WRONLY))
        except PermissionError:
            return False
        return True
    below = subprocess.run(["sh", "-c", ": > /dev/full"], stderr=subprocess.DEVNULL).returncode == 0
    os.fstat(int(sys.argv[2]))  # the lock of the run came through the guard
    report = Path(sys.argv[1])
    report.with_suffix(".new").write_text(f"{opens('/dev/full')} {below} {opens('/dev/null')} {os.getpid()}")
    report.with_suffix(".new").rename(report)
    time.sleep(60)
"""
LAUNCH_GUARDED = """
import json, os, sys
from pathlib import Path
from vpvla.processes import Processes
sys.executable, command, folder = json.loads(sys.argv[1])
lock = os.open(folder, os.O_RDONLY)
with Processes([1]) as children:
    children.start("child", [*command, str(lock)], Path(folder, "log"), dict(os.environ), pass_fds=(lock,))
    children.wait(["child"])
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Landlock exists only on Linux")
def test_a_child_behind_the_real_guard_cannot_open_the_device_and_still_ends_with_its_launcher(tmp_path) -> None:
    """/dev/full stands for the forbidden card. The kernel refuses it, also to what the child starts."""
    guard, report = tmp_path / "guard", tmp_path / "report"
    guard.write_text(GUARD.format(python=sys.executable))
    guard.chmod(0o755)
    job = json.dumps([str(guard), python(GUARDED, report), str(tmp_path)])
    launcher = subprocess.Popen([sys.executable, "-c", LAUNCH_GUARDED, job], env=ENV)
    try:
        wait_until(lambda: report.exists() or launcher.poll() is not None)
        assert report.exists(), (tmp_path / "log").read_text()
        *opened, pid = report.read_text().split()
        assert opened == ["False", "False", "True"]
    finally:
        launcher.kill()
        launcher.wait()
    wait_until(lambda: group_is_gone(int(pid)))
