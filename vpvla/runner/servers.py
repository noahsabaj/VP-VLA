"""Process launch and cleanup for every run, plus the plan of model servers that an evaluation needs."""

from __future__ import annotations

import logging
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, EvalConfig, MachineConfig

from .gpu_guard import SETTING as OFF_LIMITS_ENV
from .gpu_guard import wrap_command

# The simulator needs few CPU threads. These match scripts/gpu0.sh.
WORKER_THREADS = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}


def child_env(machine: MachineConfig, gpu: int | None = None, *, worker: bool = False) -> dict[str, str]:
    """Environment for a process started from REPO_ROOT. `gpu` is an nvidia-smi index.

    A simulator `worker` also gets thread limits, unless the caller's environment already sets them.
    """
    env = dict(os.environ)
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{inherited}" if inherited else str(REPO_ROOT)
    if machine.simplerenv_path:
        env["SIMPLERENV_PATH"] = machine.simplerenv_path
    if machine.off_limits_gpus:
        env[OFF_LIMITS_ENV] = ",".join(map(str, machine.off_limits_gpus))
    if gpu is not None:
        # CUDA otherwise numbers the fastest GPU first, unlike nvidia-smi, NVML and the off-limits list.
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    if worker:
        for name, value in WORKER_THREADS.items():
            env.setdefault(name, value)
    return env


def make_socket_dir(prefix: str) -> Path:
    """Create a private folder for Unix sockets, whose paths may be only about 100 characters long."""
    root = tempfile.gettempdir()
    if len(root) > 70 and os.path.isdir("/tmp"):
        root = "/tmp"
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def new_log_dir(run_dir: Path) -> Path:
    """Create the next logs/attempt_NNN, so a resumed run keeps the logs of the attempt that failed."""
    number = 1
    while (path := run_dir / "logs" / f"attempt_{number:03d}").exists():
        number += 1
    path.mkdir(parents=True)
    return path


@contextmanager
def exit_on_signals() -> Iterator[None]:
    """Turn SIGTERM and SIGHUP into SystemExit, so that the cleanup of every open context runs.

    An ignored signal stays ignored (nohup), and repeated signals do not interrupt the cleanup.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {
        number: handler
        for number in (signal.SIGTERM, signal.SIGHUP)
        if (handler := signal.getsignal(number)) not in (signal.SIG_IGN, None)
    }

    def stop(number: int, _frame: Any) -> None:
        for each in previous:
            signal.signal(each, signal.SIG_IGN)
        raise SystemExit(128 + number)

    try:
        for number in previous:
            signal.signal(number, stop)
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def stop_processes(procs: Sequence[subprocess.Popen[Any]]) -> None:
    """Terminate every process that still runs, then kill those that do not exit in time."""
    running = [proc for proc in procs if proc.poll() is None]
    for proc in running:
        proc.terminate()
    deadline = time.monotonic() + 10
    for proc in running:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logging.warning("Process %d did not exit after SIGKILL", proc.pid)


def allocate_ports(count: int, host: str = "127.0.0.1") -> list[int]:
    """Allocate `count` distinct free TCP ports on `host`."""
    sockets: list[socket.socket] = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind((host, 0))
            sockets.append(s)
        return [int(s.getsockname()[1]) for s in sockets]
    finally:
        for s in sockets:
            s.close()


def is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def is_unix_socket_open(sock_path: str | Path) -> bool:
    if not hasattr(socket, "AF_UNIX") or not os.path.exists(str(sock_path)):
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(str(sock_path)) == 0


def wait_port(
    port: int,
    proc: subprocess.Popen[Any] | None = None,
    timeout: float = 900.0,
    host: str = "127.0.0.1",
    unix_socket: str | Path | None = None,
) -> None:
    """Block until TCP `host:port` or `unix_socket` accepts connections, failing immediately if `proc` exits.

    A TCP port may be opened by an unrelated process while `proc` still loads its weights, and this check cannot
    tell the two apart. The default Unix sockets are in a private folder and do not have this problem.
    """
    deadline = time.monotonic() + timeout
    label = f"unix://{unix_socket}" if unix_socket is not None else f"{host}:{port}"
    while time.monotonic() < deadline:
        opened = is_unix_socket_open(unix_socket) if unix_socket is not None else is_port_open(port, host)
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited early with code {proc.returncode} before opening {label}")
        if opened:
            return
        time.sleep(0.5)
    raise TimeoutError(f"Server never opened {label} within {timeout:.0f}s")


@dataclass
class ServerEndpoints:
    """Allocated localhost ports / Unix sockets for every server active in an evaluation run."""

    host: str = "127.0.0.1"
    policy_port: int | None = None
    vp_sam_port: int | None = None
    vp_vlm_port: int | None = None
    planner_sam_port: int | None = None
    planner_vlm_port: int | None = None
    depth_port: int | None = None
    policy_socket: str | None = None
    vp_sam_socket: str | None = None
    vp_vlm_socket: str | None = None
    planner_sam_socket: str | None = None
    planner_vlm_socket: str | None = None
    depth_socket: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServerEndpoints:
        return cls(**data)


@dataclass
class ServerSpec:
    """Declarative launch specification for one model server subprocess."""

    name: str
    port: int
    cmd: list[str]
    log_file: Path
    unix_socket: str | None = None


@contextmanager
def running_servers(specs: Sequence[ServerSpec], machine: MachineConfig, env: dict[str, str]) -> Iterator[None]:
    """Start every server, wait until all accept connections, and stop them on any exit, including an interrupt."""
    procs: list[subprocess.Popen[Any]] = []
    try:
        for spec in specs:
            cmd = wrap_command(spec.cmd, machine.simpler_python, machine.off_limits_gpus)
            with spec.log_file.open("w", encoding="utf-8") as log:
                procs.append(subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT))
        for spec, proc in zip(specs, procs, strict=True):
            wait_port(spec.port, proc=proc, unix_socket=spec.unix_socket)
        # A server that lost its TCP port to another process exits only after loading its weights.
        for spec, proc in zip(specs, procs, strict=True):
            if proc.poll() is not None:
                raise RuntimeError(f"Server {spec.name} exited with code {proc.returncode}; see {spec.log_file}")
        yield
    finally:
        stop_processes(procs)


def _can_share_sam(cfg: EvalConfig) -> bool:
    """Return True when planner and VP can share a single SAM 3.1 server."""
    if not (cfg.needs_vp_servers() and cfg.needs_planner_sam()):
        return False
    p_args = list(cfg.planner.sam_extra_args)
    return not p_args or p_args == list(cfg.policy.sam_extra_args)


def build_server_plan(
    cfg: EvalConfig,
    machine: MachineConfig,
    log_dir: Path,
    ports: list[int] | None = None,
    *,
    socket_dir: Path | None = None,
) -> tuple[ServerEndpoints, list[ServerSpec]]:
    """Compute exact servers and commands needed for `cfg` (pure function, no side effects)."""
    need_policy = cfg.needs_policy_server()
    need_vp = cfg.needs_vp_servers()
    share_sam = _can_share_sam(cfg)
    need_separate_planner_sam = cfg.needs_planner_sam() and not share_sam
    need_planner_vlm = cfg.needs_planner_vlm() and not need_vp
    need_depth = cfg.needs_depth_server()

    total_ports = (
        int(need_policy)
        + (2 if need_vp else 0)
        + int(need_separate_planner_sam)
        + int(need_planner_vlm)
        + int(need_depth)
    )
    allocated = list(ports) if ports is not None else allocate_ports(total_ports)
    if len(allocated) < total_ports:
        raise ValueError(f"Need {total_ports} ports, got {len(allocated)}")

    it = iter(allocated)
    ep = ServerEndpoints()
    specs: list[ServerSpec] = []
    batch_args = ["--max-batch-size", str(max(1, int(cfg.workers))), "--batch-wait-ms", f"{cfg.batch_wait_ms:g}"]
    shm_args = ["--no-shm"] if cfg.use_shm is False else []

    def vlm_flags(fast: bool) -> list[str]:
        flags = ["--attn", "sdpa", "--seed-per-query", "--compile", "--tf32"] if fast else ["--seed-per-query"]
        offset = cfg.policy.vlm_seed_offset
        return [*flags, "--seed-offset", str(offset)] if offset else flags

    def add(
        name: str,
        py: str,
        mod: str,
        pre_port: list[str],
        post_port: list[str],
        *,
        log_name: str | None = None,
        batched: bool = True,
    ) -> None:
        port = next(it)
        sock = str(socket_dir / f"{name}.sock") if socket_dir is not None else None
        setattr(ep, f"{name}_port", port)
        setattr(ep, f"{name}_socket", sock)
        cmd = [
            py,
            "-m",
            mod,
            *pre_port,
            "--port",
            str(port),
            *(["--unix-socket", sock] if sock else []),
            *(batch_args if batched else []),
            *shm_args,
            *post_port,
        ]
        specs.append(ServerSpec(name, port, cmd, log_dir / (log_name or f"{name}.log"), unix_socket=sock))

    if need_policy:
        if cfg.policy.kind == "mimic":
            extra: list[str] = []
            if cfg.policy.mimic_execute is not None:
                extra += ["--execute", str(cfg.policy.mimic_execute)]
            if cfg.policy.mimic_action_steps is not None:
                extra += ["--action-steps", str(cfg.policy.mimic_action_steps)]
            if cfg.policy.mimic_compile:
                extra.append("--compile")
            if cfg.policy.fast:
                extra.append("--tf32")
            add(
                "policy",
                machine.mimic_python,
                "vpvla.services.mimic_video",
                ["--checkpoints", machine.mimic_checkpoints],
                [*extra, *cfg.policy.policy_extra_args],
            )
        else:
            fast = ["--attn", "sdpa", "--compile", "--tf32"] if cfg.policy.fast else []
            add(
                "policy",
                machine.starvla_python,
                "vpvla.services.policy",
                ["--ckpt_path", str(cfg.checkpoint(machine))],
                ["--use_bf16", *fast, *cfg.policy.policy_extra_args],
            )
            # Keep --use_bf16 immediately after --port for exact CLI parity
            cmd = specs[-1].cmd
            cmd.remove("--use_bf16")
            cmd.insert(cmd.index("--port") + 2, "--use_bf16")

    if need_vp:
        sam_fast = ["--tf32"] if cfg.policy.fast or (share_sam and cfg.planner.fast) else []
        add(
            "vp_sam",
            machine.sam31_python,
            "vpvla.services.sam31",
            [],
            [*sam_fast, *cfg.policy.sam_extra_args],
            log_name="vp_sam31.log",
            batched=False,
        )
        add(
            "vp_vlm",
            machine.vlm_python,
            "vpvla.services.vlm",
            [],
            [*vlm_flags(cfg.policy.fast), *cfg.policy.vlm_extra_args],
        )

    if cfg.needs_planner_sam():
        if share_sam:
            ep.planner_sam_port, ep.planner_sam_socket = ep.vp_sam_port, ep.vp_sam_socket
        else:
            psam_fast = ["--tf32"] if cfg.planner.fast else []
            add(
                "planner_sam",
                machine.sam31_python,
                "vpvla.services.sam31",
                [],
                [*psam_fast, *cfg.planner.sam_extra_args],
                log_name="planner_sam31.log",
                batched=False,
            )

    if cfg.needs_planner_vlm():
        if need_vp:
            ep.planner_vlm_port, ep.planner_vlm_socket = ep.vp_vlm_port, ep.vp_vlm_socket
        else:
            add(
                "planner_vlm",
                machine.vlm_python,
                "vpvla.services.vlm",
                [],
                vlm_flags(cfg.planner.fast),
            )

    if need_depth:
        add(
            "depth",
            machine.vlm_python,
            "vpvla.services.depth",
            ["--model-id", cfg.planner.depth_model],
            ["--tf32"] if cfg.planner.fast else [],
            batched=False,
        )

    return ep, specs


@contextmanager
def mps_daemon(machine: MachineConfig, gpu: int, log_dir: Path, env: dict[str, str]) -> Iterator[dict[str, str]]:
    """Run a private MPS daemon on one GPU and yield the environment of its clients, which see that GPU as 0."""
    uuid = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(gpu)], text=True
    ).strip()
    mps_log = log_dir / "mps"
    mps_log.mkdir(parents=True, exist_ok=True)
    pipe_dir = tempfile.mkdtemp(prefix="vpvla_mps_")
    env = {**env, "CUDA_MPS_PIPE_DIRECTORY": pipe_dir, "CUDA_MPS_LOG_DIRECTORY": str(mps_log)}
    try:
        subprocess.run(
            wrap_command(["nvidia-cuda-mps-control", "-d"], machine.simpler_python, machine.off_limits_gpus),
            env={**env, "CUDA_VISIBLE_DEVICES": uuid},
            check=True,
        )
        yield {**env, "CUDA_VISIBLE_DEVICES": "0"}
    finally:
        try:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            logging.warning("The MPS daemon of GPU %d may still be running (%s): %s", gpu, pipe_dir, exc)
        time.sleep(1.0)
        shutil.rmtree(pipe_dir, ignore_errors=True)


@contextmanager
def model_servers(cfg: EvalConfig, machine: MachineConfig, log_dir: Path) -> Iterator[ServerEndpoints]:
    """Run the model servers of an evaluation, with a private MPS daemon when requested."""
    use_unix = (
        (os.name == "posix" and hasattr(socket, "AF_UNIX")) if cfg.use_unix_sockets is None else cfg.use_unix_sockets
    )
    socket_dir = make_socket_dir("vpvla_s_") if use_unix else None
    try:
        endpoints, specs = build_server_plan(cfg, machine, log_dir, socket_dir=socket_dir)
        env = child_env(machine, cfg.gpu)
        mps = mps_daemon(machine, cfg.gpu, log_dir, env) if specs and cfg.resolved_mps() else nullcontext(env)
        with mps as server_env, running_servers(specs, machine, server_env):
            yield endpoints
    finally:
        if socket_dir is not None:
            shutil.rmtree(socket_dir, ignore_errors=True)
