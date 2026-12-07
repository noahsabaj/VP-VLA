"""Multi-conda model server lifecycle manager with shared SAM/VLM servers, dynamic batching, and Unix/SHM IPC."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, EvalConfig, MachineConfig

from .gpu_guard import SETTING as OFF_LIMITS_ENV
from .gpu_guard import wrap_command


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
    """Block until TCP `host:port` or `unix_socket` accepts connections, failing immediately if `proc` exits."""
    deadline = time.monotonic() + timeout
    label = f"unix://{unix_socket}" if unix_socket is not None else f"{host}:{port}"
    while time.monotonic() < deadline:
        if is_unix_socket_open(unix_socket) if unix_socket is not None else is_port_open(port, host):
            return
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited early with code {proc.returncode} before opening {label}")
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
    vlm_fast_flags = ["--attn", "sdpa", "--seed-per-query", "--compile", "--tf32"]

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
            ckpt = cfg.policy.ckpt_path or machine.default_ckpt
            fast = ["--attn", "sdpa", "--compile", "--tf32"] if cfg.policy.fast else []
            add(
                "policy",
                machine.starvla_python,
                "vpvla.services.policy",
                ["--ckpt_path", ckpt],
                ["--use_bf16", *fast, *cfg.policy.policy_extra_args],
            )
            # Keep --use_bf16 immediately after --port for exact CLI parity
            cmd = specs[-1].cmd
            cmd.remove("--use_bf16")
            cmd.insert(cmd.index("--port") + 2, "--use_bf16")

    if need_vp:
        sam_fast = ["--tf32"] if (cfg.policy.fast or cfg.planner.fast) else []
        vlm_fast = vlm_fast_flags if cfg.policy.fast else []
        vlm_seed = ["--seed-offset", str(cfg.policy.vlm_seed_offset)] if cfg.policy.vlm_seed_offset else []
        add(
            "vp_sam",
            machine.sam31_python,
            "vpvla.services.sam31",
            [],
            [*sam_fast, *cfg.policy.sam_extra_args],
            log_name="vp_sam31.log",
        )
        add(
            "vp_vlm",
            machine.vlm_python,
            "vpvla.services.vlm",
            [],
            [*vlm_fast, *vlm_seed, *cfg.policy.vlm_extra_args],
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
                vlm_fast_flags if cfg.planner.fast else [],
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


class ServerManager:
    """Starts required GPU model servers (plus optional private MPS daemon) and tears them down cleanly."""

    def __init__(self, cfg: EvalConfig, machine: MachineConfig, run_dir: Path) -> None:
        self.cfg, self.machine, self.run_dir = cfg, machine, run_dir
        self.log_dir = run_dir / "logs"
        use_unix = (
            (os.name == "posix" and hasattr(socket, "AF_UNIX"))
            if cfg.use_unix_sockets is None
            else bool(cfg.use_unix_sockets)
        )
        sock_root = tempfile.gettempdir()
        if len(sock_root) > 70 and os.path.isdir("/tmp"):
            sock_root = "/tmp"
        self._socket_dir = Path(tempfile.mkdtemp(prefix="vpvla_s_", dir=sock_root)) if use_unix else None
        self.endpoints, self.specs = build_server_plan(cfg, machine, self.log_dir, socket_dir=self._socket_dir)
        self._procs: list[tuple[ServerSpec, subprocess.Popen[Any], Any]] = []
        self._mps_pipe: str | None = None
        self._mps_env: dict[str, str] = {}

    def _base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
        if self.machine.off_limits_gpus:
            env[OFF_LIMITS_ENV] = ",".join(str(i) for i in self.machine.off_limits_gpus)
        return env

    def _guard(self, cmd: list[str]) -> list[str]:
        return wrap_command(cmd, self.machine.simpler_python, self.machine.off_limits_gpus)

    def _start_mps(self, base_env: dict[str, str]) -> dict[str, str]:
        uuid = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", str(self.cfg.gpu)],
            text=True,
        ).strip()
        pipe_dir = tempfile.mkdtemp(prefix="vpvla_mps_")
        mps_log = self.log_dir / "mps"
        mps_log.mkdir(parents=True, exist_ok=True)
        self._mps_pipe = pipe_dir
        self._mps_env = {**base_env, "CUDA_MPS_PIPE_DIRECTORY": pipe_dir, "CUDA_MPS_LOG_DIRECTORY": str(mps_log)}
        subprocess.run(
            self._guard(["nvidia-cuda-mps-control", "-d"]),
            env={**self._mps_env, "CUDA_VISIBLE_DEVICES": uuid},
            check=True,
        )
        return {**self._mps_env, "CUDA_VISIBLE_DEVICES": "0"}

    def start(self) -> ServerEndpoints:
        if not self.specs:
            return self.endpoints
        self.log_dir.mkdir(parents=True, exist_ok=True)
        base_env = self._base_env()
        server_env = (
            self._start_mps(base_env)
            if self.cfg.resolved_mps()
            else {**base_env, "CUDA_VISIBLE_DEVICES": str(self.cfg.gpu)}
        )
        try:
            for spec in self.specs:
                fh = spec.log_file.open("w", encoding="utf-8")
                proc = subprocess.Popen(
                    self._guard(spec.cmd),
                    cwd=str(REPO_ROOT),
                    env=server_env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                )
                self._procs.append((spec, proc, fh))
            for spec, proc, _ in self._procs:
                wait_port(spec.port, proc=proc, unix_socket=spec.unix_socket)
        except Exception:
            self.stop()
            raise
        return self.endpoints

    def stop(self) -> None:
        for _, proc, fh in reversed(self._procs):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            fh.close()
        self._procs.clear()
        if self._mps_pipe is not None:
            try:
                subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=self._mps_env, timeout=10)
            except Exception:
                pass
            time.sleep(1.0)
            shutil.rmtree(self._mps_pipe, ignore_errors=True)
            self._mps_pipe = None
        if self._socket_dir is not None:
            shutil.rmtree(self._socket_dir, ignore_errors=True)
            self._socket_dir = None

    def __enter__(self) -> ServerEndpoints:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()
