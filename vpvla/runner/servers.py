"""Multi-conda model server lifecycle manager with shared SAM/VLM servers, dynamic batching, and Unix/SHM IPC."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, EvalConfig, MachineConfig

from .gpu_guard import SETTING as OFF_LIMITS_ENV
from .gpu_guard import wrap_command


def allocate_ports(count: int, host: str = "127.0.0.1") -> list[int]:
    """Allocate `count` distinct free TCP ports on `host`."""
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind((host, 0))
            ports.append(int(s.getsockname()[1]))
            sockets.append(s)
    finally:
        for s in sockets:
            s.close()
    return ports


def is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def is_unix_socket_open(sock_path: str | Path) -> bool:
    if not hasattr(socket, "AF_UNIX"):
        return False
    p = str(sock_path)
    if not os.path.exists(p):
        return False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(p) == 0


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
        ready = is_unix_socket_open(unix_socket) if unix_socket is not None else is_port_open(port, host)
        if ready:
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
        return {
            "host": self.host,
            "policy_port": self.policy_port,
            "vp_sam_port": self.vp_sam_port,
            "vp_vlm_port": self.vp_vlm_port,
            "planner_sam_port": self.planner_sam_port,
            "planner_vlm_port": self.planner_vlm_port,
            "depth_port": self.depth_port,
            "policy_socket": self.policy_socket,
            "vp_sam_socket": self.vp_sam_socket,
            "vp_vlm_socket": self.vp_vlm_socket,
            "planner_sam_socket": self.planner_sam_socket,
            "planner_vlm_socket": self.planner_vlm_socket,
            "depth_socket": self.depth_socket,
        }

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
    v_args = list(cfg.policy.sam_extra_args)
    return not p_args or p_args == v_args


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

    max_batch = max(1, int(cfg.workers))
    batch_args = ["--max-batch-size", str(max_batch), "--batch-wait-ms", f"{cfg.batch_wait_ms:g}"]
    shm_args = ["--no-shm"] if cfg.use_shm is False else []

    def sock_for(name: str) -> tuple[str | None, list[str]]:
        if socket_dir is None:
            return None, []
        sock = str(socket_dir / f"{name}.sock")
        return sock, ["--unix-socket", sock]

    if need_policy:
        ep.policy_port = next(it)
        sock, sock_args = sock_for("policy")
        ep.policy_socket = sock
        if cfg.policy.kind == "mimic":
            mimic_extra: list[str] = []
            if cfg.policy.mimic_execute is not None:
                mimic_extra.extend(["--execute", str(cfg.policy.mimic_execute)])
            if cfg.policy.mimic_action_steps is not None:
                mimic_extra.extend(["--action-steps", str(cfg.policy.mimic_action_steps)])
            if cfg.policy.mimic_compile:
                mimic_extra.append("--compile")
            if cfg.policy.fast:
                mimic_extra.append("--tf32")
            cmd = [
                machine.mimic_python,
                "-m",
                "vpvla.services.mimic_video",
                "--checkpoints",
                machine.mimic_checkpoints,
                "--port",
                str(ep.policy_port),
                *sock_args,
                *batch_args,
                *shm_args,
                *mimic_extra,
                *cfg.policy.policy_extra_args,
            ]
        else:
            ckpt = cfg.policy.ckpt_path or machine.default_ckpt
            fast_args = ["--attn", "sdpa", "--compile", "--tf32"] if cfg.policy.fast else []
            cmd = [
                machine.starvla_python,
                "-m",
                "vpvla.services.policy",
                "--ckpt_path",
                ckpt,
                "--port",
                str(ep.policy_port),
                "--use_bf16",
                *sock_args,
                *batch_args,
                *shm_args,
                *fast_args,
                *cfg.policy.policy_extra_args,
            ]
        specs.append(ServerSpec("policy", ep.policy_port, cmd, log_dir / "policy.log", unix_socket=sock))

    if need_vp:
        ep.vp_sam_port = next(it)
        ep.vp_vlm_port = next(it)
        sam_sock, sam_sock_args = sock_for("vp_sam")
        vlm_sock, vlm_sock_args = sock_for("vp_vlm")
        ep.vp_sam_socket = sam_sock
        ep.vp_vlm_socket = vlm_sock
        sam_fast = ["--tf32"] if (cfg.policy.fast or cfg.planner.fast) else []
        vlm_fast = ["--attn", "sdpa", "--seed-per-query", "--compile", "--tf32"] if cfg.policy.fast else []
        vlm_seed = ["--seed-offset", str(cfg.policy.vlm_seed_offset)] if cfg.policy.vlm_seed_offset else []
        specs.append(
            ServerSpec(
                "vp_sam",
                ep.vp_sam_port,
                [
                    machine.sam31_python,
                    "-m",
                    "vpvla.services.sam31",
                    "--port",
                    str(ep.vp_sam_port),
                    *sam_sock_args,
                    *batch_args,
                    *shm_args,
                    *sam_fast,
                    *cfg.policy.sam_extra_args,
                ],
                log_dir / "vp_sam31.log",
                unix_socket=sam_sock,
            )
        )
        specs.append(
            ServerSpec(
                "vp_vlm",
                ep.vp_vlm_port,
                [
                    machine.vlm_python,
                    "-m",
                    "vpvla.services.vlm",
                    "--port",
                    str(ep.vp_vlm_port),
                    *vlm_sock_args,
                    *batch_args,
                    *shm_args,
                    *vlm_fast,
                    *vlm_seed,
                    *cfg.policy.vlm_extra_args,
                ],
                log_dir / "vp_vlm.log",
                unix_socket=vlm_sock,
            )
        )

    if cfg.needs_planner_sam():
        if share_sam:
            ep.planner_sam_port = ep.vp_sam_port
            ep.planner_sam_socket = ep.vp_sam_socket
        else:
            ep.planner_sam_port = next(it)
            psam_sock, psam_sock_args = sock_for("planner_sam")
            ep.planner_sam_socket = psam_sock
            psam_fast = ["--tf32"] if cfg.planner.fast else []
            specs.append(
                ServerSpec(
                    "planner_sam",
                    ep.planner_sam_port,
                    [
                        machine.sam31_python,
                        "-m",
                        "vpvla.services.sam31",
                        "--port",
                        str(ep.planner_sam_port),
                        *psam_sock_args,
                        *batch_args,
                        *shm_args,
                        *psam_fast,
                        *cfg.planner.sam_extra_args,
                    ],
                    log_dir / "planner_sam31.log",
                    unix_socket=psam_sock,
                )
            )

    if cfg.needs_planner_vlm():
        if need_vp:
            ep.planner_vlm_port = ep.vp_vlm_port
            ep.planner_vlm_socket = ep.vp_vlm_socket
        else:
            ep.planner_vlm_port = next(it)
            pvlm_sock, pvlm_sock_args = sock_for("planner_vlm")
            ep.planner_vlm_socket = pvlm_sock
            pvlm_fast = ["--attn", "sdpa", "--seed-per-query", "--compile", "--tf32"] if cfg.planner.fast else []
            specs.append(
                ServerSpec(
                    "planner_vlm",
                    ep.planner_vlm_port,
                    [
                        machine.vlm_python,
                        "-m",
                        "vpvla.services.vlm",
                        "--port",
                        str(ep.planner_vlm_port),
                        *pvlm_sock_args,
                        *batch_args,
                        *shm_args,
                        *pvlm_fast,
                    ],
                    log_dir / "planner_vlm.log",
                    unix_socket=pvlm_sock,
                )
            )

    if need_depth:
        ep.depth_port = next(it)
        depth_sock, depth_sock_args = sock_for("depth")
        ep.depth_socket = depth_sock
        depth_fast = ["--tf32"] if cfg.planner.fast else []
        specs.append(
            ServerSpec(
                "depth",
                ep.depth_port,
                [
                    machine.vlm_python,
                    "-m",
                    "vpvla.services.depth",
                    "--model-id",
                    cfg.planner.depth_model,
                    "--port",
                    str(ep.depth_port),
                    *depth_sock_args,
                    *shm_args,
                    *depth_fast,
                ],
                log_dir / "depth.log",
                unix_socket=depth_sock,
            )
        )

    return ep, specs


class ServerManager:
    """Starts required GPU model servers (plus optional private MPS daemon) and tears them down cleanly."""

    def __init__(self, cfg: EvalConfig, machine: MachineConfig, run_dir: Path) -> None:
        self.cfg = cfg
        self.machine = machine
        self.run_dir = run_dir
        self.log_dir = run_dir / "logs"
        use_unix = (
            (os.name == "posix" and hasattr(socket, "AF_UNIX"))
            if cfg.use_unix_sockets is None
            else bool(cfg.use_unix_sockets)
        )
        # Keep socket paths short (<= 107 bytes Linux sun_path limit) in a per-run temp directory
        sock_root = tempfile.gettempdir()
        if len(sock_root) > 70 and os.path.isdir("/tmp"):
            sock_root = "/tmp"
        self._socket_dir: Path | None = Path(tempfile.mkdtemp(prefix="vpvla_s_", dir=sock_root)) if use_unix else None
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
        self._mps_env = {
            **base_env,
            "CUDA_MPS_PIPE_DIRECTORY": pipe_dir,
            "CUDA_MPS_LOG_DIRECTORY": str(mps_log),
        }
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
