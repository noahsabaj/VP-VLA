"""Multi-conda model server lifecycle manager with automatic free-port allocation and optional MPS."""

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


def wait_port(
    port: int, proc: subprocess.Popen[Any] | None = None, timeout: float = 900.0, host: str = "127.0.0.1"
) -> None:
    """Block until `host:port` accepts TCP connections, failing immediately if `proc` exits."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_port_open(port, host):
            return
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited early with code {proc.returncode} before opening port {port}")
        time.sleep(1.0)
    raise TimeoutError(f"Server never opened {host}:{port} within {timeout:.0f}s")


@dataclass
class ServerEndpoints:
    """Allocated localhost ports for every server active in an evaluation run."""

    host: str = "127.0.0.1"
    policy_port: int | None = None
    vp_sam_port: int | None = None
    vp_vlm_port: int | None = None
    planner_sam_port: int | None = None
    planner_vlm_port: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "policy_port": self.policy_port,
            "vp_sam_port": self.vp_sam_port,
            "vp_vlm_port": self.vp_vlm_port,
            "planner_sam_port": self.planner_sam_port,
            "planner_vlm_port": self.planner_vlm_port,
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


def build_server_plan(
    cfg: EvalConfig,
    machine: MachineConfig,
    log_dir: Path,
    ports: list[int] | None = None,
) -> tuple[ServerEndpoints, list[ServerSpec]]:
    """Compute exact servers and commands needed for `cfg` (pure function, no side effects)."""
    need_policy = cfg.needs_policy_server()
    need_vp = cfg.needs_vp_servers()
    need_planner_sam = cfg.needs_planner_sam()
    need_planner_vlm = cfg.needs_planner_vlm() and not need_vp

    total_ports = int(need_policy) + (2 if need_vp else 0) + int(need_planner_sam) + int(need_planner_vlm)
    allocated = list(ports) if ports is not None else allocate_ports(total_ports)
    if len(allocated) < total_ports:
        raise ValueError(f"Need {total_ports} ports, got {len(allocated)}")

    it = iter(allocated)
    ep = ServerEndpoints()
    specs: list[ServerSpec] = []

    if need_policy:
        ep.policy_port = next(it)
        if cfg.policy.kind == "mimic":
            cmd = [
                machine.mimic_python,
                "-m",
                "vpvla.services.mimic_video",
                "--checkpoints",
                machine.mimic_checkpoints,
                "--port",
                str(ep.policy_port),
                *cfg.policy.policy_extra_args,
            ]
        else:
            ckpt = cfg.policy.ckpt_path or machine.default_ckpt
            fast_args = ["--attn", "sdpa", "--compile"] if cfg.policy.fast else []
            cmd = [
                machine.starvla_python,
                str(REPO_ROOT / "deployment" / "model_server" / "server_policy.py"),
                "--ckpt_path",
                ckpt,
                "--port",
                str(ep.policy_port),
                "--use_bf16",
                *fast_args,
                *cfg.policy.policy_extra_args,
            ]
        specs.append(ServerSpec("policy", ep.policy_port, cmd, log_dir / "policy.log"))

    if need_vp:
        ep.vp_sam_port = next(it)
        ep.vp_vlm_port = next(it)
        sam_fast = ["--tf32"] if cfg.policy.fast else []
        vlm_fast = ["--attn", "sdpa", "--seed-per-query", "--compile"] if cfg.policy.fast else []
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
                    *sam_fast,
                    *cfg.policy.sam_extra_args,
                ],
                log_dir / "vp_sam31.log",
            )
        )
        specs.append(
            ServerSpec(
                "vp_vlm",
                ep.vp_vlm_port,
                [
                    machine.sam31_python,
                    "-m",
                    "vpvla.services.vlm",
                    "--port",
                    str(ep.vp_vlm_port),
                    *vlm_fast,
                    *vlm_seed,
                    *cfg.policy.vlm_extra_args,
                ],
                log_dir / "vp_vlm.log",
            )
        )

    if need_planner_sam:
        ep.planner_sam_port = next(it)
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
                    *cfg.planner.sam_extra_args,
                ],
                log_dir / "planner_sam31.log",
            )
        )

    if cfg.needs_planner_vlm():
        if need_vp:
            ep.planner_vlm_port = ep.vp_vlm_port
        else:
            ep.planner_vlm_port = next(it)
            specs.append(
                ServerSpec(
                    "planner_vlm",
                    ep.planner_vlm_port,
                    [
                        machine.sam31_python,
                        "-m",
                        "vpvla.services.vlm",
                        "--port",
                        str(ep.planner_vlm_port),
                        "--attn",
                        "sdpa",
                        "--seed-per-query",
                        "--compile",
                    ],
                    log_dir / "planner_vlm.log",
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
        self.endpoints, self.specs = build_server_plan(cfg, machine, self.log_dir)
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
                wait_port(spec.port, proc=proc)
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

    def __enter__(self) -> ServerEndpoints:
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()
