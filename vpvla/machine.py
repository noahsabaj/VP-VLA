"""Where this host keeps its interpreters, the simulator, model files and runs. Only launchers read it."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from vpvla.codec import SpecError, decode, override, read_json
from vpvla.store import REPO_ROOT

# Environment variables that are not the upper-case name of their setting.
_VARIABLES = {
    "output_root": "VPVLA_OUTPUT_ROOT",
    "depth_bank": "VPVLA_DEPTH_BANK",
    "store": "VPVLA_STORE",
}


@dataclass(frozen=True, kw_only=True)
class Machine:
    """Machine file of JSON. An environment variable overrides its key, and a relative path starts at the repository."""

    conda_envs_root: Path = Path.home() / "miniconda3" / "envs"
    simpler_python: Path | None = None
    starvla_python: Path | None = None
    sam31_python: Path | None = None
    vlm_python: Path | None = None
    mimic_python: Path | None = None
    simplerenv_path: Path = Path.home() / "Development" / "SimplerEnv"
    mimic_checkpoints: Path | None = None
    sam31_checkpoint: Path | None = None  # None takes the pinned revision from hf_home
    depth_bank: Path | None = None
    hf_home: Path = Path.home() / ".cache" / "huggingface"
    store: Path = Path.home() / ".cache" / "vpvla"  # derived data, safe to delete while nothing runs
    runs_dir: Path = REPO_ROOT / "runs"
    output_root: Path | None = None  # every run must stay below it
    off_limits_gpus: tuple[int, ...] = ()

    @classmethod
    def load(cls, file: Path | None = None, env: Mapping[str, str] = os.environ) -> Machine:  # noqa: TID251 - its place
        file = file or (Path(env["VPVLA_MACHINE_CONFIG"]) if env.get("VPVLA_MACHINE_CONFIG") else None)
        data = read_json(file) if file else {}
        if cache := env.get("XDG_CACHE_HOME"):  # as huggingface_hub does it. The home disk of the lab is small
            data = {"hf_home": f"{cache}/huggingface", "store": f"{cache}/vpvla", **data}
        for setting in fields(cls):
            if text := env.get(_VARIABLES.get(setting.name, setting.name.upper())):
                override(cls, data, f"{setting.name}={text}", REPO_ROOT)
        return decode(cls, data, REPO_ROOT, at=str(file or "environment"))

    def python(self, role: str) -> Path:
        """Interpreter of one environment, by default the conda environment of that name."""
        names = {"simpler": "simpler_env", "starvla": "starVLA", "vlm": "sam3"}
        return getattr(self, f"{role}_python") or self.conda_envs_root / names.get(role, role) / "bin" / "python"

    def run_dir(self, name: str) -> Path:
        folder = (self.runs_dir / name).resolve()
        if self.output_root and self.output_root.resolve() not in folder.parents:
            raise SpecError(f"Choose a run directory below {self.output_root}")
        return folder

    def check_gpu(self, gpu: int) -> None:
        if gpu < 0 or gpu in self.off_limits_gpus:
            raise SpecError(f"GPU {gpu} is unavailable or off limits")
