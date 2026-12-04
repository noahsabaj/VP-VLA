"""NVML per-episode GPU energy measurement and NullController baseline.

Reads NVML's cumulative energy counter (`nvmlDeviceGetTotalEnergyConsumption`, in millijoules)
via `libnvidia-ml.so.1` using ctypes so no extra third-party Python package is required.
Per-episode GPU energy is only clean when `workers=1` and the target GPU runs nothing else.
"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vpvla.controllers.base import Observation, StepAction

GPU_ENV = "ENERGY_GPU"


def _check_nvml(code: int, func_name: str) -> None:
    if code != 0:
        raise RuntimeError(f"NVML {func_name} failed with error code {code}")


class GPUEnergy:
    """Cumulative GPU energy reader (joules) backed by `libnvidia-ml.so.1`."""

    def __init__(self, index: int, lib: Any | None = None) -> None:
        self.index = int(index)
        self._lib = lib if lib is not None else ctypes.CDLL("libnvidia-ml.so.1")
        _check_nvml(self._lib.nvmlInit_v2(), "nvmlInit_v2")
        self._handle = ctypes.c_void_p()
        _check_nvml(
            self._lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(self.index), ctypes.byref(self._handle)),
            "nvmlDeviceGetHandleByIndex_v2",
        )

    def joules(self) -> float:
        """Cumulative GPU energy consumption in joules since driver load."""
        value = ctypes.c_ulonglong()
        _check_nvml(
            self._lib.nvmlDeviceGetTotalEnergyConsumption(self._handle, ctypes.byref(value)),
            "nvmlDeviceGetTotalEnergyConsumption",
        )
        return float(value.value) / 1000.0


def energy_from_env() -> GPUEnergy | None:
    """Construct `GPUEnergy` from `ENERGY_GPU` if set, otherwise return None."""
    raw = os.environ.get(GPU_ENV, "").strip()
    return GPUEnergy(int(raw)) if raw else None


def measure_idle_power(
    counter: GPUEnergy,
    seconds: float,
    *,
    settle: float = 0.0,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Measure mean idle GPU power (W) over `seconds` after optional `settle` delay."""
    if settle > 0.0:
        sleep(settle)
    j0, t0 = counter.joules(), clock()
    sleep(seconds)
    elapsed = clock() - t0
    joules = counter.joules() - j0
    return {
        "gpu": counter.index,
        "seconds": elapsed,
        "joules": joules,
        "watts": joules / elapsed if elapsed > 0 else 0.0,
    }


class NullController:
    """Zero-motion controller for isolating simulator overhead during GPU energy runs."""

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self.instruction = instruction

    def step(self, obs: Observation) -> StepAction:
        from vpvla.controllers.base import GRIPPER_OPEN, StepAction

        return StepAction.hold(GRIPPER_OPEN, terminate=False)

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        return {"mode": "null", "episode_key": getattr(self, "episode_key", "")}
