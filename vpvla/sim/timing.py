"""Per-episode timing of model RPC calls and controller wall/CPU execution."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


class ModelMeter:
    """Accumulates request counts, round-trip seconds per service, and controller CPU/wall seconds."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.seconds: dict[str, float] = {}
        self.controller_seconds: float = 0.0
        self.controller_cpu_seconds: float = 0.0

    def reset(self) -> None:
        self.calls = {}
        self.seconds = {}
        self.controller_seconds = 0.0
        self.controller_cpu_seconds = 0.0

    def record_call(self, kind: str, elapsed: float) -> None:
        self.calls[kind] = self.calls.get(kind, 0) + 1
        self.seconds[kind] = self.seconds.get(kind, 0.0) + elapsed

    @contextmanager
    def call(self, kind: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record_call(kind, time.perf_counter() - t0)

    @contextmanager
    def controller(self) -> Iterator[None]:
        t0, c0 = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            self.controller_seconds += time.perf_counter() - t0
            self.controller_cpu_seconds += time.process_time() - c0

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        return {k: {"calls": self.calls[k], "seconds": self.seconds[k]} for k in sorted(self.calls)}


METER = ModelMeter()
