"""Start the processes of a run and end them with it. Standard library only, so every environment can import it.

Each child reads from a pipe that only its launcher can write to, and nobody ever writes. The kernel closes the pipe
when the launcher ends, also after SIGKILL, and that is the only stop signal: leaving `Processes` closes the same pipes.
"""

from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from vpvla.store import REPO_ROOT

STOP_SECONDS = 10.0
# A server that crashes closes its connections before it has ended, so the workers that it broke can end first.
BLAME_SECONDS = 5.0


def exit_with_launcher() -> None:
    """End this process when its launcher ends. Every entry point that `Processes` starts calls it first.

    Without a pipe as its input it was started by hand, and has no launcher.
    """
    if not stat.S_ISFIFO(os.fstat(0).st_mode):
        return

    def watch() -> None:
        os.read(0, 1)  # not sys.stdin, which a normal exit cannot close while another thread reads it
        # The programs and forks of this process end too. Python's tracker of shared memory ignores SIGTERM, and frees
        # the memory once its process is gone.
        os.killpg(0, signal.SIGTERM)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


class Processes:
    """The children of one launcher. They end when the block is left, however it is left.

    The first child ends last, because it may own what the others use.
    """

    def __init__(self, off_limits_gpus: Iterable[int] = ()) -> None:
        off = ",".join(map(str, off_limits_gpus))
        # Each child restricts itself. The launcher must still see every GPU to tell which ones are forbidden.
        self._guard = [sys.executable, "-m", "vpvla.gpu_guard", off] if off else []
        self._children: dict[str, tuple[subprocess.Popen[bytes], Path]] = {}  # noqa: TID251 - the only owner

    def __enter__(self) -> Processes:
        return self

    def start(
        self, name: str, command: Sequence[str | Path], log: Path, env: Mapping[str, str], pass_fds: Collection[int] = ()
    ) -> None:
        with log.open("wb") as out:
            process = subprocess.Popen(  # noqa: TID251 - the only owner
                [*self._guard, *map(str, command)],
                cwd=REPO_ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
                pass_fds=pass_fds,
                start_new_session=True,  # Ctrl-C and a closed terminal reach only the launcher
            )
        self._children[name] = process, log

    def _ended(self, names: Iterable[str]) -> dict[str, int]:
        return {name: code for name in names if (code := self._children[name][0].poll()) is not None}

    def _fail(self, codes: Mapping[str, int]) -> None:
        raise RuntimeError("; ".join(f"{n} exited with code {c}, see {self._children[n][1]}" for n, c in codes.items()))

    def wait_ready(self, files: Mapping[str, Path], seconds: float) -> None:
        """Wait until each named child has made its file. Fail as soon as one of them ends."""
        deadline = time.monotonic() + seconds
        while True:
            missing = [name for name, file in files.items() if not file.exists()]
            if ended := self._ended(files):
                self._fail(ended)
            if not missing:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"{', '.join(missing)} not ready after {seconds:.0f} s")
            time.sleep(0.1)

    def wait(self, names: Collection[str], needs: Iterable[str] = (), *, echo: bool = False) -> None:
        """Wait until all of `names` have ended. One that fails stops no other, but a lost one of `needs` stops all.

        With `echo`, their new output also goes to the terminal.
        """
        needs, blame = tuple(needs), time.monotonic() + BLAME_SECONDS
        logs = [self._children[name][1].open("rb") for name in names] if echo else []
        while True:
            codes = self._ended(names)
            for log in logs:
                sys.stdout.buffer.write(log.read())
                sys.stdout.flush()
            if len(codes) == len(names) and not any(codes.values()):
                return
            if lost := self._ended(needs):  # the cause, so name it and not the children that it broke
                self._fail(lost)
            if len(codes) < len(names):
                blame = time.monotonic() + BLAME_SECONDS
            elif not needs or time.monotonic() > blame:
                self._fail({name: code for name, code in codes.items() if code})
            time.sleep(0.1)

    def __exit__(self, *_exc: object) -> None:
        names = list(self._children)
        for group in (names[1:], names[:1]):
            for name in group:
                self._children[name][0].stdin.close()
            deadline = time.monotonic() + STOP_SECONDS
            for name in group:
                process, log = self._children[name]
                try:
                    process.wait(max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    print(f"{name} did not end within {STOP_SECONDS:.0f} s and is killed, see {log}", file=sys.stderr)
                    with suppress(PermissionError):  # macOS, when it has just ended
                        os.killpg(process.pid, signal.SIGKILL)
                    with suppress(subprocess.TimeoutExpired):  # it may be stuck in a driver
                        process.wait(5)
