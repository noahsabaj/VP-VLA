"""Landlock off-limits GPU launcher (Linux >= 5.13, standard library only).

Prevents Vulkan/CUDA renderers in SimplerEnv subprocesses from opening forbidden `/dev/nvidia*`
device nodes (where `CUDA_VISIBLE_DEVICES` alone does not stop the NVIDIA Vulkan driver).
"""

from __future__ import annotations

import ctypes
import errno
import os
import posixpath
import re
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence

SETTING = "OFF_LIMITS_GPUS"
SYS_LANDLOCK_CREATE_RULESET = 444
SYS_LANDLOCK_ADD_RULE = 445
SYS_LANDLOCK_RESTRICT_SELF = 446
LANDLOCK_CREATE_RULESET_VERSION = 1
LANDLOCK_RULE_PATH_BENEATH = 1
WRITE_FILE = 1 << 1
READ_FILE = 1 << 2
REFER = 1 << 13  # LANDLOCK_ACCESS_FS_REFER (ABI >= 2): permit cross-dir rename() inside allowed subtrees
PR_SET_NO_NEW_PRIVS = 38
O_PATH = 0o10000000


def off_limits(setting: str) -> tuple[str, ...]:
    parts = [p.strip() for p in setting.split(",") if p.strip()]
    for p in parts:
        if not p.isdigit():
            raise SystemExit(f"{SETTING} must be comma-separated nvidia-smi GPU indices, not {setting!r}")
    if len(set(parts)) != len(parts):
        raise SystemExit(f"{SETTING} names a GPU twice: {setting!r}")
    return tuple(parts)


def gpu_nodes(
    smi: str,
    information: Callable[[str], str],
    off: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Map nvidia-smi indices to (forbidden /dev/nvidia* nodes, allowed /dev/nvidia* nodes)."""
    hidden: list[str] = []
    others: list[str] = []
    seen: set[str] = set()
    for line in smi.splitlines():
        if not line.strip():
            continue
        fields = [s.strip() for s in line.split(",")]
        if len(fields) != 2 or not fields[0].isdigit():
            raise SystemExit(f"nvidia-smi line is not INDEX, PCI ADDRESS: {line!r}")
        index, address = fields[0], fields[1][-12:].lower()
        minor = re.search(r"Device Minor:\s*(\d+)", information(address))
        if minor is None:
            raise SystemExit(f"No Device Minor found for GPU {index} at {address}")
        seen.add(index)
        (hidden if index in off else others).append(f"/dev/nvidia{minor.group(1)}")
    missing = [i for i in off if i not in seen]
    if missing:
        raise SystemExit(f"{SETTING} names GPU {', '.join(missing)}, which nvidia-smi does not list")
    if not others:
        raise SystemExit(f"{SETTING} leaves no available GPU")
    return tuple(hidden), tuple(others)


def allowed(
    hidden: Iterable[str],
    listdir: Callable[[str], list[str]] = os.listdir,
    islink: Callable[[str], bool] = os.path.islink,
) -> list[str]:
    """Return every top-level / parent-directory path to allow in Landlock while excluding `hidden`."""
    hidden_set = {posixpath.normpath(p) for p in hidden}
    for p in hidden_set:
        if not posixpath.isabs(p):
            raise ValueError(f"Not an absolute path: {p}")
    out: list[str] = []

    def walk(folder: str) -> None:
        for entry in sorted(listdir(folder)):
            path = posixpath.join(folder, entry)
            if path in hidden_set or islink(path):
                continue
            if any(h.startswith(path + "/") for h in hidden_set):
                walk(path)
            else:
                out.append(path)

    walk("/")
    return out


class _RulesetAttr(ctypes.Structure):
    _fields_ = (("handled_access_fs", ctypes.c_uint64),)


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = (("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32))


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def landlock_version() -> int:
    if not sys.platform.startswith("linux"):
        return 0
    v = _libc().syscall(
        SYS_LANDLOCK_CREATE_RULESET,
        None,
        ctypes.c_size_t(0),
        ctypes.c_uint32(LANDLOCK_CREATE_RULESET_VERSION),
    )
    return max(int(v), 0)


def _stop(what: str) -> None:
    raise SystemExit(f"gpu_guard: {what}: {os.strerror(ctypes.get_errno())} (command not started)")


def restrict(hidden: Sequence[str], others: Sequence[str] = ()) -> None:
    """Apply irreversible Landlock rules forbidding read/write opens of `hidden` and verify enforcement."""
    ver = landlock_version()
    if ver < 1:
        raise SystemExit("gpu_guard: this kernel has no Landlock support (command not started)")
    libc = _libc()
    resolved_hidden = [os.path.realpath(p) for p in hidden]
    file_access = WRITE_FILE | READ_FILE
    dir_access = file_access | (REFER if ver >= 2 else 0)
    attr = _RulesetAttr(dir_access)
    ruleset = libc.syscall(
        SYS_LANDLOCK_CREATE_RULESET,
        ctypes.byref(attr),
        ctypes.c_size_t(ctypes.sizeof(attr)),
        ctypes.c_uint32(0),
    )
    if ruleset < 0:
        _stop("create ruleset")
    for path in allowed(resolved_hidden):
        try:
            fd = os.open(path, O_PATH | os.O_CLOEXEC)
        except OSError:
            continue
        try:
            # LANDLOCK_ACCESS_FS_REFER is directory-only; passing it on a file/device fd yields EINVAL.
            rule_access = dir_access if os.path.isdir(path) else file_access
            rule = _PathBeneathAttr(rule_access, fd)
            rc = libc.syscall(
                SYS_LANDLOCK_ADD_RULE,
                ctypes.c_int(ruleset),
                ctypes.c_int(LANDLOCK_RULE_PATH_BENEATH),
                ctypes.byref(rule),
                ctypes.c_uint32(0),
            )
            if rc != 0 and ctypes.get_errno() not in (errno.EBADFD, errno.EINVAL):
                _stop(f"add rule for {path}")
        finally:
            os.close(fd)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        _stop("no_new_privs")
    if libc.syscall(SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)) != 0:
        _stop("restrict_self")
    os.close(ruleset)

    for path in resolved_hidden:
        try:
            os.close(os.open(path, os.O_RDONLY))
        except (PermissionError, FileNotFoundError):
            continue
        raise SystemExit(f"gpu_guard: {path} can still be opened (command not started)")
    for path in others:
        try:
            os.close(os.open(path, os.O_RDWR))
        except OSError as exc:
            raise SystemExit(f"gpu_guard: {path} cannot be opened: {exc.strerror} (command not started)") from None


def _read_gpu_info(address: str) -> str:
    path = f"/proc/driver/nvidia/gpus/{address}/information"
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError as exc:
        raise SystemExit(f"gpu_guard: {path}: {exc.strerror} (command not started)") from None


def nodes(setting: str | None = None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    off = off_limits(os.environ.get(SETTING, "") if setting is None else setting)
    if not off:
        raise SystemExit(f"gpu_guard: set {SETTING} to nvidia-smi indices of off-limits GPUs")
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"gpu_guard: nvidia-smi failed: {exc} (command not started)") from None
    return gpu_nodes(smi, _read_gpu_info, off)


def wrap_command(cmd: list[str], python_exe: str, off_limits_gpus: Sequence[int]) -> list[str]:
    """Prefix `cmd` with the Landlock gpu_guard launcher when `off_limits_gpus` is non-empty."""
    if not off_limits_gpus:
        return list(cmd)
    return [python_exe, "-m", "vpvla.runner.gpu_guard", *cmd]


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--":
        args = args[1:]
    if args == ["--check"]:
        print("Landlock version", landlock_version())
        hidden, others = nodes()
        print("forbidden:", *hidden, "| stay open:", *others)
        return
    if not args:
        raise SystemExit("Usage: OFF_LIMITS_GPUS=1 python -m vpvla.runner.gpu_guard [--check | COMMAND ...]")
    restrict(*nodes())
    os.execvp(args[0], args)


if __name__ == "__main__":
    main()
