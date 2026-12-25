"""Inspect the Python packages actually selected for each YiLab service. No GPU imports."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vpvla.machine import Machine
from vpvla.store import file_digest

ROLES = ("simpler", "starvla", "sam31", "vlm", "mimic")
PACKAGES = (
    "accelerate",
    "diffusers",
    "einops",
    "flash-attn",
    "gymnasium",
    "huggingface-hub",
    "lerobot",
    "mplib",
    "msgpack",
    "numpy",
    "numpy-quaternion",
    "omegaconf",
    "opencv-python",
    "opencv-python-headless",
    "pillow",
    "safetensors",
    "sam3",
    "sapien",
    "scipy",
    "timm",
    "tokenizers",
    "torch",
    "torchvision",
    "transformers",
    "triton",
    "websockets",
    "xformers",
    "nvidia-cudnn-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cuda-runtime-cu12",
)

# Read distribution metadata in the owning interpreter. Never dump an environment,
# pip configuration, local paths, or direct URLs into a public run record.
INSPECT = """
import importlib.metadata as metadata
import json, platform, sys
result = {"python": platform.python_version(), "implementation": platform.python_implementation(),
          "architecture": platform.machine(), "system": platform.system()}
for name in sys.argv[1:]:
    try:
        result[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        pass
print(json.dumps(result,sort_keys=True))
"""


def inspect_python(executable: Path) -> dict[str, str]:
    if not shutil.which(executable):
        return {}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")  # noqa: TID251 - what the inspected interpreter inherits
    process = subprocess.run(
        [executable, "-B", "-c", INSPECT, *PACKAGES], text=True, capture_output=True, env=env, check=True, timeout=45
    )
    return json.loads(process.stdout)


def inventory(machine: Machine, roles=ROLES) -> dict[str, dict[str, str]]:
    """Package versions of each interpreter. The entry of one that does not exist is empty."""
    if not set(roles) <= set(ROLES):
        raise ValueError("Unknown interpreter role")
    commands = {name: machine.python(name) for name in sorted(set(roles))}
    # Do not resolve interpreter symlinks: two venvs may use the same Python binary.
    with ThreadPoolExecutor(max_workers=len(ROLES)) as pool:
        pending = {cmd: pool.submit(inspect_python, cmd) for cmd in set(commands.values())}
        return {role: pending[cmd].result() for role, cmd in commands.items()}


def difference(expected: dict, actual: dict):
    for role in sorted(expected.keys() | actual.keys()):
        left, right = expected.get(role, {}), actual.get(role, {})
        for key in sorted(left.keys() | right.keys()):
            if left.get(key) != right.get(key):
                yield f"{role}.{key}  {left.get(key, 'absent')} -> {right.get(key, 'absent')}"


def verify_inputs(root: Path, manifest: Path) -> None:
    """Check the published files already on disk. Never update caches or download a missing asset."""
    root = root.resolve(strict=True)
    files = json.loads(manifest.read_text())
    if not files or root.stat().st_uid != os.getuid():
        raise ValueError("Need an owned base directory and a nonempty input list")
    issues = []
    for name, expected in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a relative asset name: {name}")
        p = (root / relative).resolve()
        if not p.is_relative_to(root) or not p.is_file() or p.stat().st_uid != os.getuid():
            issues.append(f"{name} (missing or outside the account)")
        elif p.stat().st_size != expected["bytes"] or file_digest(p) != expected["sha256"]:
            issues.append(f"{name} (changed)")
    if issues:
        raise ValueError("Model input differences\n" + "\n".join(issues))
    print(
        f"Verified {len(files)} existing model and selector files ({sum(v['bytes'] for v in files.values()):,} bytes)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Compare with a recorded JSON inventory")
    parser.add_argument("--core-versions", type=Path, help="Override the simulator and policy roles together")
    parser.add_argument("--verify-inputs", nargs=2, type=Path, metavar=("ROOT", "MANIFEST"))
    args = parser.parse_args()
    if args.verify_inputs:
        if args.check or args.core_versions:
            parser.error("Check model files and software versions separately")
        verify_inputs(*args.verify_inputs)
        return
    machine = Machine.load()
    if args.core_versions and machine.python("simpler") != machine.python("starvla"):
        parser.error("The combined profile needs one shared simulator and policy interpreter")
    observed = inventory(machine)
    if not args.check:
        print(json.dumps(observed, indent=2, sort_keys=True))
        return
    expected = json.loads(args.check.read_text())
    if args.core_versions:
        expected["simpler"] = expected["starvla"] = json.loads(args.core_versions.read_text())
    changed = list(difference(expected, observed))
    if changed:
        raise SystemExit("Python package differences by service\n" + "\n".join(changed))
    print("Matched Python and selected package versions for " + ", ".join(sorted(observed)) + ".")


if __name__ == "__main__":
    main()
