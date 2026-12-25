"""Which module may import which. Without these rules a server or a trainer would need the packages of a launcher."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from helpers import make_manifest, make_spec

from vpvla.codec import dump
from vpvla.spec import Manifest
from vpvla.store import REPO_ROOT

# These load with the standard library alone, because every environment imports them.
STANDARD = {"store", "processes", "gpu_guard", "codec", "spec", "sim.timing", "machine", "provenance"}
# Only `vpvla eval` and `vpvla finetune` import these. They read the environment and the machine file.
LAUNCHER = {"machine", "resolve", "provenance", "environment", "runner.orchestrator", "runner.servers"}
LAUNCHER |= {"training.finetune"}
SHARED = {"store", "processes", "codec", "spec", "sim.timing", "scenes", "policy_io"}
EPISODES = SHARED | {"schema", "services", "controllers"}
# What each module or package may import from vpvla, besides itself. The longest matching name counts.
RULES: dict[str, set[str]] = {
    "store": set(),
    "gpu_guard": set(),
    "codec": set(),
    "sim.timing": set(),
    "processes": {"store"},
    "spec": {"codec"},
    "machine": {"codec", "store"},
    "provenance": {"spec", "store"},
    "environment": {"machine", "store"},
    "scenes": set(),
    "policy_io": {"scenes"},
    "schema": {"codec", "spec", "scenes"},
    "services": SHARED,
    "controllers": EPISODES,
    "sim": EPISODES | {"training.demos"},
    "training": EPISODES | {"sim"},
    "runner.worker": EPISODES | {"sim", "training.demos"},
    "resolve": SHARED | LAUNCHER | {"services"},
    "runner": SHARED | LAUNCHER | {"schema"},
    "training.finetune": SHARED | LAUNCHER,
    "analysis": {"schema", "spec", "codec", "scenes", "controllers"},
    "starVLA": {"policy_io", "store", "processes"},
}
# Packages that only some environments have, or that are slow to load.
HEAVY = {"cv2", "PIL", "scipy", "torch", "transformers", "omegaconf", "sapien", "mplib", "simpler_env", "sam3"}


def owner(name: str, names: set[str]) -> str | None:
    """The longest of `names` that is `name` or a package around it."""
    return max((n for n in names if name == n or name.startswith(f"{n}.")), key=len, default=None)


COMPUTED = "a module by a computed name"


def _called(node: ast.Call) -> list[str]:
    """What importlib.import_module or __import__ gets."""
    if getattr(node.func, "attr", getattr(node.func, "id", "")) not in ("import_module", "__import__"):
        return []
    name = node.args[0] if node.args else None
    absolute = isinstance(name, ast.Constant) and not name.value.startswith(".")
    return [name.value if absolute else COMPUTED]


def imports(root: Path) -> Iterator[tuple[str, str, bool]]:
    """Each import of vpvla and starVLA: the module, without `vpvla.`, what it names, and whether that is at its top."""
    for path in sorted([*root.glob("vpvla/**/*.py"), *root.glob("starVLA/**/*.py")]):
        parts = path.relative_to(root).with_suffix("").parts
        package, module = parts[:-1], ".".join(parts).removesuffix(".__init__").removeprefix("vpvla.")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = [*package[: len(package) - node.level + 1]] if node.level else []
                found = [".".join([*base, *filter(None, [node.module]), alias.name]) for alias in node.names]
            elif isinstance(node, ast.Call):
                found = _called(node)
            else:
                continue
            yield from ((module, name, node in tree.body) for name in found)


def violations(root: Path) -> list[str]:
    found = []
    for module, name, at_top in imports(root):
        top, _, inside = name.partition(".")
        rule = owner("starVLA" if module.startswith("starVLA") else module, RULES.keys())
        if module != "__main__" and top == "vpvla" and not (rule and owner(inside, RULES[rule] | {rule})):
            found.append(f"{module} may not import {name}")
        if name == COMPUTED:
            found.append(f"{module} may not import {name}")
        elif module in STANDARD and top not in {*sys.stdlib_module_names, "vpvla"}:
            found.append(f"{module} may not import {name}, which is not in the standard library")
        if at_top and not module.startswith("starVLA") and top in HEAVY:
            found.append(f"{module} may import {name} only inside a function")
    return found


def test_modules_import_only_what_they_may() -> None:
    assert violations(REPO_ROOT) == []


@pytest.mark.parametrize(
    ("file", "text", "message"),
    [
        ("vpvla/services/sam31.py", "from vpvla.machine import Machine", "services.sam31 may not import vpvla.machine"),
        (
            "vpvla/runner/worker.py",
            "def f():\n    from vpvla import resolve",
            "runner.worker may not import vpvla.resolve",
        ),
        ("vpvla/controllers/planner.py", "import vpvla.environment", "controllers.planner may not import vpvla.env"),
        (
            "vpvla/runner/worker.py",
            "from .servers import child_env",
            "runner.worker may not import vpvla.runner.servers",
        ),
        (
            "starVLA/training/train.py",
            "from vpvla.spec import TrainSpec",
            "starVLA.training.train may not import vpvla.s",
        ),
        (
            "vpvla/services/depth.py",
            "import importlib\ndef main():\n    importlib.import_module('vpvla.machine').Machine.load()",
            "services.depth may not import vpvla.machine",
        ),
        ("vpvla/runner/worker.py", "x = __import__('vpvla.resolve')", "runner.worker may not import vpvla.resolve"),
        (
            "vpvla/services/vlm.py",
            "from importlib import import_module\nfor x in 'ab':\n    import_module(x)",
            f"services.vlm may not import {COMPUTED}",
        ),
        ("vpvla/scenes/noise.py", "from vpvla.schema import first", "scenes.noise may not import vpvla.schema.first"),
        ("vpvla/codec.py", "import numpy", "codec may not import numpy, which is not in the standard library"),
        ("vpvla/policy_io.py", "import cv2", "policy_io may import cv2 only inside a function"),
        ("vpvla/new.py", "from vpvla import store", "new may not import vpvla.store"),
    ],
)
def test_a_forbidden_import_is_found(tmp_path, file, text, message) -> None:
    (tmp_path / file).parent.mkdir(parents=True)
    (tmp_path / file).write_text(text)
    assert [found[: len(message)] for found in violations(tmp_path)] == [message]


def test_the_base_modules_need_only_the_standard_library(tmp_path) -> None:
    """A server and a worker read their run before they know which packages there are."""
    code = """
import importlib, sys
from pathlib import Path
root, manifest, *modules = sys.argv[1:]
sys.path.insert(0, root)
for name in modules:
    importlib.import_module(f"vpvla.{name}")
from vpvla import codec, spec
for file in sorted(Path(root, "configs").rglob("*.json")):
    kind = spec.TrainSpec if file.parent.name == "finetune" else spec.EvalSpec
    run = codec.decode(kind, codec.read_json(file), Path("/repo"))
    assert codec.decode(kind, codec.encode(kind, run)) == run
codec.load(spec.Manifest, Path(manifest))
"""
    manifest = tmp_path / "run.json"
    manifest.write_text(dump(Manifest, make_manifest(make_spec())))
    subprocess.run([sys.executable, "-S", "-c", code, REPO_ROOT, manifest, *STANDARD], check=True, cwd=tmp_path)


def test_a_package_has_nothing_but_its_docstring() -> None:
    """An import in it would run for every module of the package. The registry of tasks is the exception."""
    for path in (REPO_ROOT / "vpvla").rglob("__init__.py"):
        if path.parent.name not in ("vpvla", "scenes"):
            assert len(ast.parse(path.read_text(encoding="utf-8")).body) == 1, path
