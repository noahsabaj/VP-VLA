"""Every module of vpvla and starVLA is used by the command line, a server that it starts, or the trainer."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from vpvla.config import REPO_ROOT

PACKAGES = ("vpvla", "starVLA")
ENTRY = "vpvla.__main__"


def _modules(root: Path) -> dict[str, Path]:
    files = {path.relative_to(root).with_suffix(""): path for name in PACKAGES for path in (root / name).rglob("*.py")}
    return {".".join(name.parts).removesuffix(".__init__"): path for name, path in files.items()}


def _named(module: str, path: Path) -> Iterator[str]:
    """What a module imports, and the modules and files that it names in text to start them as a process."""
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parents = package.split(".")[: len(package.split(".")) - node.level + 1] if node.level else []
            base = ".".join([*parents, *([node.module] if node.module else [])])
            yield from (base, *(f"{base}.{alias.name}" for alias in node.names))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value.removesuffix(".py").replace("/", ".")


def unused_modules(root: Path) -> list[str]:
    modules, used, queue = _modules(root), set(), [ENTRY]
    while queue:
        parts = queue.pop().split(".")
        for name in (".".join(parts[: i + 1]) for i in range(len(parts))):  # a package runs before its modules
            if name in modules and name not in used:
                used.add(name)
                queue += _named(name, modules[name])
    return sorted(modules.keys() - used)


def test_every_module_is_used() -> None:
    assert unused_modules(REPO_ROOT) == []


def test_an_unused_module_is_found(tmp_path) -> None:
    for name, text in (
        ("vpvla/__init__.py", ""),
        ("vpvla/__main__.py", "from . import a\nSERVER = ['-m', 'vpvla.server']"),
        ("vpvla/a.py", "TRAINER = 'starVLA/train.py'"),
        ("vpvla/server.py", ""),
        ("vpvla/left.py", "from . import over"),
        ("vpvla/over.py", ""),
        ("starVLA/__init__.py", ""),
        ("starVLA/train.py", ""),
    ):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    assert unused_modules(tmp_path) == ["vpvla.left", "vpvla.over"]
