#!/usr/bin/env python3
"""Check that recorded evidence is unchanged, and rerun finished studies from their pinned commits.

scripts/evidence.py                     Check evidence/INDEX.toml and every recorded file. Needs Git history only.
scripts/evidence.py --verify [STUDY...] The same, then recompute the results of all or some finished studies.
scripts/evidence.py --show STUDY        Print the commits and commands of one study.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
INDEX = "evidence/INDEX.toml"
FOLDERS = ("experiments/", "paper/data/", "docs/runtime/")
CODE = (".py", ".sh", ".ipynb")
LISTS = ("runs_from", "data", "docs", "verify", "run")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def succeeds(*args: str) -> bool:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True).returncode == 0


def blobs(commit: str | None) -> dict[str, str]:
    """Path to blob for the evidence folders, from a commit or from the index of this checkout."""
    if commit:
        lines = (line.split("\t") for line in git("ls-tree", "-r", commit, "--", *FOLDERS).splitlines())
        return {path: meta.split()[2] for meta, path in lines}
    lines = (line.split("\t") for line in git("ls-files", "-s", "--", *FOLDERS).splitlines())
    return {path: meta.split()[1] for meta, path in lines}


def covers(entry: str, path: str) -> bool:
    return path.startswith(entry) if entry.endswith("/") else path == entry


def recorded_lines(text: str) -> list[str]:
    """Lines without link targets, which may move."""
    return [re.sub(r"\]\([^)]*\)", "]()", line).rstrip() for line in text.splitlines()]


def keeps_every_line(old: str, new: str) -> bool:
    lines = iter(recorded_lines(new))
    return all(line in lines for line in recorded_lines(old))


def check(index: dict) -> list[str]:
    studies, kept = index["study"], index["kept"]
    problems = []
    pins = {}
    for name, study in {**studies, "kept": kept}.items():
        for commit in {study["code"], *study.get("runs_from", ())}:
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                problems.append(f"{name}: {commit} is not a full commit")
            elif not succeeds("cat-file", "-e", f"{commit}^{{commit}}"):
                problems.append(f"{name}: commit {commit} is missing. Fetch the full history first")
            elif not succeeds("merge-base", "--is-ancestor", commit, "HEAD"):
                problems.append(f"{name}: commit {commit} is not in the history of this branch")
    if problems:
        return problems

    here = blobs(None)
    changed = git("diff", "--name-only", "--", *FOLDERS).split("\n")[:-1]
    problems += [f"{path}: has uncommitted changes" for path in changed]
    claimed: dict[str, str] = {}
    for name, study in studies.items():
        pending = study["status"] == "pending"
        required = {"title", "status", "code", *LISTS, *(["results"] if pending else [])}
        if study["status"] not in ("finished", "pending") or not required <= study.keys() <= required | {"note"}:
            problems.append(f"{name}: wrong status or fields {sorted(required ^ study.keys())}")
            continue
        there = pins.setdefault(study["code"], blobs(study["code"]))
        for command in study["run"] if pending else ():
            if not any(c[:7] == command.split()[0] for c in (study["code"], *study["runs_from"])):
                problems.append(f"{name}: start with the commit to run it at: {command}")
        for entry in study["data"]:
            paths = {path for path in {*here, *there} if covers(entry, path) and not path.endswith((*CODE, ".md"))}
            if not paths:
                problems.append(f"{name}: no file at {entry}")
            for path in sorted(paths):
                if claimed.setdefault(path, name) != name:
                    problems.append(f"{path}: listed by {claimed[path]} and {name}")
                if here.get(path) != there.get(path):
                    problems.append(f"{path}: differs from {study['code'][:7]}")
        for path in study["docs"]:
            if claimed.setdefault(path, name) != name or path not in here:
                problems.append(f"{path}: missing, or listed twice")
            elif path in there and not keeps_every_line(
                git("cat-file", "blob", there[path]), git("cat-file", "blob", here[path])
            ):
                problems.append(f"{path}: a recorded line was changed or removed since {study['code'][:7]}")
        for entry in study.get("results", ()):
            if any(covers(entry, path) for path in here):
                problems.append(f"{name}: results exist at {entry}. Mark the study as finished")

    there = blobs(kept["code"])
    for path in kept["files"]:
        if here.get(path) is None or here[path] != there.get(path):
            problems.append(f"{path}: kept code differs from {kept['code'][:7]}")
    for path in here:
        if path.endswith(CODE):
            if path not in kept["files"]:
                problems.append(f"{path}: study code belongs in its pinned commit, not here")
        elif path not in claimed:
            problems.append(f"{path}: not listed in {INDEX}")
    return problems


def verify(studies: dict) -> list[str]:
    jobs: dict[tuple[str, str], list[str]] = {}
    for name, study in studies.items():
        if study["status"] == "pending":
            print(f"SKIP {name}: pending, no results yet")
        elif not study["verify"]:
            print(f"SKIP {name}: files checked, no command recomputes them")
        for command in study["verify"] if study["status"] == "finished" else ():
            jobs.setdefault((study["code"], command), []).append(name)
    failed = []
    with tempfile.TemporaryDirectory(prefix="evidence-") as scratch:
        for (commit, command), names in jobs.items():
            tree = Path(scratch) / commit
            if not tree.exists():
                tree.mkdir()
                archive = subprocess.run(["git", "-C", str(ROOT), "archive", commit], check=True, capture_output=True)
                subprocess.run(["tar", "-x", "-C", str(tree)], input=archive.stdout, check=True)
            # The pinned packages must win over an installed vpvla, also for scripts that are started by path.
            env = {"PYTHONPATH": str(tree), "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"}
            env = {**os.environ, **env}  # noqa: TID251 - what the pinned command inherits
            program, *args = shlex.split(command)
            if program != "python":
                raise ValueError(f"Verification commands start with python: {command}")
            result = subprocess.run(
                [sys.executable, *args], cwd=tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            outcome = "FAIL" if result.returncode else "ok  "
            print(f"{outcome} {commit[:7]} {', '.join(names)}: {command}", flush=True)
            if result.returncode:
                print(result.stdout)
                failed.append(command)
    return failed


def show(name: str, study: dict) -> None:
    print(f"{name} ({study['status']}): {study['title']}")
    for path in study["docs"]:
        print(f"  read      {path}")
    for commit in study["runs_from"]:
        print(f"  runs      scripts/yilab.sh pin {commit}")
    print(f"  scoring   scripts/yilab.sh pin {study['code']}")
    for command in (*study["run"], *study["verify"]):
        print(f"            {command}")
    if "note" in study:
        print(f"  note      {study['note']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("studies", nargs="*", metavar="STUDY")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--show", action="store_true")
    args = parser.parse_args()
    index = tomllib.loads((ROOT / INDEX).read_text())
    if unknown := set(args.studies) - index["study"].keys():
        parser.error(f"unknown {sorted(unknown)}. Choose from {', '.join(index['study'])}")
    chosen = {name: s for name, s in index["study"].items() if not args.studies or name in args.studies}
    if args.show:
        for name, study in chosen.items():
            show(name, study)
        return
    if args.studies and not args.verify:
        parser.error("name studies only with --verify or --show")
    if problems := check(index):
        raise SystemExit("\n".join(problems))
    states = [study["status"] for study in index["study"].values()]
    print(f"{states.count('finished')} finished and {states.count('pending')} pending studies match their commits.")
    if args.verify and (failed := verify(chosen)):
        raise SystemExit(f"{len(failed)} of the pinned checks failed.")


if __name__ == "__main__":
    main()
