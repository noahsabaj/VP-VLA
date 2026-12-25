"""Run one evaluation from its run file to the final episode count.

Resolves and checks the inputs, starts the model servers, writes `run.json` and then starts the workers, each with its
own share of the episodes. `--resume` runs the episodes that `episodes.jsonl` does not have yet.

Each launch is an attempt with a folder of its own, logs/attempt_NNN. It holds the resolved run.json that every
process of the launch reads, the episodes of each worker, and the logs.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Collection
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path

from vpvla.codec import SpecError, differences, dump
from vpvla.machine import Machine
from vpvla.processes import Processes
from vpvla.provenance import changed_files, run_lock
from vpvla.resolve import CODE, SIMULATOR, make_manifest, servers
from vpvla.scenes import get_task
from vpvla.schema import EPISODES_FILE, MANIFEST_FILE, load_episodes, read_manifest
from vpvla.spec import EvalSpec, IidLayouts, Manifest, MeasureEnergy, Parallel
from vpvla.store import REPO_ROOT, atomic_write

from .servers import child_env, start_servers

WORKER_STAGGER_SECONDS = 1.5
Item = tuple[str, int]  # task and episode


def episode_count(spec: EvalSpec, task: str) -> int:
    return spec.layouts.episodes if isinstance(spec.layouts, IidLayouts) else get_task(task).fixed_episodes


def pending_items(spec: EvalSpec, episode_range: tuple[int, int] | None, done: Collection[Item]) -> list[Item]:
    """The episodes to run, with the tasks taking turns so that all of them progress."""
    most = max(episode_count(spec, task) for task in spec.tasks)
    start, end = episode_range or (0, most)
    if not 0 <= start < end or start >= most:
        raise SpecError(f"--episode-range needs 0 <= START < END and START below {most}, not {start} {end}")
    ranges = {task: range(start, min(end, episode_count(spec, task))) for task in spec.tasks}
    turns = zip_longest(*([(task, i) for i in ids if (task, i) not in done] for task, ids in ranges.items()))
    return [item for turn in turns for item in turn if item]


def shard_items(items: list[Item], execution: Parallel | MeasureEnergy) -> list[list[Item]]:
    """Balance the episode counts of the workers, and with `spread_tasks` also the episodes of each task."""
    if execution.spread_tasks:
        # The normal order interleaves the tasks. When their number is a multiple of the number of workers, it can send
        # every long episode to one worker. So keep each task together before the workers take turns.
        items = sorted(items, key=lambda item: item[0])
    return [shard for i in range(execution.workers) if (shard := items[i :: execution.workers])]


def finished_items(spec: EvalSpec, run_dir: Path) -> set[Item]:
    layout = (spec.layouts.seed, True) if isinstance(spec.layouts, IidLayouts) else (None, False)
    records = load_episodes(run_dir, allow_missing=True)
    for r in records:
        known = r.task in spec.tasks and 0 <= r.episode_id < episode_count(spec, r.task)
        if not known or (r.layout_seed, r.layout_per_episode) != layout:
            raise SpecError(f"Unexpected episode or layout in {run_dir}: {r.episode_key}")
    return {(r.task, r.episode_id) for r in records}


def drop_cut_records(run_dir: Path) -> None:
    """Remove what a full disk left of a record, so that its episode runs again."""
    path = run_dir / EPISODES_FILE
    whole = []
    lines = path.read_bytes().splitlines(keepends=True) if path.is_file() else []
    for line in lines:
        try:
            json.loads(line)
            whole.append(line)
        except ValueError:
            print(f"Dropped an incomplete record from {path}: {line[:80]!r}")
    if len(whole) < len(lines):
        atomic_write(path, b"".join(whole))


def recorded_run(spec: EvalSpec, run_dir: Path, *, resume: bool) -> Manifest | None:
    """The manifest of a run that this launch would continue."""
    recorded = read_manifest(run_dir)
    if recorded is None:
        if (run_dir / MANIFEST_FILE).exists() or (run_dir / EPISODES_FILE).exists():
            raise SpecError(
                f"{run_dir} has no run.json that this version reads. Continue an older run with the commit in its "
                "run.json, or choose a new name"
            )
        return None
    if not resume:
        raise SpecError(f"{run_dir} already exists. Pass --resume to continue it, or choose a new name")
    _check_same_run(recorded, replace(recorded, spec=spec))  # before any model file is read
    return recorded


def _check_same_run(recorded: Manifest, new: Manifest) -> None:
    if changed := differences(recorded.identity(), new.identity()):
        names = "; ".join(change.removeprefix("spec.") for change in changed)
        raise SpecError(f"Cannot resume with changes: {names}. Undo them, or choose a new name")


def warn_about_changes(machine: Machine) -> None:
    """Say before a new run what `vpvla compare` would say after it."""
    reasons = []
    for root, packages in ((REPO_ROOT, CODE), (machine.simplerenv_path, SIMULATOR)):
        if not root.is_dir():  # a preview needs no simulator, and a run stops without one
            continue
        if (files := changed_files(root, packages)) is None:
            reasons.append(f"git cannot tell the state of {root}")
        elif files:
            more = f" and {len(files) - 3} more" if len(files) > 3 else ""
            reasons.append(f"{root} has uncommitted changes in {', '.join(files[:3])}{more}")
    if reasons:
        reason = "; ".join(reasons)
        print(f"Warning: `vpvla compare` will need --exploratory for this run, because {reason}", file=sys.stderr)


def new_attempt(run_dir: Path) -> Path:
    """Create the next logs/attempt_NNN, so a resumed run keeps the files of the attempt that failed."""
    number = 1
    while (path := run_dir / "logs" / f"attempt_{number:03d}").exists():
        number += 1
    path.mkdir(parents=True)
    return path


def run_eval(
    spec: EvalSpec,
    machine: Machine,
    *,
    gpu: int = 0,
    resume: bool = False,
    episode_range: tuple[int, int] | None = None,
    dry_run: bool = False,
) -> Path:
    """Run the pending episodes, or show them. The run lock is held from the first check to the last."""
    machine.check_gpu(gpu)
    run_dir = machine.run_dir(spec.name)
    if dry_run:
        recorded = recorded_run(spec, run_dir, resume=resume)
        shards = shard_items(pending_items(spec, episode_range, finished_items(spec, run_dir)), spec.execution)
        print(f"DRY RUN: {spec.name} ({type(spec.controller).__name__}) -> {run_dir}")
        print(f"  tasks={len(spec.tasks)} pending_episodes={sum(map(len, shards))} workers={len(shards)} gpu={gpu}")
        limits = [sum(spec.episode_steps or get_task(task).default_steps for task, _ in shard) for shard in shards]
        print(f"  maximum control steps per worker: {limits}")
        print(f"  servers: {', '.join(servers(spec)) or 'none'}")
        if not recorded:
            warn_about_changes(machine)
        return run_dir
    with run_lock(run_dir) as lock:
        recorded = recorded_run(spec, run_dir, resume=resume)
        if recorded:
            drop_cut_records(run_dir)
        items = pending_items(spec, episode_range, finished_items(spec, run_dir))
        if not items:
            print(f"{spec.name}: all episodes already completed in {run_dir}")
            return run_dir
        if not recorded:
            warn_about_changes(machine)
        run = make_manifest(spec, machine, gpu)
        if recorded:
            _check_same_run(recorded, run)
        t0 = time.perf_counter()
        _run_attempt(run, machine, run_dir, items, lock)
        elapsed = time.perf_counter() - t0
        records = load_episodes(run_dir, allow_missing=True)
    if missing := set(items) - {(r.task, r.episode_id) for r in records}:
        raise RuntimeError(f"{len(missing)} requested episodes missing after workers exited: {min(missing)}")
    rate = 100.0 * sum(r.success for r in records) / len(records)
    print(f"DONE {spec.name}: {len(records)} episodes, success={rate:.1f}% ({elapsed:.0f}s) -> {run_dir}")
    return run_dir


def _run_attempt(run: Manifest, machine: Machine, run_dir: Path, items: list[Item], lock: int) -> None:
    attempt, text = new_attempt(run_dir), dump(Manifest, run)
    atomic_write(attempt / MANIFEST_FILE, text)
    with Processes(machine.off_limits_gpus) as children:
        sockets, needed = start_servers(children, run, machine, attempt)
        if not (run_dir / MANIFEST_FILE).exists():  # a launch that never got this far leaves no run behind
            atomic_write(run_dir / MANIFEST_FILE, text)
        env, workers = child_env(run.gpu, worker=True), []
        for i, shard in enumerate(shard_items(items, run.spec.execution)):
            if i:
                time.sleep(WORKER_STAGGER_SECONDS)
            workers.append(name := f"worker_{i}")
            (attempt / f"{name}.json").write_text(json.dumps(shard) + "\n", encoding="utf-8")
            command = [machine.python("simpler"), "-m", "vpvla.runner.worker", "--run", attempt / MANIFEST_FILE]
            command += ["--sockets", sockets, "--items", attempt / f"{name}.json", "--out", run_dir]
            # A worker holds the lock of the run as well, for the moment that it may outlive a killed launcher.
            children.start(name, command, attempt / f"{name}.log", env, pass_fds=(lock,))
        children.wait(workers, needs=needed)
