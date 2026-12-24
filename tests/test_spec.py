"""Run files: what they may say, what stops a launch, and that each option is used by a committed run file."""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import shlex
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import MISSING, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import pytest
from helpers import SPOON_TASK, make_manifest, make_spec, write_run

from vpvla.__main__ import main
from vpvla.codec import SpecError, _classes, _options, _types, decode, dump, encode, load
from vpvla.machine import Machine
from vpvla.resolve import read_spec
from vpvla.scenes import SUITES, suite_tasks
from vpvla.spec import (
    EpisodeSelector,
    EvalSpec,
    IidLayouts,
    Manifest,
    MeasureEnergy,
    MimicVideo,
    MimicWeights,
    MoveSelector,
    PaperLayouts,
    Parallel,
    Planner,
    VpVla,
)
from vpvla.store import REPO_ROOT

CONFIGS = sorted((REPO_ROOT / "configs").glob("*.json"))
CKPT, ASM = Path("/a.pt"), Path("/asm.json")
SELECTOR = EpisodeSelector(planner=Planner(plan="vlm"), policy=VpVla(ckpt=CKPT), model=ASM)


def run_file(folder: Path, spec: EvalSpec) -> Path:
    file = folder / "run.json"
    file.write_text(dump(EvalSpec, spec))
    return file


# ---- The committed run files ------------------------------------------------


@pytest.mark.parametrize("file", CONFIGS, ids=lambda file: file.stem)
def test_a_committed_run_file_reads_back_and_starts(file, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("RUNS_DIR", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # the folder of the caller does not matter
    spec = read_spec(file)
    assert decode(EvalSpec, json.loads(dump(EvalSpec, spec))) == spec and spec.name == file.stem
    main(["eval", str(file), "--dry-run"])
    out = capsys.readouterr().out
    assert out.startswith(f"DRY RUN: {spec.name} ({type(spec.controller).__name__}) -> {tmp_path / spec.name}\n")
    assert not list(tmp_path.iterdir())


def test_defaults_are_those_of_the_recorded_runs() -> None:
    """A run file may leave them out, so another default would silently change every such run."""
    assert make_spec() == EvalSpec(
        name="x",
        controller=Planner(
            plan="rule",
            planning_time=2.0,
            screw_precheck=True,
            depth_noise="none",
            missing_depth="none",
            completion=None,
        ),
        tasks=(SPOON_TASK,),
        layouts=IidLayouts(seed=16, episodes=2),
        instructions="default",
        rgb_noise="none",
        episode_steps=None,
        execution=Parallel(workers=4, spread_tasks=False),
        save_videos=True,
        record_demos=False,
    )
    assert VpVla(ckpt=CKPT) == VpVla(ckpt=CKPT, action_stride=1, aggregation="legacy", sam_refresh_every=1)
    assert MimicVideo() == MimicVideo(weights=None, execute=5, denoising_steps=None)
    assert SELECTOR == replace(SELECTOR, share_first_look=False)
    moves = MoveSelector(planner=SELECTOR.planner, policy=SELECTOR.policy, model=ASM)
    assert moves == replace(moves, prompt="atomic")


# Options that no committed run file uses, with the reason. This list may only shrink.
UNUSED = {
    "EvalSpec.rgb_noise": "the study of camera noise is older than run files",
    "EvalSpec.episode_steps": "the end-to-end runs use it to save time",
}


def _reachable(tp: Any, found: list[type]) -> list[type]:
    for cls in _classes(tp).values():
        if cls not in found:
            found.append(cls)
            for kind in _types(cls).values():
                _reachable(kind, found)
    return found


def unused_options(specs: list[EvalSpec]) -> set[str]:
    """Variants and values of a choice that never occur, and settings with a default that always have one value."""
    values: dict[Any, set[Any]] = defaultdict(set)

    def collect(item: Any) -> None:
        values[type(item)].add("occurs")
        for field in fields(item):
            value = getattr(item, field.name)
            values[type(item), field.name].add(type(value) if is_dataclass(value) else value)
            if is_dataclass(value):
                collect(value)

    for spec in specs:
        collect(spec)
    unused = set()
    for cls in _reachable(EvalSpec, []):
        unused |= {cls.__name__} if not values[cls] else set()
        for field in fields(cls):
            name, seen = f"{cls.__name__}.{field.name}", values[cls, field.name]
            choices = [
                v for kind in _options(_types(cls)[field.name]) if get_origin(kind) is Literal for v in get_args(kind)
            ]
            unused |= {f"{name}={choice}" for choice in choices if choice not in seen}
            unused |= {name} if len(seen) < 2 and field.default is not MISSING else set()
    return unused


def test_every_option_is_used_by_a_committed_run_file() -> None:
    """The other gate, for settings that nobody reads, is in tests/test_runner.py."""
    specs = [load_spec(file) for file in CONFIGS]
    assert unused_options(specs) == UNUSED.keys()
    without = [spec for spec in specs if not isinstance(spec.controller, MoveSelector)]
    assert {"MoveSelector", "MoveSelector.prompt=episode"} <= unused_options(without)


def load_spec(file: Path) -> EvalSpec:
    return decode(EvalSpec, json.loads(file.read_text()), REPO_ROOT)


# ---- What a run file may say ------------------------------------------------


def _nodes(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield path, key
            yield from _nodes(item, (*path, key))


def test_every_wrong_name_and_type_is_refused_by_its_place() -> None:
    tried = 0
    for file in CONFIGS:
        full = encode(EvalSpec, load_spec(file))
        for path, key in list(_nodes(full)):
            for wrong in ("name", "type", [[]], {"kind": "Nothing"}):
                data = copy.deepcopy(full)
                part = data
                for name in path:
                    part = part[name]
                if wrong == "name":
                    part[key + "s"] = part.pop(key)
                elif wrong == "type":
                    part[key] = 3 if isinstance(part[key], str) else "?"
                else:
                    part[key] = wrong
                with pytest.raises(SpecError) as error:
                    decode(EvalSpec, data, at="a.json")
                message = str(error.value)
                assert message.startswith("a.json: ") and (key in message or path[-1] in message), message
                tried += 1
    assert tried > 1500


@pytest.mark.parametrize(
    ("controller", "assignment", "message"),
    [
        # A wrong name, or a right one in the wrong place
        (SELECTOR, "controller.planner.depht_noise=harsh", "Did you mean controller.planner.depth_noise?"),
        (SELECTOR, "controller.planning_time=1", "Did you mean controller.planner.planning_time?"),
        (SELECTOR, "action_stride=2", "Did you mean controller.policy.action_stride?"),
        (Planner(plan="rule"), "controller.planner.plan=vlm", "Did you mean controller.plan?"),
        (Planner(plan="rule"), "workers=1", "Did you mean execution.workers?"),
        (Planner(plan="rule"), "episodes=4", "Did you mean layouts.episodes?"),
        (Planner(plan="rule"), "save_video=false", "Did you mean save_videos?"),
        # A setting of another variant
        (Planner(plan="rule"), "controller.action_stride=2", "It is a setting of VpVla"),
        (VpVla(ckpt=CKPT), "controller.depth_noise=harsh", "It is a setting of Planner"),
        (MimicVideo(), "controller.sam_refresh_every=2", "It is a setting of VpVla"),
        (SELECTOR, "controller.prompt=episode", "It is a setting of MoveSelector"),
        (Planner(plan="rule"), "gpu=1", "There is no gpu. Known: name, controller, tasks, layouts,"),
        (Planner(plan="rule"), "name.x=1", "There is no name.x. Known: name,"),
        (Planner(plan="rule"), "controller.kind=VpVla", "Set the whole object: controller='{\"kind\": ...}'"),
        # A wrong value
        (Planner(plan="rule"), "name", "Expected PATH=VALUE, not 'name'"),
        (Planner(plan="rule"), "save_videos=yes", 'save_videos must be true or false, not "yes"'),
        (Planner(plan="rule"), "layouts.seed=1.5", 'layouts.seed must be a whole number, not "1.5"'),
        (Planner(plan="rule"), "controller.planning_time=fast", 'controller.planning_time must be a number, not "fast"'),
        (
            Planner(plan="rule"),
            "controller.planning_time=inf",
            "controller.planning_time must be a number, not Infinity",
        ),
        (Planner(plan="rule"), "controller.plan=llm", 'controller.plan must be one of rule, vlm, not "llm"'),
        (Planner(plan="rule"), "episode_steps=many", 'episode_steps must be a whole number or null, not "many"'),
        (VpVla(ckpt=CKPT), "controller.ckpt=", 'controller.ckpt must be a path, not ""'),
        (Planner(plan="rule"), "layouts=paper", "layouts must be an object with kind PaperLayouts or IidLayouts, not"),
        (Planner(plan="rule"), 'controller={"plan": "rule"}', "controller.kind must be one of Planner, VpVla,"),
        (Planner(plan="rule"), 'controller={"kind": "VpVla"}', "VpVla needs controller.ckpt"),
        (Planner(plan="rule"), 'controller={"kind": "VpVla", "cktp": "a"}', "Did you mean controller.ckpt?"),
    ],
)
def test_a_wrong_setting_is_named_with_the_closest_one(tmp_path, capsys, controller, assignment, message) -> None:
    file = run_file(tmp_path, make_spec(controller))
    with pytest.raises(SystemExit) as stopped:
        main(["eval", str(file), "--set", assignment, "--dry-run"])
    assert message in stopped.value.code and stopped.value.code.startswith("vpvla eval: ")
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "Cannot read {file}: No such file or directory"),
        ('{"name": "x",}', "{file} is not a valid JSON file: Expecting property name enclosed in double quotes: line 1"),
        ("name: x", "{file} is not a valid JSON file: Expecting value: line 1 column 1"),
        ('{"name": "a", "name": "b"}', "{file} is not a valid JSON file: name is given twice"),
        ("[]", "{file}: the file must be an object, not []"),
        ("{}", "{file}: EvalSpec needs name, controller, tasks, layouts"),
    ],
)
def test_a_wrong_file_is_named(tmp_path, text, message) -> None:
    file = tmp_path / "run.json"
    if text is not None:
        file.write_text(text)
    with pytest.raises(SpecError) as error:
        read_spec(file)
    assert str(error.value).startswith(message.format(file=file))


def test_overrides_are_read_by_the_type_of_their_setting(tmp_path) -> None:
    file = run_file(tmp_path, make_spec(Planner(plan="vlm", completion="target_plane"), episode_steps=5))
    text = file.read_text()

    def controller(*assignments: str) -> Any:
        return read_spec(file, assignments).controller

    assert read_spec(file, ["name=001"]).name == "001" and read_spec(file, ["name=null"]).name == "null"
    assert read_spec(file, ["episode_steps=null"]).episode_steps is None
    assert read_spec(file, ["save_videos=false"]).save_videos is False
    assert controller("controller.planning_time=.5").planning_time == 0.5
    assert controller("controller.planning_time=3").planning_time == 3.0
    assert controller("controller.completion=null").completion is None
    for tasks in (f"{SPOON_TASK},CarrotOnNearPlate-v0", f'["{SPOON_TASK}", "CarrotOnNearPlate-v0"]'):
        assert read_spec(file, [f"tasks={tasks}"]).tasks == (SPOON_TASK, "CarrotOnNearPlate-v0")
    assert read_spec(file, ["tasks=harder, simpler"]).tasks == suite_tasks("harder") + suite_tasks("simpler")
    assert file.read_text() == text
    # Settings that keep their default can be missing from the file, also inside an object that is missing.
    plain = json.loads(text)
    del plain["execution"]
    file.write_text(json.dumps(plain))
    assert read_spec(file, ["execution.spread_tasks=true"]).execution == Parallel(spread_tasks=True)
    # The last of two values for one setting counts, and an object comes before the settings in it.
    assert read_spec(file, ["layouts.seed=1", "layouts.seed=2"]).layouts == IidLayouts(seed=2, episodes=2)
    layouts = 'layouts={"kind": "IidLayouts", "seed": 5, "episodes": 9}'
    for order in (1, -1):
        assert read_spec(file, ["layouts.seed=7", layouts][::order]).layouts == IidLayouts(seed=7, episodes=9)


def test_paths_start_at_the_repository_in_a_file_and_at_the_current_folder_in_an_override(tmp_path, monkeypatch) -> None:
    spec = make_spec(MoveSelector(planner=Planner(plan="vlm"), policy=VpVla(ckpt=CKPT), model=ASM))
    data = json.loads(run_file(tmp_path, spec).read_text())
    data["controller"]["policy"]["ckpt"], data["controller"]["model"] = "models/a.pt", "~/asm.json"
    file = tmp_path / "relative.json"
    file.write_text(json.dumps(data))
    monkeypatch.chdir(tmp_path)
    controller = read_spec(file).controller
    assert (controller.policy.ckpt, controller.model) == (REPO_ROOT / "models/a.pt", Path.home() / "asm.json")
    here = Path.cwd()
    controller = read_spec(file, ["controller.model=b.json", "controller.policy.ckpt=/abs/c.pt"]).controller
    assert (controller.policy.ckpt, controller.model) == (Path("/abs/c.pt"), here / "b.json")
    weights = {"experiment": "e", "action_model": "own/a.pt", "stats": "~/s.json"}
    whole = json.dumps({"kind": "MimicVideo", "weights": weights})
    own = read_spec(file, [f"controller={whole}"]).controller.weights
    assert own == MimicWeights(experiment="e", action_model=here / "own/a.pt", stats=Path.home() / "s.json")
    # run.json has absolute paths only, so its readers need no folder.
    with pytest.raises(SpecError, match=r"controller\.policy\.ckpt must be an absolute path, not 'models/a\.pt'"):
        load(EvalSpec, file)


# ---- Rules ------------------------------------------------------------------

LOST = {"missing_depth": "target_mixed_80"}
SECOND = Planner(plan="vlm", completion="second_view", **LOST)
NOVEL = {"tasks": suite_tasks("novel")}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (make_spec(tasks=("Nowhere-v0",)), "tasks has no 'Nowhere-v0'. Known: simpler, harder, novel, choice, PutSpoon"),
        (make_spec(tasks=()), "tasks must name at least one task"),
        (make_spec(tasks=(SPOON_TASK, SPOON_TASK)), "and each only once"),
        (make_spec(tasks=("simpler", SPOON_TASK)), "and each only once"),
        (make_spec(name=" "), "name must be a folder below the runs folder, not ' '"),
        (make_spec(name="../x"), "name must be a folder below the runs folder, not '../x'"),
        (make_spec(name="/x"), "name must be a folder below the runs folder, not '/x'"),
        (make_spec(name="."), "name must be a folder below the runs folder, not '.'"),
        (make_spec(layouts=PaperLayouts(), **NOVEL), "layouts cannot be PaperLayouts, which do not exist for Novel"),
        (make_spec(instructions="polite"), "instructions has no 'polite'. Known: default, "),
        (make_spec(instructions="synonyms", **NOVEL), "instructions='synonyms' has no text for Novel"),
        (make_spec(rgb_noise="loud"), "rgb_noise has no 'loud'. Known: none, realistic, harsh"),
        (make_spec(Planner(plan="rule", depth_noise="x")), "controller.depth_noise has no 'x'. Known: none, "),
        (
            make_spec(replace(SELECTOR, planner=Planner(plan="vlm", missing_depth="x"))),
            "controller.planner.missing_depth has",
        ),
        (
            make_spec(replace(SECOND, missing_depth="none")),
            "completion='second_view' needs a Planner run with missing_depth",
        ),
        (
            make_spec(replace(SECOND, depth_noise="harsh")),
            "completion='second_view' needs a Planner run with missing_depth",
        ),
        (
            make_spec(replace(SELECTOR, planner=SECOND)),
            "completion='second_view' needs a Planner run with missing_depth",
        ),
        (make_spec(VpVla(ckpt=CKPT, action_stride=8, aggregation="aligned")), "aggregation='aligned' averages 7 steps"),
        (make_spec(VpVla(ckpt=CKPT, action_stride=8, aggregation="gripper")), "aggregation='gripper' averages 7 steps"),
        (
            make_spec(replace(SELECTOR, planner=Planner(plan="rule"), share_first_look=True)),
            "it needs plan='vlm' and a VpVla",
        ),
        (
            make_spec(replace(SELECTOR, policy=MimicVideo(), share_first_look=True)),
            "it needs plan='vlm' and a VpVla policy",
        ),
    ],
)
def test_a_run_that_breaks_a_rule_is_refused(tmp_path, spec, message) -> None:
    with pytest.raises(SpecError, match=re.escape(message)):
        read_spec(run_file(tmp_path, spec))


@pytest.mark.parametrize(
    "spec",
    [
        make_spec(SECOND),
        make_spec(VpVla(ckpt=CKPT, action_stride=7, aggregation="aligned")),
        make_spec(VpVla(ckpt=CKPT, action_stride=8, aggregation="direct")),
        make_spec(replace(SELECTOR, share_first_look=True)),
        make_spec(replace(SELECTOR, policy=MimicVideo())),
        make_spec(tasks=tuple(SUITES)),
        make_spec(name="study/part one"),
        make_spec(instructions="synonyms", layouts=PaperLayouts()),
        make_spec(Planner(plan="vlm", depth_noise="harsh", missing_depth="target"), execution=MeasureEnergy()),
    ],
)
def test_a_run_beside_each_rule_is_accepted(tmp_path, spec) -> None:
    tasks = tuple(task for name in spec.tasks for task in SUITES.get(name, (name,)))
    assert read_spec(run_file(tmp_path, spec)) == replace(spec, tasks=tasks)


@pytest.mark.parametrize(
    ("controller", "setting"),
    [
        (Planner(plan="rule"), "controller.planning_time"),
        (VpVla(ckpt=CKPT), "controller.action_stride"),
        (VpVla(ckpt=CKPT), "controller.sam_refresh_every"),
        (MimicVideo(), "controller.execute"),
        (MimicVideo(), "controller.denoising_steps"),
        (Planner(plan="rule"), "layouts.episodes"),
        (Planner(plan="rule"), "execution.workers"),
        (Planner(plan="rule"), "episode_steps"),
    ],
)
def test_numbers_must_be_positive(tmp_path, controller, setting) -> None:
    file = run_file(tmp_path, make_spec(controller))
    for number in ("0", "-1"):
        with pytest.raises(SpecError, match=rf"{re.escape(setting)} must be positive, got {number}"):
            read_spec(file, [f"{setting}={number}"])
    with pytest.raises(SpecError, match=r"layouts\.seed must not be negative, got -1"):
        read_spec(file, ["layouts.seed=-1"])
    assert read_spec(file, ["layouts.seed=0"]).layouts.seed == 0


def test_combinations_that_cannot_be_written_down() -> None:
    """Rules that are types. Each of these was a check of the old settings."""
    planner, policy = {"plan": "vlm"}, {"kind": "VpVla", "ckpt": "/a.pt"}
    trials = {"name": "x", "tasks": ["simpler"], "layouts": {"kind": "IidLayouts", "seed": 1, "episodes": 1}}
    for change, message in (
        ({"controller": {"kind": "EpisodeSelector", "planner": planner, "policy": policy}}, "needs controller.model"),
        (
            {
                "controller": {
                    "kind": "MoveSelector",
                    "planner": planner,
                    "policy": {"kind": "MimicVideo"},
                    "model": "/m",
                }
            },
            "controller.policy.kind must be one of VpVla, not 'MimicVideo'",
        ),
        (
            {"controller": {"kind": "MimicVideo", "weights": {"experiment": "e"}}},
            "needs controller.weights.action_model",
        ),
        ({"layouts": {"kind": "IidLayouts", "episodes": 1}}, "needs layouts.seed"),
        ({"layouts": {"kind": "PaperLayouts", "episodes": 1}}, "There is no layouts.episodes in this run"),
        ({"execution": {"kind": "MeasureEnergy", "workers": 4}}, "There is no execution.workers in this run"),
    ):
        with pytest.raises(SpecError, match=re.escape(message)):
            decode(EvalSpec, {"controller": {"kind": "Planner", "plan": "rule"}, **trials, **change})


# ---- Who reads what ---------------------------------------------------------


def test_the_base_modules_need_only_the_standard_library(tmp_path) -> None:
    """Every environment imports them, and a server starts before it knows its packages."""
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from vpvla import codec, machine, processes, provenance, spec, store
from vpvla.sim import timing
for file in sorted(Path(sys.argv[1], "configs").glob("*.json")):
    run = codec.decode(spec.EvalSpec, codec.read_json(file), Path("/repo"))
    assert codec.decode(spec.EvalSpec, codec.encode(spec.EvalSpec, run)) == run
codec.load(spec.Manifest, Path(sys.argv[2]))
"""
    manifest = tmp_path / "run.json"
    manifest.write_text(dump(Manifest, make_manifest(make_spec())))
    subprocess.run([sys.executable, "-S", "-c", code, REPO_ROOT, manifest], check=True, cwd=tmp_path)


# Files that may read the environment, with the reason. This list may only shrink.
ENVIRONMENT = {
    "vpvla/machine.py": "where this host keeps things",
    "vpvla/runner/servers.py": "what a child inherits",
    "vpvla/environment.py": "what the inspected interpreters inherit",
    "vpvla/services/mimic_video.py": "the vendor's packages read their arguments from it",
    "vpvla/controllers/motion.py": "the cache folder of the arm, until it moves to the store",
    "starVLA/training/train_starvla_visual_prompt.py": "a switch of the tokenizers",
}
LAUNCHER = {
    "machine",
    "resolve",
    "provenance",
    "environment",
    "runner.orchestrator",
    "runner.servers",
    "training.finetune",
}


def test_only_the_launcher_reads_the_environment_and_the_machine_file() -> None:
    readers, importers = set(), defaultdict(set)
    for file in (*(REPO_ROOT / "vpvla").rglob("*.py"), *(REPO_ROOT / "starVLA").rglob("*.py")):
        name = file.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(ast.parse(file.read_text())):
            names = [getattr(node, key, None) for key in ("attr", "id")] + [a.name for a in getattr(node, "names", [])]
            if {"environ", "environb", "getenv", "getenvb"} & {str(n) for n in names}:
                readers.add(name)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vpvla"):
                found = {f"{node.module}.{alias.name}" for alias in node.names} | {node.module}
                importers[name] |= {module for module in LAUNCHER if f"vpvla.{module}" in found}
    assert readers == ENVIRONMENT.keys()
    launchers = {f"vpvla/{module.replace('.', '/')}.py" for module in LAUNCHER} | {"vpvla/__main__.py"}
    assert {name for name, modules in importers.items() if modules} <= launchers


# ---- The command line -------------------------------------------------------


def documented_commands() -> list[tuple[str, list[str]]]:
    """Every `vpvla eval`, `yilab.sh eval` and `gpu0.sh eval` in the documentation, with its file."""
    found = []
    for path in (REPO_ROOT / "README.md", *(REPO_ROOT / "docs").glob("*.md")):
        text = path.read_text(encoding="utf-8").replace("\\\n", " ")
        for command in re.findall(r"(?:vpvla|yilab\.sh|gpu0\.sh) eval ((?:--core )?configs/[^\n`]*)", text):
            words = shlex.split(command, comments=True)
            found.append((path.name, words[1:] if words[0] == "--core" else words))
    return found


def test_every_documented_evaluation_runs_as_a_preview(tmp_path, monkeypatch) -> None:
    """Through the real command line. A resume finds a run that was stopped."""
    kinds, options = set(), set()
    monkeypatch.chdir(REPO_ROOT)
    for i, (document, words) in enumerate(documented_commands()):
        spec = read_spec(Path(words[0]), [words[at + 1] for at, word in enumerate(words) if word == "--set"])
        folder = tmp_path / str(i) / spec.name
        if "--resume" in words:
            write_run(folder, make_manifest(spec), [])
        command = [sys.executable, "-m", "vpvla", "eval", *words, *([] if "--dry-run" in words else ["--dry-run"])]
        environment = {**os.environ, "RUNS_DIR": str(folder.parent), "VPVLA_OUTPUT_ROOT": ""}
        run = subprocess.run(command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True)
        assert run.returncode == 0, f"{document}: {shlex.join(words)}\n{run.stderr}"
        assert run.stdout.startswith(f"DRY RUN: {spec.name} ({type(spec.controller).__name__}) -> {folder}\n")
        kinds |= {document, type(spec.controller).__name__}
        options |= {word for word in words if word.startswith("--")}
        if spec.planner and spec.planner.depth_noise != "none":
            kinds.add("noise")
    assert kinds == {
        "README.md",
        "yilab.md",
        "noise",
        *(cls.__name__ for cls in get_args(_types(EvalSpec)["controller"])),
    } - {"Idle"}
    assert options == {"--dry-run", "--resume", "--set", "--gpu"}


def test_the_launch_options_reach_the_launcher(tmp_path, monkeypatch) -> None:
    asked: list[Any] = []
    monkeypatch.setattr("vpvla.__main__.run_eval", lambda *args, **options: asked.append((args, options)))
    monkeypatch.setenv("OFF_LIMITS_GPUS", "1")
    monkeypatch.delenv("RUNS_DIR", raising=False)
    machine_file = tmp_path / "machine.json"
    machine_file.write_text('{"runs_dir": "/data/runs"}')
    file = run_file(tmp_path, make_spec())
    main(["eval", str(file)])
    options = ["--gpu", "2", "--resume", "--episode-range", "3", "5", "--dry-run", "--machine-config", str(machine_file)]
    main(["eval", str(file), *options, "--set", "name=a b"])
    machine = Machine.load()
    assert machine.off_limits_gpus == (1,)
    (first, usual), ((spec, own), given) = asked
    assert first == (make_spec(), machine)
    assert usual == {"gpu": 0, "resume": False, "episode_range": None, "dry_run": False}
    assert (spec.name, own) == ("a b", replace(machine, runs_dir=Path("/data/runs")))
    assert given == {"gpu": 2, "resume": True, "episode_range": (3, 5), "dry_run": True}


@pytest.mark.parametrize("option", ["--name=x", "--controller=planner", "--dry", "--config=a.json", "--workers=2"])
def test_there_are_no_other_options(tmp_path, capsys, option) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["eval", str(run_file(tmp_path, make_spec())), "--dry-run", option])
    assert stopped.value.code == 2 and f"unrecognized arguments: {option}" in capsys.readouterr().err
