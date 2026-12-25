"""Every command, link and anchor in the documentation.

The write-ups below experiments/ and paper/ name commands of their pinned commits, so only their links are checked.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
from helpers import make_manifest, write_checkpoint, write_run

from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from vpvla.__main__ import build_parser, main
from vpvla.resolve import read_file, read_spec
from vpvla.spec import MeasureEnergy, TrainSpec
from vpvla.store import REPO_ROOT

DOCUMENTS = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
PROGRAM = re.compile(r"(?:python (?:-m )?|scripts/|vpvla )[^\n]*")


def commands(document: Path) -> list[list[str]]:
    """The words of each command of this repository, in a code block or between backticks."""
    text = document.read_text(encoding="utf-8")
    if document.name == "behavior-changes.md":  # the first column of its table has the commands that are gone
        text = re.sub(r"^\| [^|]*\|", "|", text, flags=re.MULTILINE)
    blocks = re.findall(r"^```bash\n(.*?)^```", text, re.MULTILINE | re.DOTALL)
    lines = [line for block in blocks for line in block.replace("\\\n", " ").splitlines()]
    lines += re.findall(r"`([^`\n]+)`", re.sub(r"^```.*?^```", "", text, flags=re.MULTILINE | re.DOTALL))
    found = [PROGRAM.search(re.sub(r"\) \|\| exit 1$", "", line)) for line in lines if not line.startswith("#")]
    return [shlex.split(match[0], comments=True) for match in found if match]


def launches() -> list[tuple[str, str, list[str]]]:
    """Each documented launch: its document, the command of vpvla and the arguments."""
    found = []
    for document in DOCUMENTS:
        for program, *words in commands(document):
            words = words[2:] if words[:2] == ["-m", "vpvla"] else words
            if program in ("python", "vpvla", "scripts/yilab.sh", "scripts/gpu0.sh") and len(words) > 1:
                words = [word for word in words if word != "--core"]
                if words[0] in ("eval", "finetune") and words[1].startswith("configs/"):
                    found.append((document.name, words[0], words[1:]))
    return found


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.name)
def test_every_documented_command_exists(document) -> None:
    for words in commands(document):
        program, *arguments = words
        if program == "python" and arguments[0] == "-m":
            program, *arguments = arguments[1:]
        elif program == "python":
            program, *arguments = arguments
        if program == "vpvla":
            named = [word for word in arguments[:2] if re.fullmatch(r"[a-z-]+", word) and word[0] != "-"]
            with pytest.raises(SystemExit) as shown:
                build_parser().parse_args([*named, "--help"])
            assert shown.value.code == 0, words
            if len(arguments) > len(named):
                build_parser().parse_args(arguments)
            continue
        path = program if "/" in program else f"{program.replace('.', '/')}.py"
        source = (REPO_ROOT / path).read_text(encoding="utf-8")
        if program.endswith("gpu0.sh"):  # its `environment` and `eval` have the options of the program behind them
            source += (REPO_ROOT / "vpvla/environment.py").read_text() + (REPO_ROOT / "vpvla/__main__.py").read_text()
        elif program.endswith("yilab.sh"):
            source += (REPO_ROOT / "vpvla/__main__.py").read_text()
        elif program.startswith("vpvla.services."):
            source += (REPO_ROOT / "vpvla/services/rpc.py").read_text()
        # The first word of these scripts is a mode. The rest are options and their values.
        for word in [word for word in arguments if word.startswith("--")] + arguments[: path.endswith(".sh")]:
            assert re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", source), f"{path} has no {word}: {words}"


@pytest.mark.parametrize(("document", "command", "words"), launches())
def test_every_documented_launch_runs_as_a_preview(document, command, words, tmp_path, monkeypatch, capsys) -> None:
    """Through the real command line, with the data and the checkpoint of a fine-tune in a folder of this test."""
    monkeypatch.chdir(REPO_ROOT)
    for name, value in {"RUNS_DIR": tmp_path / "runs", "CONDA_ENVS_ROOT": tmp_path, "VPVLA_OUTPUT_ROOT": ""}.items():
        monkeypatch.setenv(name, str(value))
    overrides = [words[at + 1] for at, word in enumerate(words) if word == "--set"]
    if command == "eval":
        spec = read_spec(Path(words[0]), overrides)
        if "--resume" in words:
            write_run(tmp_path / "runs" / spec.name, make_manifest(spec), [])
        start = f"DRY RUN: {spec.name} ({type(spec.controller).__name__}) -> {tmp_path}/runs/{spec.name}\n"
    else:
        datasets = [name for mixture in DATASET_NAMED_MIXTURES.values() for name, _ in mixture]
        for path in ("starVLA/bin/accelerate", *(f"{name}/meta/info.json" for name in datasets)):
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).touch()
        for text in (f"ckpt={write_checkpoint(tmp_path / 'parent')}", f"data_root={tmp_path}", f"vp_dir={tmp_path}"):
            words = [*words, "--set", text]
        name = read_file(TrainSpec, Path(words[0]), overrides).name
        start = f"DRY RUN: {name} -> {tmp_path}/runs/{name}\n"
    main([command, *words, *([] if "--dry-run" in words else ["--dry-run"])])
    assert capsys.readouterr().out.startswith(start)


def test_the_documented_launches_show_every_kind_of_run() -> None:
    kinds, options = set(), set()
    for document, command, words in launches():
        kinds |= {document, command}
        options |= {word for word in words if word.startswith("--")}
        if command == "eval":
            spec = read_spec(REPO_ROOT / words[0], [words[at + 1] for at, w in enumerate(words) if w == "--set"])
            kinds.add(type(spec.controller).__name__)
            kinds |= {"noise"} if spec.planner and spec.planner.depth_noise != "none" else set()
            kinds |= {"energy"} if isinstance(spec.execution, MeasureEnergy) else set()
    controllers = {"Planner", "VpVla", "MimicVideo", "EpisodeSelector", "MoveSelector"}
    documents = {"README.md", "yilab.md", "behavior-changes.md"}
    assert kinds == {*documents, "eval", "finetune", "noise", "energy", *controllers}
    assert options == {"--dry-run", "--resume", "--set", "--gpu"}


def test_every_documented_run_file_exists() -> None:
    """In commands, in links, and in the two tables that explain configs/."""
    texts = {document.name: document.read_text(encoding="utf-8") for document in DOCUMENTS}
    named = {name for text in texts.values() for name in re.findall(r"configs/[\w/-]+\.json", text)}
    assert len(named) > 5 and sorted(name for name in named if not (REPO_ROOT / name).is_file()) == []
    for folder, title in (("configs", "Run files"), ("configs/finetune", "Mixture")):
        rows = re.search(rf"^\| {title} \|.*\n\|[-|]+\n((?:\|.*\n)+)", texts["README.md"], re.MULTILINE)[1]
        listed = [name for row in rows.splitlines() for name in re.findall(r"`(\w+)`", row.split("|")[1])]
        assert sorted(listed) == sorted(file.stem for file in (REPO_ROOT / folder).glob("*.json"))


def _anchor(heading: str) -> str:
    """The anchor that GitHub gives a heading."""
    return re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", heading).strip().lower()).replace(" ", "-")


def test_every_link_and_anchor_resolves() -> None:
    documents = [*DOCUMENTS, *(REPO_ROOT / "experiments").rglob("*.md"), *(REPO_ROOT / "paper").rglob("*.md")]
    for document in documents:
        for target in re.findall(r"\]\(([^)\s]+)\)", document.read_text(encoding="utf-8")):
            path, _, anchor = target.partition("#")
            if re.match(r"[a-z]+:", target):
                continue
            file = document.parent / path if path else document
            assert file.exists(), f"{document}: {target}"
            if anchor:
                headings = re.findall(r"^#+ (.*)$", file.read_text(encoding="utf-8"), re.MULTILINE)
                assert anchor in map(_anchor, headings), f"{document}: {target}"
