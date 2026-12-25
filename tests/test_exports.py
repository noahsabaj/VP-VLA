"""Everything that both exporters write for three recorded demonstrations, compared with tests/golden/exports.json.

After an intended change of an export, write the file again from the repository's root and review its diff:

    PYTHONPATH=tests python -m tests.test_exports
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from helpers import make_frame
from test_end_to_end import GOLDEN, differences, rounded

from vpvla.controllers.base import GRIPPER_CLOSED, GRIPPER_OPEN, StepAction
from vpvla.training.demos import DemoRecorder, discover_demos, filter_demos
from vpvla.training.export_lerobot import export_lerobot
from vpvla.training.export_mimic import HEIGHT, WIDTH, export_mimic

SPOON, TOWEL = "bridge_spoon_generated_modified", "table_cloth_generated_shorter"
CARROT, PLATE = "bridge_carrot_generated_modified", "bridge_plate_objaverse_larger"
BLOCK = 40  # an object covers one block of pixels, and its place in the picture follows its x and y


def _record(
    root: Path, key: str, instruction: str, objects: list[str], goals: list, *, grips: str, carried: str
) -> None:
    """One letter per step: `grips` is o (open) or c (closed), and `carried` names the moving object or none (-)."""
    pictures = []
    recorder = DemoRecorder(root, write_video=lambda path, frames, fps: pictures.append((Path(path), frames)))
    recorder.start(key, env_name=key.split("/")[0], objects=objects, goals=goals)
    places = np.array([[0.05 + 0.1 * i, 0.05 + 0.05 * i, 0.02] for i in range(len(objects))])
    action = None
    for step, (grip, moving) in enumerate(zip(grips, carried, strict=True)):
        if moving != "-":
            places[int(moving)] += (0.02, 0.01, 0.0)
        half_turn = 0.02 * step
        frame = make_frame(
            step,
            last=action,
            ee_xyz=(0.2 + 0.01 * step, 0.0, 0.1),
            ee_quat=(np.cos(half_turn), 0.0, 0.0, np.sin(half_turn)),
            fingers=0.025 if grip == "c" else 0.037,
        )
        action = StepAction(
            world_vector=np.array([0.02, 0.01, -0.001 * step]),
            rot_axangle=np.array([0.0, 0.1 * (step % 3), 0.05]),
            gripper=GRIPPER_CLOSED if grip == "c" else GRIPPER_OPEN,
        )
        numbers = np.zeros((HEIGHT, WIDTH), np.uint8)
        for i, (x, y, _) in enumerate(places):
            if step % 7 != i:  # each object is hidden now and then
                row, column = round(1000 * y), round(1000 * x)
                numbers[row : row + BLOCK, column : column + BLOCK] = i + 1
        recorder.add(
            replace(frame, rgb=np.full((HEIGHT, WIDTH, 3), 8 * step, np.uint8)),
            action,
            instruction,
            object_map=numbers,
            object_xyz=places,
        )
    recorder.finish("failed" not in key)
    for path, frames in pictures:
        np.save(path.with_suffix(".npy"), frames[:1])
        path.with_suffix(".npy").rename(path)


def record_demonstrations(root: Path) -> None:
    one, two = "PutCarrotOnPlateInScene-v0/e1/0", "TwoStepSpoonAndCarrot-v0/e1/"
    text = "pick up the carrot and put it on the plate"
    _record(root, one, text, [CARROT, PLATE], [[0, 1]], grips="ooocccccooo", carried="----0000---")
    both, objects = "put the spoon on the towel and the carrot on the plate", [SPOON, TOWEL, CARROT, PLATE]
    # The carrot goes first, against the order of the instruction, and slips once.
    grips, carried = "ooccooooooocccccoooocccccoo", "---2--------2222-----0000--"
    _record(root, two + "0", both, objects, [[0, 1], [2, 3]], grips=grips, carried=carried)
    _record(root, two + "failed", both, objects, [[0, 1], [2, 3]], grips="occo", carried="----")


def described(value: Any, root: Path) -> Any:
    """Text and small arrays as they are, and a digest of large ones.

    Computed numbers need their values, because their last digit depends on the processor.
    """
    if isinstance(value, bytes):
        value = np.frombuffer(value, np.uint8)
    if not isinstance(value, np.ndarray):
        return json.loads(json.dumps(value).replace(str(root), "ROOT"))
    if value.dtype.kind == "U":
        text = str(value)
        return json.loads(text) if text.startswith("[") else text
    if value.size > (4000 if value.dtype.kind == "f" else 400):
        found = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return {"dtype": str(value.dtype), "shape": list(value.shape), "sha256": found}
    return {"dtype": str(value.dtype), "values": value.tolist()}


def export_everything(folder: Path) -> dict[str, Any]:
    root = folder.resolve()
    record_demonstrations(root / "demos")
    entries, _ = filter_demos(discover_demos([root / "demos"]))
    exported: dict[str, Any] = {}

    def published(path: str | Path) -> str:
        """A file is written into `.NAME.<random>`, which becomes `NAME` at the end."""
        folder, *rest = Path(path).relative_to(root).parts
        return "/".join([folder[1:].rpartition(".")[0], *rest])

    def keep_table(path: Path, *columns: Any) -> None:
        names = ("states", "actions", "episode", "first_index", "task_index")
        exported[published(path)] = dict(zip(names, columns, strict=True))

    lerobot = export_lerobot(entries, root / "set", visual_prompts_dir=root / "prompts", parquet_writer=keep_table)
    reworded = export_lerobot(entries[:1], root / "reworded", reword=True, parquet_writer=lambda path, *columns: None)
    mimic = export_mimic(
        entries,
        root / "mimic",
        lambda text: np.full((1, 512, 1024), len(text), np.float32),
        frames_reader=lambda path: np.repeat(np.load(path), len(np.load(path.with_name("episode.npz"))["actions"]), 0),
        saver=lambda data, path: exported.update({published(path): data}),
    )
    for path in sorted((root / "set").rglob("*")) + sorted((root / "reworded/meta").glob("*s.jsonl")):
        if path.suffix in (".json", ".jsonl"):
            text = path.read_text(encoding="utf-8")
            exported[str(path.relative_to(root))] = (
                json.loads(text) if path.suffix == ".json" else [*map(json.loads, text.splitlines())]
            )
        elif path.is_file():
            exported[str(path.relative_to(root))] = path.read_bytes()
    for path in sorted((root / "prompts").rglob("*.npz")):
        with np.load(path) as prompts:
            exported[str(path.relative_to(root))] = dict(prompts)
    files = {
        name: {key: described(item, root) for key, item in value.items()}
        if isinstance(value, dict)
        else described(value, root)
        for name, value in sorted(exported.items())
    }
    return {"lerobot": lerobot, "reworded": reworded, "mimic": mimic, "files": files}


def test_exports_match_their_golden(tmp_path) -> None:
    want = json.loads((GOLDEN / "exports.json").read_text(encoding="utf-8"))
    found = list(differences(want, json.loads(json.dumps(export_everything(tmp_path)))))
    assert not found, "\n".join(found[:40])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        text = json.dumps(rounded(export_everything(Path(folder))), indent=1, ensure_ascii=False)
    (GOLDEN / "exports.json").write_text(text + "\n", encoding="utf-8")
