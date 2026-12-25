"""What training, export and serving share. The digests were computed with the separate functions that this replaced."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from helpers import policy_config

from vpvla import policy_io
from vpvla.policy_io import ACTION, GRIPPER, ActionRange
from vpvla.store import REPO_ROOT

STATISTICS = {"q01": [-0.03, -0.04, -0.04, -0.08, -0.09, -0.2, 0.0], "q99": [0.03, 0.04, 0.04, 0.08, 0.09, 0.2, 1.0]}


def _digest(array) -> str:
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()[:16]


def _overlaps(old: int, new: int) -> np.ndarray:
    """The share of each old pixel in each new one, along one side of a picture."""
    edges, scale = np.arange(old + 1.0), old / new
    low, high = scale * np.arange(new)[:, None], scale * np.arange(1, new + 1)[:, None]
    return (np.minimum(high, edges[1:]) - np.maximum(low, edges[:-1])).clip(0) / scale


def test_it_imports_with_numpy_alone():
    """The simulator, mimic-video, policy-server and training environments have only NumPy in common."""
    code = (
        "import sys\n"
        "class Only:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        top = name.partition('.')[0]\n"
        "        if top not in sys.stdlib_module_names | {'numpy', 'vpvla'}: raise ImportError(name)\n"
        "sys.meta_path.insert(0, Only())\n"
        "import vpvla.policy_io\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, check=True)


def test_text_and_pixels_are_those_of_the_published_checkpoints():
    assert policy_io.PROMPT_PREFIX == (
        "You are given two images: the first is the original robot observation, and the second has "
        "visual prompts overlaid highlighting the target object and target location. "
    )
    frame = np.full((48, 64, 3), 100, np.uint8)
    mask = np.zeros((48, 64), np.uint8)
    mask[18:23, 20:25] = 1
    box = np.array([40, 30, 60, 44], np.float32)
    marked = policy_io.draw_marks(frame, mask, box)
    assert _digest(marked) == "21f81c5f33f18f09"
    np.testing.assert_array_equal(policy_io.draw_marks(frame, np.zeros_like(mask), None), frame)
    training = policy_io.policy_input(frame, marked, "put a on b", policy_io.resize_for_training)
    serving = policy_io.policy_input(frame, marked, "put a on b", policy_io.resize_for_serving)
    assert training["lang"] == serving["lang"] == policy_io.PROMPT_PREFIX + "put a on b"
    for sample, resize in ((training, policy_io.resize_for_training), (serving, policy_io.resize_for_serving)):
        for view, source in zip(sample["image"], (frame, marked), strict=True):  # the original comes first
            np.testing.assert_array_equal(view, resize(source))
    large = np.random.default_rng(0).integers(0, 256, (480, 640, 3), np.uint8)
    bicubic, area = policy_io.resize_for_training(large), policy_io.resize_for_serving(large)
    assert bicubic.size == area.shape[1::-1] == policy_io.IMAGE_SIZE
    assert _digest(bicubic) == "cd2218b7a2f12c10"
    # OpenCV rounds some pixels the other way on another processor, so compare with the exact mean over each area.
    rows, columns = (_overlaps(old, new) for old, new in zip(large.shape[:2], area.shape[:2], strict=True))
    exact = np.einsum("ij,kl,jlc->ikc", rows, columns, large.astype(float), optimize=True)
    assert np.abs(area - exact).max() <= 1 < np.abs(area - np.asarray(bicubic, float)).max()  # different on purpose


def test_serving_undoes_what_a_label_and_its_normalization_do():
    rng = np.random.default_rng(1)
    scale = ActionRange.of(STATISTICS)
    for _ in range(200):
        move, turn, gripper = rng.uniform(-0.03, 0.03, 3), rng.uniform(-0.04, 0.04, 3), rng.choice([-1.0, 1.0])
        label = policy_io.encode_action(move, turn, gripper)
        world_vector, rotvec, command = policy_io.decode_action(scale.unnormalize(scale.normalize(label[None]))[0])
        assert world_vector == pytest.approx(move) and rotvec == pytest.approx(turn) and command == gripper
    predictions = np.array([[2.0, -2, 0, 0, 0, 0, 0.5], [0, 0, 0, 0, 0, 0, 0.49]])
    assert scale.unnormalize(predictions)[:, [0, 1, GRIPPER]].tolist() == [[0.03, -0.04, 1], [0, 0, 0]]


def test_padding_follows_the_kind_of_each_column():
    actions = np.arange(1.0, 22.0).reshape(3, 7)
    chunk = policy_io.action_chunk(actions, 1, 4)
    np.testing.assert_array_equal(chunk[:2], actions[1:])
    np.testing.assert_array_equal(chunk[2:], [[0, 0, 0, 0, 0, 0, 21]] * 2)
    assert [column["absolute"] for column in policy_io.modality()["action"].values()] == [False] * 6 + [True]


def test_other_columns_settings_and_statistics_are_refused(tmp_path):
    path = tmp_path / "modality.json"
    declared = policy_io.modality()
    path.write_text(json.dumps(declared))
    policy_io.check_modality(path)
    del declared["action"]["yaw"]["absolute"]
    path.write_text(json.dumps(declared))
    with pytest.raises(ValueError, match=r"describes action\.yaw as"):
        policy_io.check_modality(path)

    policy_io.check_config(policy_config())
    for name, value in (("feed_both_images", None), ("target_object_prompt_type", "point"), ("image_size", [336, 336])):
        with pytest.raises(ValueError, match=rf"config\.yaml must set datasets\.vla_data\.{name} to .*, not "):
            policy_io.check_config(policy_config({f"datasets.vla_data.{name}": value}))
    with pytest.raises(ValueError, match=r"action_dim to 7, not None"):
        policy_io.check_config({})

    path = policy_io.run_file(tmp_path / "checkpoints/steps_1_pytorch_model.pt", policy_io.STATISTICS_FILE)
    assert path == tmp_path / "dataset_statistics.json"
    action = {**STATISTICS, "mask": [name != "gripper" for name in ACTION]}
    for mask, robot in ((action["mask"], policy_io.ROBOT), ([True] * 7, policy_io.ROBOT), (action["mask"], "oxe_rt1")):
        path.write_text(json.dumps({robot: {"action": {**action, "mask": mask}}}))
        if mask[GRIPPER] or robot != policy_io.ROBOT:
            with pytest.raises((KeyError, ValueError)):
                ActionRange.load(path)
        else:
            np.testing.assert_array_equal(ActionRange.load(path).high, STATISTICS["q99"])


def test_finger_opening_is_clipped_only_in_the_export():
    from vpvla.training.export_mimic import gripper_state_series

    below = policy_io.FINGER_CLOSED / 2
    assert (
        policy_io.finger_opening(policy_io.FINGER_CLOSED) == 0 and policy_io.finger_opening(policy_io.FINGER_OPEN) == 1
    )
    assert policy_io.finger_opening(below) < 0 == gripper_state_series({"fingers": np.full((1, 2), below)})[0][0]
