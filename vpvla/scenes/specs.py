"""Single source of truth for all 21 evaluation tasks, suites, metadata, and layout generators (pure NumPy)."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from itertools import permutations
from typing import Literal

import numpy as np

# Model IDs -------------------------------------------------------------------

SPOON = "bridge_spoon_generated_modified"
TOWEL = "table_cloth_generated_shorter"
CARROT = "bridge_carrot_generated_modified"
PLATE = "bridge_plate_objaverse_larger"
SPONGE = "sponge"
CAN = "opened_coke_can"
EGGPLANT = "eggplant"
GREEN = "green_cube_3cm"
YELLOW = "yellow_cube_3cm"
BASKET = "dummy_sink_target_plane"

PICK_MODELS = (SPONGE, CAN)
MODEL_SCALES: dict[str, float] = {SPONGE: 0.6}

# Geometry constants ----------------------------------------------------------

STEPS = 120
CENTER = np.array([-0.16, 0.0])
CAMERA_XY = np.array([0.147, 0.188])
HALF_EDGES = (0.075, 0.1)
SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
FAR, NEAR = (0, 1), (2, 3)

KITCHEN_YAWS = [(0.0, 0.0, np.pi, 0.0), (np.pi / 2, 0.0, -np.pi / 2, 0.0)]
CARROT_YAWS = (np.pi, -np.pi / 2)

FOOTPRINT: dict[str, tuple[float, float]] = {
    SPOON: (0.14, 0.035),
    TOWEL: (0.1, 0.1),
    CARROT: (0.115, 0.032),
    PLATE: (0.11, 0.11),
}
SIZES: dict[str, tuple[float, float]] = {
    **FOOTPRINT,
    SPONGE: (0.042, 0.06),
    CAN: (0.066, 0.066),
    EGGPLANT: (0.078, 0.037),
    GREEN: (0.03, 0.03),
    YELLOW: (0.03, 0.03),
}

RANDOM_HALF_EDGES = (0.075, 0.09)
JITTER = 0.01
MIN_GAP = 0.02

TURNED_MODELS = (SPOON, CARROT, EGGPLANT, SPONGE, CAN, GREEN, YELLOW)
UPRIGHT = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
WIDE, WIDE_JITTER, DELTA = 0.095, 0.005, 0.035
SINK_START = np.array([-0.105, 0.206])
SINK_SPAN = np.array([0.01, 0.015])
SINK_TURN = np.pi / 4
BASKET_XY = np.array([-0.125, 0.025])
NEARER_BY = 0.02

TABLE_ROBOT_CFG = ("widowx", "bridge_table_1_v1", "bridge_real_eval_1.png", (0.147, 0.028))
SINK_ROBOT_CFG = ("widowx_sink_camera_setup", "bridge_table_1_v2", "bridge_sink.png", (0.127, 0.06))


@dataclass(frozen=True)
class TaskSpec:
    """Complete static specification of one SimplerEnv evaluation task."""

    name: str
    short_name: str
    suite: Literal["simpler", "harder", "novel", "choice"]
    scene_type: Literal["table", "sink"]
    default_steps: int
    default_instruction: str
    custom: bool = False
    scene_group: str = ""
    objects: tuple[str, ...] = ()
    object_names: tuple[str, ...] = ()
    goals: tuple[tuple[int, int, bool], ...] = ()
    logged: tuple[tuple[int, int, bool], ...] = ()
    z_offset: float = 0.02
    fixed_episodes: int | None = 24
    kind: str = ""
    pairing: str = ""

    @property
    def _cfg(self) -> tuple[str, str, str, tuple[float, float]]:
        return SINK_ROBOT_CFG if self.scene_type == "sink" else TABLE_ROBOT_CFG

    @property
    def robot(self) -> str:
        return self._cfg[0]

    @property
    def sim_scene(self) -> str:
        return self._cfg[1]

    @property
    def overlay(self) -> str:
        return self._cfg[2]

    @property
    def robot_init_xy(self) -> tuple[float, float]:
        return self._cfg[3]

    @property
    def has_fixed_layouts(self) -> bool:
        return self.fixed_episodes is not None

    def pair_name(self, pair: tuple[int, int, bool]) -> str:
        return f"{self.object_names[pair[0]]}_on_{self.object_names[pair[1]]}"


def _build_tasks() -> dict[str, TaskSpec]:
    k_objs, k_names = (SPOON, TOWEL, CARROT, PLATE), ("spoon", "towel", "carrot", "plate")
    c_objs, c_names = (CARROT, PLATE, SPOON, TOWEL), ("carrot", "plate", "spoon", "towel")
    tp_objs, tp_names = (CARROT, PLATE, PLATE), ("carrot", "plate", "other_plate")
    specs = [
        # simpler
        TaskSpec("PutSpoonOnTableClothInScene-v0", "Spoon", "simpler", "table", STEPS, "put the spoon on the towel"),
        TaskSpec("PutCarrotOnPlateInScene-v0", "Carrot", "simpler", "table", STEPS, "put carrot on plate"),
        TaskSpec(
            "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
            "Stack",
            "simpler",
            "table",
            STEPS,
            "stack the green block on the yellow block",
        ),
        TaskSpec("PutEggplantInBasketScene-v0", "Eggplant", "simpler", "sink", STEPS, "put eggplant into yellow basket"),
        # harder
        TaskSpec(
            "ClutteredSpoonOnTowel-v0",
            "Cluttered spoon",
            "harder",
            "table",
            STEPS,
            "put the spoon on the towel",
            True,
            "kitchen",
            k_objs,
            k_names,
            ((0, 1, False),),
            fixed_episodes=96,
        ),
        TaskSpec(
            "ClutteredCarrotOnPlate-v0",
            "Cluttered carrot",
            "harder",
            "table",
            STEPS,
            "put carrot on plate",
            True,
            "kitchen",
            c_objs,
            c_names,
            ((0, 1, True),),
            fixed_episodes=96,
        ),
        TaskSpec(
            "TwoStepSpoonAndCarrot-v0",
            "Two-step",
            "harder",
            "table",
            2 * STEPS,
            "put the spoon on the towel and the carrot on the plate",
            True,
            "kitchen",
            k_objs,
            k_names,
            ((0, 1, False), (2, 3, True)),
            fixed_episodes=96,
        ),
        TaskSpec(
            "CarrotOnNearPlate-v0",
            "Near plate",
            "harder",
            "table",
            STEPS,
            "put the carrot on the plate that is closer to the camera",
            True,
            "two_plates",
            tp_objs,
            tp_names,
            ((0, 1, True),),
            ((0, 2, True),),
            fixed_episodes=32,
        ),
        TaskSpec(
            "CarrotOnFarPlate-v0",
            "Far plate",
            "harder",
            "table",
            STEPS,
            "put the carrot on the plate that is farther from the camera",
            True,
            "two_plates",
            tp_objs,
            tp_names,
            ((0, 1, True),),
            ((0, 2, True),),
            fixed_episodes=32,
        ),
        # novel
        TaskSpec(
            "NovelSpongeOnPlate-v0",
            "Sponge",
            "novel",
            "table",
            STEPS,
            "put the sponge on the plate",
            True,
            "novel_table",
            (SPONGE, PLATE, CARROT, TOWEL),
            ("sponge", "plate", "carrot", "towel"),
            ((0, 1, True),),
            fixed_episodes=None,
            kind="new object",
        ),
        TaskSpec(
            "NovelCanOnTowel-v0",
            "Soda can",
            "novel",
            "table",
            STEPS,
            "put the soda can on the towel",
            True,
            "novel_table",
            (CAN, TOWEL, SPOON, PLATE),
            ("can", "towel", "spoon", "plate"),
            ((0, 1, False),),
            fixed_episodes=None,
            kind="new object",
        ),
        TaskSpec(
            "NovelEggplantOnPlate-v0",
            "Eggplant on plate",
            "novel",
            "table",
            STEPS,
            "put the eggplant on the plate",
            True,
            "novel_table",
            (EGGPLANT, PLATE, CARROT, TOWEL),
            ("eggplant", "plate", "carrot", "towel"),
            ((0, 1, True),),
            fixed_episodes=None,
            kind="new pair",
        ),
        TaskSpec(
            "NovelCarrotInBasket-v0",
            "Carrot in basket",
            "novel",
            "sink",
            STEPS,
            "put the carrot into the yellow basket",
            True,
            "novel_sink",
            (CARROT, BASKET),
            ("carrot", "basket"),
            ((0, 1, False),),
            z_offset=0.06,
            fixed_episodes=None,
            kind="new pair",
        ),
        TaskSpec(
            "NovelNotOrangeOnTowel-v0",
            "Not orange",
            "novel",
            "table",
            STEPS,
            "put the vegetable that is not orange on the towel",
            True,
            "novel_table",
            (EGGPLANT, TOWEL, CARROT, PLATE),
            ("eggplant", "towel", "carrot", "plate"),
            ((0, 1, False),),
            ((2, 1, False),),
            fixed_episodes=None,
            kind="reasoning",
        ),
        TaskSpec(
            "NovelCarrotByTowelOnPlate-v0",
            "Carrot by towel",
            "novel",
            "table",
            STEPS,
            "put the carrot that is closer to the towel on the plate",
            True,
            "novel_table",
            (CARROT, PLATE, CARROT, TOWEL),
            ("carrot", "plate", "other_carrot", "towel"),
            ((0, 1, True),),
            ((2, 1, True),),
            fixed_episodes=None,
            kind="reasoning",
        ),
        TaskSpec(
            "NovelStackOnPlate-v0",
            "Stack on plate",
            "novel",
            "table",
            2 * STEPS,
            "put the yellow cube on the plate, then stack the green cube on it",
            True,
            "novel_table",
            (YELLOW, PLATE, GREEN, CARROT),
            ("yellow_cube", "plate", "green_cube", "carrot"),
            ((0, 1, False), (2, 0, False)),
            fixed_episodes=None,
            kind="long",
        ),
        TaskSpec(
            "NovelThreeStep-v0",
            "Three steps",
            "novel",
            "table",
            3 * STEPS,
            "put the spoon on the towel, the carrot on the plate, and the green cube on the yellow cube",
            True,
            "novel_table",
            (*k_objs, GREEN, YELLOW),
            (*k_names, "green_cube", "yellow_cube"),
            ((0, 1, False), (2, 3, True), (4, 5, False)),
            fixed_episodes=None,
            kind="long",
        ),
        # choice
        TaskSpec(
            "ChoiceSpoonOnTowel-v0",
            "Spoon on towel",
            "choice",
            "table",
            STEPS,
            "put the spoon on the towel",
            True,
            "choice_kitchen",
            k_objs,
            k_names,
            ((0, 1, False),),
            ((0, 3, False),),
            fixed_episodes=None,
            pairing="trained",
        ),
        TaskSpec(
            "ChoiceCarrotOnPlate-v0",
            "Carrot on plate",
            "choice",
            "table",
            STEPS,
            "put carrot on plate",
            True,
            "choice_kitchen",
            c_objs,
            c_names,
            ((0, 1, True),),
            ((0, 3, True),),
            fixed_episodes=None,
            pairing="trained",
        ),
        TaskSpec(
            "ChoiceSpoonOnPlate-v0",
            "Spoon on plate",
            "choice",
            "table",
            STEPS,
            "put the spoon on the plate",
            True,
            "choice_kitchen",
            (SPOON, PLATE, TOWEL, CARROT),
            ("spoon", "plate", "towel", "carrot"),
            ((0, 1, False),),
            ((0, 2, False),),
            fixed_episodes=None,
            pairing="new",
        ),
        TaskSpec(
            "ChoiceCarrotOnTowel-v0",
            "Carrot on towel",
            "choice",
            "table",
            STEPS,
            "put the carrot on the towel",
            True,
            "choice_kitchen",
            (CARROT, TOWEL, SPOON, PLATE),
            ("carrot", "towel", "spoon", "plate"),
            ((0, 1, True),),
            ((0, 3, True),),
            fixed_episodes=None,
            pairing="new",
        ),
    ]
    return {t.name: t for t in specs}


TASKS: dict[str, TaskSpec] = _build_tasks()
SUITES: dict[str, tuple[str, ...]] = {
    suite: tuple(name for name, spec in TASKS.items() if spec.suite == suite)
    for suite in ("simpler", "harder", "novel", "choice")
}
CUSTOM_TASKS: dict[str, TaskSpec] = {name: spec for name, spec in TASKS.items() if spec.custom}


def get_task(name: str) -> TaskSpec:
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}; known suites: {', '.join(SUITES)}")
    return TASKS[name]


def suite_tasks(suite: str) -> tuple[str, ...]:
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; known: {', '.join(SUITES)}")
    return SUITES[suite]


# Quaternion & footprint helpers ----------------------------------------------


def corners(half_edge: float) -> np.ndarray:
    return CENTER + SIGNS * half_edge


def yaw_quat(yaw: float) -> np.ndarray:
    """(w, x, y, z) quaternion for rotation by yaw about +z."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Product of two (w, x, y, z) quaternions (apply b, then a)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def object_turn(model: str, yaw: float) -> np.ndarray:
    return quat_mul(yaw_quat(yaw), UPRIGHT) if model == CAN else yaw_quat(yaw)


def extent(model: str, yaw: float, sizes: dict[str, tuple[float, float]] = FOOTPRINT) -> np.ndarray:
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    return np.array([[c, s], [s, c]]) @ sizes[model]


def apart(
    models: tuple[str, ...],
    xys: np.ndarray,
    yaws: np.ndarray,
    gap: float = MIN_GAP,
    sizes: dict[str, tuple[float, float]] = FOOTPRINT,
) -> bool:
    ext = [extent(m, float(y), sizes) for m, y in zip(models, yaws, strict=True)]
    return all(
        (np.abs(xys[i] - xys[j]) - (ext[i] + ext[j]) / 2).max() >= gap for i in range(len(models)) for j in range(i)
    )


# Fixed & random layout generators --------------------------------------------


def kitchen_layouts() -> list[np.ndarray]:
    return [corners(h)[list(p)] for h in HALF_EDGES for p in permutations(range(4))]


def two_plate_layouts() -> list[np.ndarray]:
    return [
        corners(h)[[carrot, near, far]]
        for h in HALF_EDGES
        for near in NEAR
        for far in FAR
        for carrot in range(4)
        if carrot not in (near, far)
    ]


def fixed_layouts(task_name: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fixed xy and quaternion configs for harder-suite tasks (paper layouts)."""
    spec = get_task(task_name)
    if spec.suite != "harder":
        raise ValueError(f"{task_name!r} has no custom fixed layouts (suite={spec.suite!r})")
    if spec.scene_group == "kitchen":
        base = (SPOON, TOWEL, CARROT, PLATE)
        order = [base.index(o) for o in spec.objects]
        return [xy[order] for xy in kitchen_layouts()], [
            np.stack([yaw_quat(yaws[i]) for i in order]) for yaws in KITCHEN_YAWS
        ]
    swap = [0, 1, 2] if task_name == "CarrotOnNearPlate-v0" else [0, 2, 1]
    return [xy[swap] for xy in two_plate_layouts()], [
        np.stack([yaw_quat(y), yaw_quat(0.0), yaw_quat(0.0)]) for y in CARROT_YAWS
    ]


def fixed_layout_group(task_name: str, episode: int) -> int:
    """XY config index for a harder-scene fixed layout (groups turn variants together)."""
    return episode // len(KITCHEN_YAWS if get_task(task_name).scene_group == "kitchen" else CARROT_YAWS)


def _random_kitchen_or_plates(spec: TaskSpec, seed: int, episode: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, episode])
    is_kitchen = spec.scene_group in ("kitchen", "choice_kitchen")
    for _ in range(1000):
        c = corners(rng.uniform(*RANDOM_HALF_EDGES))
        if is_kitchen:
            models: tuple[str, ...] = (SPOON, TOWEL, CARROT, PLATE)
            xy = c[rng.permutation(4)]
            yaws = np.array([rng.uniform(-np.pi, np.pi), 0.0, rng.uniform(-np.pi, np.pi), 0.0])
        else:
            models = (CARROT, PLATE, PLATE)
            near, far = int(rng.choice(NEAR)), int(rng.choice(FAR))
            carrot = int(rng.choice([k for k in range(4) if k not in (near, far)]))
            xy = c[[carrot, near, far]]
            yaws = np.array([rng.uniform(-np.pi, np.pi), 0.0, 0.0])
        xy = xy + rng.uniform(-JITTER, JITTER, size=xy.shape)
        if not apart(models, xy, yaws):
            continue
        if not is_kitchen and np.linalg.norm(xy[2] - CAMERA_XY) - np.linalg.norm(xy[1] - CAMERA_XY) < 0.01:
            continue
        break
    else:
        raise RuntimeError(f"{spec.name}: no layout found for seed {seed}, episode {episode}")
    order = (
        [models.index(o) for o in spec.objects]
        if is_kitchen
        else ([0, 1, 2] if spec.name == "CarrotOnNearPlate-v0" else [0, 2, 1])
    )
    return xy[order], np.stack([yaw_quat(float(y)) for y in yaws[order]])


def _random_novel(spec: TaskSpec, seed: int, episode: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, episode, zlib.crc32(spec.name.encode())])
    if spec.scene_type == "sink":
        xy = np.stack([SINK_START + rng.uniform(-SINK_SPAN, SINK_SPAN), BASKET_XY])
        return xy, np.stack([yaw_quat(float(rng.uniform(-SINK_TURN, SINK_TURN))), yaw_quat(0.0)])
    cubes = CENTER + np.array([[0.0, -DELTA], [0.0, DELTA]])
    for _ in range(1000):
        if len(spec.objects) == 6:
            xy = np.concatenate([corners(WIDE)[rng.permutation(4)], cubes[rng.permutation(2)]])
            xy = xy + rng.uniform(-WIDE_JITTER, WIDE_JITTER, size=xy.shape)
        else:
            xy = corners(rng.uniform(*RANDOM_HALF_EDGES))[rng.permutation(4)] + rng.uniform(-JITTER, JITTER, size=(4, 2))
        yaws = np.array([rng.uniform(-np.pi, np.pi) if m in TURNED_MODELS else 0.0 for m in spec.objects])
        if not apart(spec.objects, xy, yaws, sizes=SIZES):
            continue
        if spec.name == "NovelCarrotByTowelOnPlate-v0":
            near, other = (np.linalg.norm(xy[i] - xy[3]) for i in (0, 2))
            if other - near < NEARER_BY:
                continue
        break
    else:
        raise RuntimeError(f"{spec.name}: no layout found for seed {seed}, episode {episode}")
    return xy, np.stack([object_turn(m, float(y)) for m, y in zip(spec.objects, yaws, strict=True)])


def random_layout(task_name: str, seed: int, episode: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate one deterministic random layout (xy, quats) for any custom task."""
    spec = get_task(task_name)
    if not spec.custom:
        raise ValueError(f"Built-in task {task_name!r} uses draw_bridge_layouts() on its env configs")
    return (
        _random_novel(spec, seed, episode) if spec.suite == "novel" else _random_kitchen_or_plates(spec, seed, episode)
    )


def draw_bridge_layouts(
    xy_configs,
    quat_configs,
    rng: np.random.Generator,
    n_xy: int,
    n_quat: int,
    margin: float = 0.03,
    min_gap: float = 0.08,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Draw random layouts near a built-in SimplerEnv 2-object bridge task's original layouts."""
    xys = np.array(xy_configs)
    lo, hi = xys.min(axis=0) - margin, xys.max(axis=0) + margin
    fixed_target = np.ptp(xys[:, 1], axis=0).max() < 1e-6
    if fixed_target:
        lo[1] = hi[1] = xys[0, 1]
    new_xy = []
    while len(new_xy) < n_xy:
        pair = rng.uniform(lo, hi)
        if fixed_target or np.linalg.norm(pair[0] - pair[1]) >= min_gap:
            new_xy.append(pair)
    base = np.array(quat_configs[0])
    new_quat = [
        np.array([quat_mul(yaw_quat(float(rng.uniform(-np.pi, np.pi))), base[0]), base[1]]) for _ in range(n_quat)
    ]
    return new_xy, new_quat


def layout_label(layout_seed: int | None, layout_per_episode: bool) -> str:
    """Stable layout portion of an episode key."""
    return f"e{layout_seed}" if layout_per_episode else f"{layout_seed}"
