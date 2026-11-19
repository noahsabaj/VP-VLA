"""Single source of truth for all 21 evaluation tasks, suites, metadata, and layout generators.

Unifies what used to be split across common.sh, selector.py, harder_scenes.py, novel_scenes.py,
choice_scenes.py, and planner_evaluator.py. Pure NumPy — no simulator dependency.
"""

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
    # Custom scene fields (empty for built-in SimplerEnv tasks)
    custom: bool = False
    scene_group: str = ""
    objects: tuple[str, ...] = ()
    object_names: tuple[str, ...] = ()
    goals: tuple[tuple[int, int, bool], ...] = ()
    logged: tuple[tuple[int, int, bool], ...] = ()
    z_offset: float = 0.02
    fixed_episodes: int | None = 24
    # Optional metadata for analysis grouping
    kind: str = ""
    pairing: str = ""

    @property
    def robot(self) -> str:
        return SINK_ROBOT_CFG[0] if self.scene_type == "sink" else TABLE_ROBOT_CFG[0]

    @property
    def sim_scene(self) -> str:
        return SINK_ROBOT_CFG[1] if self.scene_type == "sink" else TABLE_ROBOT_CFG[1]

    @property
    def overlay(self) -> str:
        return SINK_ROBOT_CFG[2] if self.scene_type == "sink" else TABLE_ROBOT_CFG[2]

    @property
    def robot_init_xy(self) -> tuple[float, float]:
        return SINK_ROBOT_CFG[3] if self.scene_type == "sink" else TABLE_ROBOT_CFG[3]

    @property
    def has_fixed_layouts(self) -> bool:
        return self.fixed_episodes is not None

    def pair_name(self, pair: tuple[int, int, bool]) -> str:
        return f"{self.object_names[pair[0]]}_on_{self.object_names[pair[1]]}"


def _build_tasks() -> dict[str, TaskSpec]:
    specs = [
        # ---- Suite: simpler (SimplerEnv built-in 4 WidowX tasks) ----
        TaskSpec(
            name="PutSpoonOnTableClothInScene-v0",
            short_name="Spoon",
            suite="simpler",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the spoon on the towel",
            fixed_episodes=24,
        ),
        TaskSpec(
            name="PutCarrotOnPlateInScene-v0",
            short_name="Carrot",
            suite="simpler",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put carrot on plate",
            fixed_episodes=24,
        ),
        TaskSpec(
            name="StackGreenCubeOnYellowCubeBakedTexInScene-v0",
            short_name="Stack",
            suite="simpler",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="stack the green block on the yellow block",
            fixed_episodes=24,
        ),
        TaskSpec(
            name="PutEggplantInBasketScene-v0",
            short_name="Eggplant",
            suite="simpler",
            scene_type="sink",
            default_steps=STEPS,
            default_instruction="put eggplant into yellow basket",
            fixed_episodes=24,
        ),
        # ---- Suite: harder (5 cluttered / multi-step / disambiguation scenes) ----
        TaskSpec(
            name="ClutteredSpoonOnTowel-v0",
            short_name="Cluttered spoon",
            suite="harder",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the spoon on the towel",
            custom=True,
            scene_group="kitchen",
            objects=(SPOON, TOWEL, CARROT, PLATE),
            object_names=("spoon", "towel", "carrot", "plate"),
            goals=((0, 1, False),),
            fixed_episodes=96,
        ),
        TaskSpec(
            name="ClutteredCarrotOnPlate-v0",
            short_name="Cluttered carrot",
            suite="harder",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put carrot on plate",
            custom=True,
            scene_group="kitchen",
            objects=(CARROT, PLATE, SPOON, TOWEL),
            object_names=("carrot", "plate", "spoon", "towel"),
            goals=((0, 1, True),),
            fixed_episodes=96,
        ),
        TaskSpec(
            name="TwoStepSpoonAndCarrot-v0",
            short_name="Two-step",
            suite="harder",
            scene_type="table",
            default_steps=2 * STEPS,
            default_instruction="put the spoon on the towel and the carrot on the plate",
            custom=True,
            scene_group="kitchen",
            objects=(SPOON, TOWEL, CARROT, PLATE),
            object_names=("spoon", "towel", "carrot", "plate"),
            goals=((0, 1, False), (2, 3, True)),
            fixed_episodes=96,
        ),
        TaskSpec(
            name="CarrotOnNearPlate-v0",
            short_name="Near plate",
            suite="harder",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the carrot on the plate that is closer to the camera",
            custom=True,
            scene_group="two_plates",
            objects=(CARROT, PLATE, PLATE),
            object_names=("carrot", "plate", "other_plate"),
            goals=((0, 1, True),),
            logged=((0, 2, True),),
            fixed_episodes=32,
        ),
        TaskSpec(
            name="CarrotOnFarPlate-v0",
            short_name="Far plate",
            suite="harder",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the carrot on the plate that is farther from the camera",
            custom=True,
            scene_group="two_plates",
            objects=(CARROT, PLATE, PLATE),
            object_names=("carrot", "plate", "other_plate"),
            goals=((0, 1, True),),
            logged=((0, 2, True),),
            fixed_episodes=32,
        ),
        # ---- Suite: novel (8 out-of-distribution test scenes, random layouts only) ----
        TaskSpec(
            name="NovelSpongeOnPlate-v0",
            short_name="Sponge",
            suite="novel",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the sponge on the plate",
            custom=True,
            scene_group="novel_table",
            objects=(SPONGE, PLATE, CARROT, TOWEL),
            object_names=("sponge", "plate", "carrot", "towel"),
            goals=((0, 1, True),),
            fixed_episodes=None,
            kind="new object",
        ),
        TaskSpec(
            name="NovelCanOnTowel-v0",
            short_name="Soda can",
            suite="novel",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the soda can on the towel",
            custom=True,
            scene_group="novel_table",
            objects=(CAN, TOWEL, SPOON, PLATE),
            object_names=("can", "towel", "spoon", "plate"),
            goals=((0, 1, False),),
            fixed_episodes=None,
            kind="new object",
        ),
        TaskSpec(
            name="NovelEggplantOnPlate-v0",
            short_name="Eggplant on plate",
            suite="novel",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the eggplant on the plate",
            custom=True,
            scene_group="novel_table",
            objects=(EGGPLANT, PLATE, CARROT, TOWEL),
            object_names=("eggplant", "plate", "carrot", "towel"),
            goals=((0, 1, True),),
            fixed_episodes=None,
            kind="new pair",
        ),
        TaskSpec(
            name="NovelCarrotInBasket-v0",
            short_name="Carrot in basket",
            suite="novel",
            scene_type="sink",
            default_steps=STEPS,
            default_instruction="put the carrot into the yellow basket",
            custom=True,
            scene_group="novel_sink",
            objects=(CARROT, BASKET),
            object_names=("carrot", "basket"),
            goals=((0, 1, False),),
            z_offset=0.06,
            fixed_episodes=None,
            kind="new pair",
        ),
        TaskSpec(
            name="NovelNotOrangeOnTowel-v0",
            short_name="Not orange",
            suite="novel",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the vegetable that is not orange on the towel",
            custom=True,
            scene_group="novel_table",
            objects=(EGGPLANT, TOWEL, CARROT, PLATE),
            object_names=("eggplant", "towel", "carrot", "plate"),
            goals=((0, 1, False),),
            logged=((2, 1, False),),
            fixed_episodes=None,
            kind="reasoning",
        ),
        TaskSpec(
            name="NovelCarrotByTowelOnPlate-v0",
            short_name="Carrot by towel",
            suite="novel",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the carrot that is closer to the towel on the plate",
            custom=True,
            scene_group="novel_table",
            objects=(CARROT, PLATE, CARROT, TOWEL),
            object_names=("carrot", "plate", "other_carrot", "towel"),
            goals=((0, 1, True),),
            logged=((2, 1, True),),
            fixed_episodes=None,
            kind="reasoning",
        ),
        TaskSpec(
            name="NovelStackOnPlate-v0",
            short_name="Stack on plate",
            suite="novel",
            scene_type="table",
            default_steps=2 * STEPS,
            default_instruction="put the yellow cube on the plate, then stack the green cube on it",
            custom=True,
            scene_group="novel_table",
            objects=(YELLOW, PLATE, GREEN, CARROT),
            object_names=("yellow_cube", "plate", "green_cube", "carrot"),
            goals=((0, 1, False), (2, 0, False)),
            fixed_episodes=None,
            kind="long",
        ),
        TaskSpec(
            name="NovelThreeStep-v0",
            short_name="Three steps",
            suite="novel",
            scene_type="table",
            default_steps=3 * STEPS,
            default_instruction=(
                "put the spoon on the towel, the carrot on the plate, and the green cube on the yellow cube"
            ),
            custom=True,
            scene_group="novel_table",
            objects=(SPOON, TOWEL, CARROT, PLATE, GREEN, YELLOW),
            object_names=("spoon", "towel", "carrot", "plate", "green_cube", "yellow_cube"),
            goals=((0, 1, False), (2, 3, True), (4, 5, False)),
            fixed_episodes=None,
            kind="long",
        ),
        # ---- Suite: choice (4 instruction-following scenes, random layouts only) ----
        TaskSpec(
            name="ChoiceSpoonOnTowel-v0",
            short_name="Spoon on towel",
            suite="choice",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the spoon on the towel",
            custom=True,
            scene_group="choice_kitchen",
            objects=(SPOON, TOWEL, CARROT, PLATE),
            object_names=("spoon", "towel", "carrot", "plate"),
            goals=((0, 1, False),),
            logged=((0, 3, False),),
            fixed_episodes=None,
            pairing="trained",
        ),
        TaskSpec(
            name="ChoiceCarrotOnPlate-v0",
            short_name="Carrot on plate",
            suite="choice",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put carrot on plate",
            custom=True,
            scene_group="choice_kitchen",
            objects=(CARROT, PLATE, SPOON, TOWEL),
            object_names=("carrot", "plate", "spoon", "towel"),
            goals=((0, 1, True),),
            logged=((0, 3, True),),
            fixed_episodes=None,
            pairing="trained",
        ),
        TaskSpec(
            name="ChoiceSpoonOnPlate-v0",
            short_name="Spoon on plate",
            suite="choice",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the spoon on the plate",
            custom=True,
            scene_group="choice_kitchen",
            objects=(SPOON, PLATE, TOWEL, CARROT),
            object_names=("spoon", "plate", "towel", "carrot"),
            goals=((0, 1, False),),
            logged=((0, 2, False),),
            fixed_episodes=None,
            pairing="new",
        ),
        TaskSpec(
            name="ChoiceCarrotOnTowel-v0",
            short_name="Carrot on towel",
            suite="choice",
            scene_type="table",
            default_steps=STEPS,
            default_instruction="put the carrot on the towel",
            custom=True,
            scene_group="choice_kitchen",
            objects=(CARROT, TOWEL, SPOON, PLATE),
            object_names=("carrot", "towel", "spoon", "plate"),
            goals=((0, 1, True),),
            logged=((0, 3, True),),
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
        ]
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
    out = []
    for h in HALF_EDGES:
        c = corners(h)
        for near in NEAR:
            for far in FAR:
                for carrot in (k for k in range(4) if k not in (near, far)):
                    out.append(c[[carrot, near, far]])
    return out


def fixed_layouts(task_name: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fixed xy and quaternion configs for harder-suite tasks (paper layouts)."""
    spec = get_task(task_name)
    if spec.suite != "harder":
        raise ValueError(f"{task_name!r} has no custom fixed layouts (suite={spec.suite!r})")
    if spec.scene_group == "kitchen":
        base = (SPOON, TOWEL, CARROT, PLATE)
        order = [base.index(o) for o in spec.objects]
        xys = [xy[order] for xy in kitchen_layouts()]
        quats = [np.stack([yaw_quat(yaws[i]) for i in order]) for yaws in KITCHEN_YAWS]
    else:
        swap = [0, 1, 2] if task_name == "CarrotOnNearPlate-v0" else [0, 2, 1]
        xys = [xy[swap] for xy in two_plate_layouts()]
        quats = [np.stack([yaw_quat(y), yaw_quat(0.0), yaw_quat(0.0)]) for y in CARROT_YAWS]
    return xys, quats


def fixed_layout_group(task_name: str, episode: int) -> int:
    """XY config index for a harder-scene fixed layout (groups turn variants together)."""
    spec = get_task(task_name)
    return episode // len(KITCHEN_YAWS if spec.scene_group == "kitchen" else CARROT_YAWS)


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
    if is_kitchen:
        order = [models.index(o) for o in spec.objects]
    else:
        order = [0, 1, 2] if spec.name == "CarrotOnNearPlate-v0" else [0, 2, 1]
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
            xy = corners(rng.uniform(*RANDOM_HALF_EDGES))[rng.permutation(4)]
            xy = xy + rng.uniform(-JITTER, JITTER, size=xy.shape)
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
    if spec.suite == "novel":
        return _random_novel(spec, seed, episode)
    return _random_kitchen_or_plates(spec, seed, episode)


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
    new_quat = []
    for _ in range(n_quat):
        turn = yaw_quat(float(rng.uniform(-np.pi, np.pi)))
        new_quat.append(np.array([quat_mul(turn, base[0]), base[1]]))
    return new_xy, new_quat


def layout_label(layout_seed: int | None, layout_per_episode: bool) -> str:
    """Stable layout portion of an episode key."""
    return f"e{layout_seed}" if layout_per_episode else f"{layout_seed}"
