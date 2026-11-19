"""Evaluation instruction rewordings and control sets for the 4 SimplerEnv WidowX tasks."""

from __future__ import annotations

from collections.abc import Sequence

SIMPLER_TASKS = (
    "PutSpoonOnTableClothInScene-v0",
    "PutCarrotOnPlateInScene-v0",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
    "PutEggplantInBasketScene-v0",
)

OWN_INSTRUCTIONS = (
    "put the spoon on the towel",
    "put carrot on plate",
    "stack the green block on the yellow block",
    "put eggplant into yellow basket",
)

INSTRUCTION_SETS: dict[str, tuple[str, ...]] = {
    "synonyms": (
        "place the spoon on the cloth",
        "set the carrot on the dish",
        "put the green cube on top of the yellow cube",
        "drop the eggplant into the basket",
    ),
    "attributes": (
        "put the utensil on the towel",
        "put the orange vegetable on the plate",
        "stack the green object on the yellow object",
        "put the purple vegetable into the basket",
    ),
    "order": (
        "the towel is where the spoon should go",
        "the plate should get the carrot",
        "the yellow block should end up under the green block",
        "the basket is where the eggplant goes",
    ),
    "reasoning": (
        "put what you would eat soup with on the towel",
        "put the food that rabbits love on the plate",
        "put the block that is the color of grass on the other block",
        "put the vegetable that baba ganoush is made from into the basket",
    ),
}

CONTROL_SETS: dict[str, tuple[str, ...]] = {
    "blank": ("",) * len(SIMPLER_TASKS),
    "wrong": (OWN_INSTRUCTIONS[1], OWN_INSTRUCTIONS[0], OWN_INSTRUCTIONS[3], OWN_INSTRUCTIONS[2]),
}

NAMES: tuple[str, ...] = ("default", *INSTRUCTION_SETS, *CONTROL_SETS)


def instruction_for(set_name: str, env_name: str) -> str | None:
    """Return the override instruction for (set_name, env_name), or None for 'default'."""
    if set_name == "default":
        return None
    all_sets = {**INSTRUCTION_SETS, **CONTROL_SETS}
    if set_name not in all_sets:
        raise ValueError(f"Unknown instruction set {set_name!r}; known: {', '.join(NAMES)}")
    if env_name not in SIMPLER_TASKS:
        raise ValueError(f"Instruction sets apply only to the 4 base SimplerEnv tasks, not {env_name!r}")
    return all_sets[set_name][SIMPLER_TASKS.index(env_name)]


def subtask_instruction(instruction: str, subtasks: Sequence[str], current: int, from_vlm: bool) -> str:
    """Instruction passed to VP-VLA's action head when action_instruction='subtask'."""
    return subtasks[current] if from_vlm and subtasks[current].strip() else instruction
