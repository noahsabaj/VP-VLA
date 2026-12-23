"""What the stand-in models know: a little language, and how to move a hand from an object to a target."""

import re

import numpy as np

from .view import TABLE_Z

GRASP_Z = TABLE_Z + 0.014
PLACE_Z = GRASP_Z + 0.02
TRAVEL_Z = GRASP_Z + 0.09
STEP_M = 0.03
DONE_M = 0.05  # an object this close to its target is already placed


def moves(text):
    """(object, target) phrases of 'put the X on the Y and the Z on the W'. Empty when a clause is anything else."""
    found = []
    for clause in re.split(r",\s*(?:and\s+)?|\s+and\s+", text.strip().lower()):
        verb = r"(?:(?:then\s+)?(?:put|place|stack)\s+)?"
        match = re.fullmatch(verb + r"(?:the\s+)?(.+?)\s+(?:onto|on|into|in)\s+(?:the\s+)?(.+)", clause)
        if match is None:
            return []
        obj, target = match.groups()
        found.append((obj, found[-1][0] if target == "it" and found else target))
    return found


def _next(p, closed, grasp, target):
    if not closed:
        if grasp is None or (target is not None and np.hypot(*(grasp - target)) < DONE_M):
            return np.array([p[0], p[1], TRAVEL_Z]), False
        away = np.hypot(*(grasp - p[:2]))
        if away > (0.012 if p[2] > GRASP_Z + 0.045 else 0.04):
            return np.array([*grasp, TRAVEL_Z]), False
        if p[2] > GRASP_Z + 0.006:
            return np.array([*grasp, GRASP_Z]), False
        return p, True
    if target is None or (np.hypot(*(target - p[:2])) > 0.02 and p[2] < TRAVEL_Z - 0.03):
        return np.array([p[0], p[1], TRAVEL_Z]), True
    if np.hypot(*(target - p[:2])) > 0.02:
        return np.array([*target, TRAVEL_Z]), True
    if p[2] > PLACE_Z + 0.008:
        return np.array([*target, PLACE_Z]), True
    return p, False


def predict(hand, opening, grasp, target, length):
    """The next `length` hand motions (dx, dy, dz) with the gripper command after each (True: closed).

    `grasp` and `target` are (x, y) positions or None. The policy never turns the hand, so it misses objects that
    lie across its fingers.
    """
    p, closed, out = np.array(hand, dtype=float), opening < 0.85, []
    for _ in range(length):
        goal, closed = _next(p, closed, grasp, target)
        step = goal - p
        size = float(np.sqrt((step * step).sum()))
        step = step * min(1.0, STEP_M / size) if size > 1e-9 else step * 0.0
        p = p + step
        out.append((step, closed))
    return out
