"""Paired value of switching from the planner to a policy under two depth interventions."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from vpvla.analysis import compare_arms


@dataclass(frozen=True)
class Switch:
    task: str
    index: int
    planner: int
    policy: int
    gated: bool
    p_planner: float
    p_policy: float

    @property
    def key(self):
        return self.task, self.index

    @property
    def to_policy(self):
        return self.gated or self.p_policy > self.p_planner

    @property
    def gain(self):
        return (self.policy - self.planner) if self.to_policy else 0


def describe(rows: list[Switch]) -> dict:
    if not rows or len({r.key for r in rows}) != len(rows):
        raise ValueError("Empty or repeated layout")
    n = len(rows)
    tasks = sorted({r.task for r in rows})
    # Exact permutation expectation. Weight tasks by their sample size, including any gated switches.
    shuffled = 0.0
    per_task = {}
    for task in tasks:
        group = [r for r in rows if r.task == task]
        shuffled += sum(r.to_policy for r in group) * mean(r.policy - r.planner for r in group)
        per_task[task] = sum(r.gain for r in group)
    net = sum(per_task.values())
    result = {
        "trials": n,
        "gated": sum(r.gated for r in rows),
        "rescues": sum(r.gain > 0 for r in rows),
        "losses": sum(r.gain < 0 for r in rows),
        "gain_pp": round(100 * net / n, 3),
        "shuffled_pp": round(100 * shuffled / n, 3),
        "within_task_pp": round(100 * (net - shuffled) / n, 3),
        "per_task_net": per_task,
    }
    selected = [r for r in rows if r.to_policy and not r.gated]
    result["score_selected_policy"] = len(selected)
    for arm in ("planner", "policy"):
        for key, attr in (("estimate", "p_" + arm), ("success", arm)):
            result[f"{arm}_{key}_pct"] = round(100 * mean(getattr(r, attr) for r in selected), 1) if selected else None
    return result


def contrast(harsh: list[Switch], missing: list[Switch]) -> dict:
    a, b = ({r.key: r for r in cell} for cell in (harsh, missing))
    if len(a) != len(harsh) or len(b) != len(missing) or a.keys() != b.keys() or not a:
        raise ValueError("Expected distinct and fully matched layout keys")
    if any(a[k].policy != b[k].policy for k in a):
        raise ValueError("Nonmatching RGB policy outcomes")
    tasks = sorted({r.task for r in harsh})
    if len(tasks) < 2:
        raise ValueError("Leave-one-task-out sensitivity requires several tasks")
    paired = compare_arms({k: r.gain for k, r in b.items()}, {k: r.gain for k, r in a.items()})
    gaps = {k: b[k].gain - a[k].gain for k in a}
    per_task = {t: round(100 * mean(gaps[k] for k in a if k[0] == t), 3) for t in tasks}
    leave_out = [100 * mean(gaps[k] for k in a if k[0] != t) for t in tasks]
    return {
        "n": len(a),
        "diff_pp": round(100 * paired.diff, 3),
        "ci_pp": [round(100 * paired.ci_low, 3), round(100 * paired.ci_high, 3)],
        "per_task_pp": per_task,
        "leave_one_task_out_pp": [round(min(leave_out), 3), round(max(leave_out), 3)],
    }
