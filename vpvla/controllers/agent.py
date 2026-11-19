"""Frontier tool-use AgentController built directly on the shared MotionExecutor.

Eliminates the legacy `agent.Robot` duplicate of MPlib planning, waypoint queues, settling,
gripper holds, and `ee_delta_action` emission — everything robot-side delegates to `MotionExecutor`.
"""

from __future__ import annotations

import base64
import http.client
import json
import re
import socket
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.config import DEFAULT_FRONTIER_EFFORT, DEFAULT_FRONTIER_MODEL

from .base import GRIPPER_CLOSED, GRIPPER_OPEN, Observation, StepAction
from .frontier import USAGE_FIELDS, png_bytes, text_hash, usage_cost
from .motion import MotionExecutor

HARNESS = "draft 0 (2026-11-13), before the first pass on iid98"
MAX_TURNS = 30
MAX_TOKENS = 16000
HOLD_STEPS = 5
REACHED_TOL = 0.015
STRAIGHT_LIMIT = 0.10
MAX_TURN_DEG = 90.0

SYSTEM_TEMPLATE = (
    "You control a robot arm on a table through tools. You get one instruction. Do what it says, then call `done`.\n\n"
    "The robot is a small arm with a two-finger gripper that always points straight down. A fixed camera looks at the "
    "table and the arm; `look` gives its picture. A picture is {width} x {height} pixels, and a pixel is (x, y) with "
    "(0, 0) at the top left.\n\n"
    "Positions are in meters in the robot's frame: x points forward from the robot's base, y to its left, z up. "
    "`locate` gives the position of the surface that a pixel shows. `move_to` moves the point between the gripper's "
    "fingertips to a position; `turn` turns the gripper about the vertical axis, in degrees from its orientation at the "
    "start. `gripper` opens or closes the fingers; the gripper is open at the start.\n\n"
    "A move of {straight_cm:.0f} cm or less goes in a straight line. A longer move is planned around everything that "
    "the camera sees, so it fails when it ends on or next to an object: end a long move above the object, then go "
    "straight down.\n\n"
    "You have at most {max_turns} turns: each of your replies is one turn, and each must call exactly one tool. The "
    "robot also has a limited number of motion steps (one step moves the gripper about 2 cm; opening or closing takes "
    "{hold_steps} steps), so do not waste motion. Call `done` when the instruction is done, or `give_up` when you "
    "cannot do it."
)

NO_INPUT = {"type": "object", "properties": {}, "additionalProperties": False}
NUMBER = {"type": "number"}
TOOLS = [
    {
        "name": "look",
        "description": "The camera's picture now. Call it to see the scene.",
        "strict": True,
        "input_schema": NO_INPUT,
    },
    {
        "name": "locate",
        "description": (
            "The 3D position, in meters in the robot's frame, of the surface that one pixel of the current "
            "picture shows. Call it to learn where an object or a place is before you move there."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["x", "y"],
            "properties": {
                "x": {"type": "integer", "description": "The pixel's column, from 0 at the left."},
                "y": {"type": "integer", "description": "The pixel's row, from 0 at the top."},
            },
        },
    },
    {
        "name": "move_to",
        "description": (
            "Moves the point between the gripper's fingertips to a position, with the gripper pointing "
            "down. It answers whether the motion was done, with the picture after it."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["x", "y", "z", "turn"],
            "properties": {
                "x": {**NUMBER, "description": "Meters forward from the robot's base."},
                "y": {**NUMBER, "description": "Meters to the robot's left."},
                "z": {**NUMBER, "description": "Meters up."},
                "turn": {
                    **NUMBER,
                    "description": (
                        "Degrees about the vertical axis from the gripper's orientation at the start, from -90 to 90."
                    ),
                },
            },
        },
    },
    {
        "name": "gripper",
        "description": "Opens or closes the gripper's fingers. It answers with the picture after it.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["state"],
            "properties": {"state": {"type": "string", "enum": ["open", "close"]}},
        },
    },
    {
        "name": "done",
        "description": "Call it when the instruction is done. It ends the episode.",
        "strict": True,
        "input_schema": NO_INPUT,
    },
    {
        "name": "give_up",
        "description": "Call it when you cannot do the instruction. It ends the episode.",
        "strict": True,
        "input_schema": NO_INPUT,
    },
]
ONE_TOOL = "Call one tool. When the instruction is done, call `done`; when you cannot do it, call `give_up`."
ENDS = {"done": "done", "give_up": "give_up"}


class ModelError(Exception):
    """Unrecoverable frontier model / relay error."""


def system_prompt(width: int, height: int, max_turns: int = MAX_TURNS) -> str:
    return SYSTEM_TEMPLATE.format(
        width=width,
        height=height,
        max_turns=max_turns,
        straight_cm=100 * STRAIGHT_LIMIT,
        hold_steps=HOLD_STEPS,
    )


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def picture_block(image: np.ndarray) -> dict[str, Any]:
    data = base64.standard_b64encode(png_bytes(image)).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


class Conversation:
    """One episode's tool-use conversation with the frontier model."""

    def __init__(
        self,
        ask: Callable[[dict[str, Any]], dict[str, Any]],
        system: str,
        *,
        model: str = DEFAULT_FRONTIER_MODEL,
        effort: str = DEFAULT_FRONTIER_EFFORT,
        max_turns: int = MAX_TURNS,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        self.ask = ask
        self.system = system
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.messages: list[dict[str, Any]] = []
        self.turns = 0
        self.records: list[dict[str, Any]] = []
        self.usage: Counter[str] = Counter()
        self.model_seconds = 0.0
        self.refusal = False
        self.error: str | None = None
        self.outage = False
        self.calls: list[dict[str, Any]] = []

    def start(self, instruction: str) -> None:
        self.messages.append({"role": "user", "content": [text_block(f"The instruction: {instruction}")]})

    def request(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "output_config": {"effort": self.effort},
            "system": self.system,
            "tools": TOOLS,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "cache_control": {"type": "ephemeral"},
            "messages": self.messages,
        }

    def turn(self) -> tuple[Any, ...]:
        if self.calls:
            raise RuntimeError("Previous tool call has not been answered yet")
        while True:
            if self.turns >= self.max_turns:
                return "end", "turn limit"
            self.turns += 1
            t0 = time.perf_counter()
            try:
                message = self.ask(self.request())
            except ModelError as exc:
                elapsed = time.perf_counter() - t0
                self.model_seconds += elapsed
                self.error, self.outage = f"error: {exc}"[:500], True
                self.records.append({"turn": self.turns, "seconds": elapsed, "error": self.error})
                return "end", "give_up"
            elapsed = time.perf_counter() - t0
            self.model_seconds += elapsed
            usage = {f: (message.get("usage") or {}).get(f) or 0 for f in USAGE_FIELDS}
            self.usage.update(usage)
            stop = message.get("stop_reason")
            content = message.get("content") or []
            self.records.append(
                {
                    "turn": self.turns,
                    "seconds": elapsed,
                    "stop_reason": stop,
                    "usage": usage,
                    "id": message.get("id"),
                    "model": message.get("model"),
                }
            )
            if stop == "refusal":
                self.refusal = True
                return "end", "give_up"
            calls = [b for b in content if b.get("type") == "tool_use"]
            if stop not in ("tool_use", "end_turn") or not content or (stop == "tool_use" and not calls):
                self.error = f"error: answer stopped with {stop!r} and {len(calls)} tool calls"
                return "end", "give_up"
            self.messages.append({"role": "assistant", "content": content})
            if not calls:
                self.messages.append({"role": "user", "content": [text_block(ONE_TOOL)]})
                continue
            self.calls = calls
            return "call", calls[0]["name"], calls[0].get("input") or {}

    def answer(self, blocks: list[dict[str, Any]], *, is_error: bool = False) -> None:
        first_res: dict[str, Any] = {"type": "tool_result", "tool_use_id": self.calls[0]["id"], "content": blocks}
        if is_error:
            first_res["is_error"] = True
        results = [first_res] + [
            {
                "type": "tool_result",
                "tool_use_id": c["id"],
                "is_error": True,
                "content": [text_block("Not done: call one tool in each turn.")],
            }
            for c in self.calls[1:]
        ]
        self.messages.append({"role": "user", "content": results})
        self.calls = []


def _parse_number(args: dict[str, Any], name: str, low: float, high: float) -> float:
    val = args.get(name)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
        raise ValueError(f"`{name}` must be a number")
    if not low <= val <= high:
        raise ValueError(f"`{name}` must be from {low:g} to {high:g}")
    return float(val)


def save_transcript(folder: Path, episode_key: str, conv: Conversation, record: dict[str, Any]) -> None:
    name = episode_key.replace("/", "__")
    img_dir = folder / name
    img_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    def stored(block: Any) -> Any:
        nonlocal count
        if not isinstance(block, dict):
            return block
        if block.get("type") == "image" and block.get("source", {}).get("type") == "base64":
            data = base64.standard_b64decode(block["source"]["data"])
            rel = f"{name}/{count}.png"
            count += 1
            (folder / rel).write_bytes(data)
            return {"type": "image", "file": rel}
        if isinstance(block.get("content"), list):
            return {**block, "content": [stored(b) for b in block["content"]]}
        return block

    messages = [{**m, "content": [stored(b) for b in m["content"]]} for m in conv.messages]
    (folder / f"{name}.json").write_text(
        json.dumps(
            {"record": record, "system": conv.system, "tools": TOOLS, "messages": messages, "turns": conv.records}
        ),
        encoding="utf-8",
    )


class AgentController:
    """Frontier-model tool-use controller delegating all robot motion to the shared MotionExecutor."""

    def __init__(
        self,
        motion: MotionExecutor,
        ask: Callable[[dict[str, Any]], dict[str, Any]],
        out_dir: str | Path,
        *,
        model: str = DEFAULT_FRONTIER_MODEL,
        effort: str = DEFAULT_FRONTIER_EFFORT,
        max_turns: int = MAX_TURNS,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        self.motion = motion
        self.ask = ask
        self.out_dir = Path(out_dir)
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.episode_key = ""
        self.instruction = ""
        self.last_error: str | None = None
        self._clear()

    def _clear(self) -> None:
        self.motion.reset_state()
        self.conversation: Conversation | None = None
        self.end: str | None = None
        self.pending: str | None = None
        self.tools: Counter[str] = Counter()

    def reset(self, episode_key: str, instruction: str) -> None:
        if self.last_error is not None:
            raise SystemExit(
                f"Previous episode ended with a relay/API outage ({self.last_error}); "
                "re-run with --resume once the model answers."
            )
        self.episode_key = episode_key
        self.instruction = instruction
        self._clear()

    def step(self, obs: Observation) -> StepAction:
        if self.conversation is None:
            self.motion.start_episode(self.episode_key, obs)
            prompt = system_prompt(obs.rgb.shape[1], obs.rgb.shape[0], self.max_turns)
            self.conversation = Conversation(
                self.ask,
                prompt,
                model=self.model,
                effort=self.effort,
                max_turns=self.max_turns,
                max_tokens=self.max_tokens,
            )
            self.conversation.start(obs.instruction)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with (self.out_dir / "agent_started.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": self.episode_key}) + "\n")

        if self.end is not None:
            return self.motion.command(obs, None, terminate=True)

        if (move_act := self.motion.pop_waypoint_or_settle(obs, allow_settle=True)) is not None:
            return move_act
        if (hold_act := self.motion.pop_gripper_hold(obs)) is not None:
            return hold_act

        if self.pending is not None:
            self._finish_pending(obs)

        while True:
            outcome = self.conversation.turn()
            if outcome[0] == "end":
                self.end = str(outcome[1])
                return self.motion.command(obs, None, terminate=True)
            _, name, args = outcome
            self.tools[name] += 1
            if name in ENDS:
                self.end = ENDS[name]
                return self.motion.command(obs, None, terminate=True)
            try:
                action = self._call_tool(name, args, obs)
            except ValueError as exc:
                self.conversation.answer([text_block(f"Not done: {exc}.")], is_error=True)
                continue
            if action is not None:
                return action

    def _call_tool(self, name: str, args: dict[str, Any], obs: Observation) -> StepAction | None:
        assert self.conversation is not None
        if name == "look":
            self.conversation.answer([picture_block(obs.rgb)])
            return None
        if name == "locate":
            h, w = obs.camera.depth.shape
            x = int(_parse_number(args, "x", 0, w - 1))
            y = int(_parse_number(args, "y", 0, h - 1))
            view = self.motion.obstacle_view(obs)
            if not 1e-3 < float(view.depth[y, x]) < 2.0:
                raise ValueError(f"the camera has no depth at the pixel ({x}, {y})")
            pt = view.pixel_points()[y, x]
            self.conversation.answer([text_block(f"x = {pt[0]:.3f}, y = {pt[1]:.3f}, z = {pt[2]:.3f} (meters)")])
            return None
        if name == "move_to":
            xyz = np.array([_parse_number(args, k, -2.0, 2.0) for k in ("x", "y", "z")], dtype=np.float64)
            turn = _parse_number(args, "turn", -MAX_TURN_DEG, MAX_TURN_DEG)
            goal = np.r_[xyz, self.motion.orientation_from_turn_deg(turn)]
            view = self.motion.obstacle_view(obs, ignore_held=self.motion.gripper == GRIPPER_CLOSED)
            planned = self.motion.plan_to(
                obs, goal, view, label="agent_move", straight_limit=STRAIGHT_LIMIT, check_workspace=True
            )
            if not planned.success:
                self.conversation.answer(
                    [text_block(f"The motion was not done: {planned.error}."), picture_block(obs.rgb)], is_error=True
                )
                return None
            self.motion.start_waypoints(planned.waypoints, planned.goal)
            self.pending = "move_to"
            next_pose = self.motion.queue.pop(0) if self.motion.queue else planned.goal
            return self.motion.command(obs, next_pose)
        if name == "gripper":
            state = args.get("state")
            if state not in ("open", "close"):
                raise ValueError("`state` must be open or close")
            self.motion.start_gripper(GRIPPER_OPEN if state == "open" else GRIPPER_CLOSED, steps=HOLD_STEPS - 1)
            self.pending = "gripper"
            return self.motion.command(obs, None)
        raise ValueError(f"there is no tool `{name}`")

    def _finish_pending(self, obs: Observation) -> None:
        assert self.conversation is not None
        if self.pending == "move_to" and self.motion.active_goal is not None:
            reached = self.motion.distance_to(obs, self.motion.active_goal) <= REACHED_TOL
            text = (
                "The motion was done."
                if reached
                else "The motion was not done: the gripper stopped before it reached the position."
            )
            self.conversation.answer([text_block(text), picture_block(obs.rgb)], is_error=not reached)
        else:
            state = "open" if self.motion.gripper == GRIPPER_OPEN else "closed"
            self.conversation.answer([text_block(f"The gripper is {state}."), picture_block(obs.rgb)])
        self.pending = None
        self.motion.active_goal = None

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        c = self.conversation
        if c is None:
            return {"mode": "agent"}
        usage = {f: int(c.usage[f]) for f in USAGE_FIELDS}
        models = sorted({r["model"] for r in c.records if r.get("model")})
        record = {
            "mode": "agent",
            "turns": c.turns,
            "end": self.end or "step limit",
            "refusal": c.refusal,
            "error": c.error,
            "tools": dict(self.tools),
            "usage": usage,
            "cost_usd": usage_cost(usage, self.model),
            "model_seconds": c.model_seconds,
            "models": models,
            "harness": HARNESS,
            "system_sha256": text_hash(c.system),
            "tools_sha256": text_hash(json.dumps(TOOLS, sort_keys=True)),
            "request": {
                "model": self.model,
                "effort": self.effort,
                "max_tokens": self.max_tokens,
                "max_turns": self.max_turns,
            },
        }
        save_transcript(self.out_dir / "transcripts", self.episode_key, c, record)
        self.last_error = c.error if c.outage else None
        return record


# ---- Relay HTTP client & scripted pipeline-check model ----------------------


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class HttpRelay:
    """Sends agent turn requests over TCP or Unix socket to `FrontierRelay`."""

    def __init__(self, address: str, timeout: float = 1800.0, tries: int = 5, wait: float = 15.0) -> None:
        self.address = address
        self.timeout = timeout
        self.tries = tries
        self.wait = wait

    def _connect(self) -> http.client.HTTPConnection:
        if self.address.startswith("unix:"):
            return _UnixConnection(self.address[len("unix:") :], self.timeout)
        host, _, port = self.address.rpartition(":")
        return http.client.HTTPConnection(host, int(port), timeout=self.timeout)

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(request).encode("utf-8")
        for attempt in range(self.tries):
            conn = self._connect()
            try:
                conn.connect()
            except OSError as exc:
                conn.close()
                if attempt + 1 == self.tries:
                    raise ModelError(f"relay at {self.address} unreachable: {exc}") from None
                time.sleep(self.wait)
                continue
            try:
                conn.request("POST", "/", body=body, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                status, data = resp.status, resp.read()
            except (OSError, http.client.HTTPException) as exc:
                raise ModelError(f"relay gave no answer: {type(exc).__name__}: {exc}") from None
            finally:
                conn.close()
            try:
                answer = json.loads(data)
            except ValueError:
                raise ModelError(f"relay answer ({status}) is not JSON") from None
            if status != 200:
                raise ModelError(f"{status}: {answer.get('error') if isinstance(answer, dict) else answer}")
            return answer
        raise ModelError(f"relay at {self.address} unreachable")


def scripted_reach() -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Deterministic no-API mock model for agent pipeline verification."""

    def tool(n: int, name: str, **args: Any) -> dict[str, Any]:
        return {
            "id": f"msg_scripted_{n}",
            "model": "scripted",
            "role": "assistant",
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": f"toolu_scripted_{n}", "name": name, "input": args}],
            "usage": dict.fromkeys(USAGE_FIELDS, 0),
        }

    def last_text(req: dict[str, Any]) -> str:
        blocks = req["messages"][-1]["content"][0].get("content") or []
        return " ".join(b.get("text", "") for b in blocks if isinstance(b, dict))

    state: dict[str, Any] = {}

    def ask(req: dict[str, Any]) -> dict[str, Any]:
        n = sum(m["role"] == "assistant" for m in req["messages"])
        if n == 0:
            state.clear()
            return tool(n, "look")
        if n == 1:
            m = re.search(r"(\d+) x (\d+) pixels", req["system"])
            assert m is not None
            width, height = int(m.group(1)), int(m.group(2))
            return tool(n, "locate", x=width // 2, y=height // 2)
        if n == 2:
            found = re.search(r"x = (-?[\d.]+), y = (-?[\d.]+), z = (-?[\d.]+)", last_text(req))
            if not found:
                return tool(n, "give_up")
            state["xyz"] = [float(v) for v in found.groups()]
            x, y, z = state["xyz"]
            return tool(n, "move_to", x=x, y=y, z=z + 0.10, turn=0)
        if "xyz" not in state:
            return tool(n, "give_up")
        x, y, z = state["xyz"]
        steps = [
            ("gripper", {"state": "close"}),
            ("gripper", {"state": "open"}),
            ("move_to", {"x": x, "y": y, "z": z + 0.05, "turn": 0}),
            ("done", {}),
        ]
        name, args = steps[min(n - 3, len(steps) - 1)]
        return tool(n, name, **args)

    return ask
