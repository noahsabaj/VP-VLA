"""Frontier-model integration: FrameExporter, SavedAnswers, batch API collector, and SSH-tunneled HTTP relay.

Consolidates legacy `planner/frontier.py`, `experiments/frontier_answers.py`, and
`experiments/agent_relay.py` into one clean module with configurable model & effort
(defaulting to Claude Mythos 5.2 at high effort).
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import http.server
import io
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.config import DEFAULT_FRONTIER_EFFORT, DEFAULT_FRONTIER_MODEL

from .base import Observation, StepAction
from .task_planners import vlm_plan_prompt

PRICES: dict[str, dict[str, float]] = {
    "claude-mythos-5-2": {"input": 8.0, "output": 40.0, "cache_write": 10.0, "cache_read": 0.2},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_write": 10.0, "cache_read": 0.2},
}
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
FRAMES_FILE = "frames.jsonl"
AGENT_ENDS = ("done", "give_up", "turn limit", "step limit")
DEFAULT_PLAN_MAX_TOKENS = 32000
DEFAULT_RETRIES = 6
DEFAULT_RELAY_PORT = 8765


def image_hash(image: np.ndarray) -> str:
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    return hashlib.sha256(repr(tuple(arr.shape)).encode() + arr.tobytes()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def usage_cost(usage: dict[str, Any], model: str | None = DEFAULT_FRONTIER_MODEL) -> float | None:
    price = PRICES.get(model or "")
    if price is None:
        return None
    return (
        (usage.get("input_tokens") or 0) * price["input"]
        + (usage.get("output_tokens") or 0) * price["output"]
        + (usage.get("cache_creation_input_tokens") or 0) * price["cache_write"]
        + (usage.get("cache_read_input_tokens") or 0) * price["cache_read"]
    ) / 1e6


def _pil_image():
    try:
        from PIL import Image
    except ImportError:
        return None
    return Image


def write_png(path: str | Path, rgb: np.ndarray) -> None:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    pil = _pil_image()
    if pil is not None:
        pil.fromarray(arr).save(str(path), format="PNG")
        return
    import cv2

    if not cv2.imwrite(str(path), arr[..., ::-1]):
        raise OSError(f"Could not write {path}")


def png_bytes(rgb: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    pil = _pil_image()
    if pil is not None:
        buf = io.BytesIO()
        pil.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()
    import cv2

    ok, data = cv2.imencode(".png", arr[..., ::-1])
    if not ok:
        raise OSError("Could not encode image to PNG")
    return data.tobytes()


def read_png(path: str | Path) -> np.ndarray:
    pil = _pil_image()
    if pil is not None:
        with pil.open(str(path)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Could not read {path}")
    return np.ascontiguousarray(bgr[..., ::-1])


# ---- Frame exporter controller ----------------------------------------------


class FrameExporter:
    """Controller that saves each episode's first frame + hash and immediately terminates."""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.episode_key = ""
        self.instruction = ""
        self.saved = True
        self.seen: set[str] = set()
        self._last_row: dict[str, Any] = {}

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self.instruction = instruction
        self.saved = False
        self._last_row = {}

    def step(self, obs: Observation) -> StepAction:
        if not self.saved:
            self._save(obs.rgb, obs.instruction)
            self.saved = True
        return StepAction.hold(terminate=True)

    def _save(self, image: np.ndarray, instruction: str) -> None:
        if not self.episode_key:
            raise ValueError("FrameExporter requires a non-empty episode_key")
        if self.episode_key in self.seen:
            raise ValueError(f"Duplicate first frame for episode {self.episode_key}")
        self.seen.add(self.episode_key)
        arr = np.ascontiguousarray(image, dtype=np.uint8)
        rel = f"frames/{self.episode_key.replace('/', '__')}.png"
        full = self.out_dir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        write_png(full, arr)
        row = {
            "key": self.episode_key,
            "instruction": instruction,
            "frame": rel,
            "image_sha256": image_hash(arr),
            "width": int(arr.shape[1]),
            "height": int(arr.shape[0]),
        }
        self._last_row = row
        with (self.out_dir / FRAMES_FILE).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        return {"mode": "frames", **self._last_row}


# ---- Saved answers reader & replay ------------------------------------------


def read_frames(root: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    root_path = Path(root)
    files = sorted(root_path.rglob(FRAMES_FILE))
    if not files:
        raise FileNotFoundError(f"{root}: no {FRAMES_FILE} found")
    for file in files:
        with file.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (row["key"], row["instruction"])
                if key in seen:
                    raise ValueError(f"{file}:{lineno}: duplicate frame for {key[0]} ({key[1]!r})")
                seen.add(key)
                full = file.parent / Path(*row["frame"].split("/"))
                if not full.is_file():
                    raise FileNotFoundError(f"{file}:{lineno}: missing PNG {full}")
                row["path"] = str(full)
                rows.append(row)
    return rows


def read_answers(path: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["key"], row["instruction"])
            if key in rows:
                raise ValueError(f"{path}:{lineno}: duplicate answer for {key[0]} ({key[1]!r})")
            rows[key] = row
    return rows


class SavedAnswers:
    """Verified offline answers to `vlm_plan_prompt` bound to episode key, prompt hash, and image hash."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.rows = read_answers(path)
        if not self.rows:
            raise ValueError(f"{path}: no saved answers found")

    def answer(self, key: str, instruction: str, image: np.ndarray) -> dict[str, Any]:
        row = self.rows.get((key, instruction))
        if row is None:
            raise KeyError(f"{self.path}: no saved answer for {key} ({instruction!r})")
        if row["prompt_sha256"] != text_hash(vlm_plan_prompt(instruction)):
            raise ValueError(f"{self.path}: episode {key}: prompt hash mismatch")
        if row["image_sha256"] != image_hash(image):
            raise ValueError(f"{self.path}: episode {key}: first-frame image hash mismatch")
        return {"text": row.get("text") or "", "model": row.get("model"), "error": row.get("error")}


# ---- Batch frontier answer collector ----------------------------------------


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fsync_append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def build_plan_request(
    instruction: str,
    png: bytes,
    *,
    model: str = DEFAULT_FRONTIER_MODEL,
    effort: str = DEFAULT_FRONTIER_EFFORT,
    max_tokens: int = DEFAULT_PLAN_MAX_TOKENS,
) -> dict[str, Any]:
    return {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": {"effort": effort},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.standard_b64encode(png).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": vlm_plan_prompt(instruction)},
                ],
            }
        ],
    }


def _extract_answer_fields(message: Any) -> dict[str, Any]:
    text = "".join(block.text for block in message.content if block.type == "text")
    refused = message.stop_reason == "refusal"
    details = getattr(message, "stop_details", None)
    return {
        "text": "" if refused else text,
        "error": "refusal" if refused else None,
        "stop_reason": message.stop_reason,
        "refusal_category": getattr(details, "category", None) if refused else None,
        "model": message.model,
        "id": message.id,
        "usage": {f: getattr(message.usage, f, None) for f in USAGE_FIELDS},
    }


def collect_answers(
    frames: list[dict[str, Any]],
    answers_path: str | Path,
    ask: Callable[[dict[str, Any]], Any],
    errors: tuple[type[Exception], ...],
    *,
    model: str = DEFAULT_FRONTIER_MODEL,
    effort: str = DEFAULT_FRONTIER_EFFORT,
    max_tokens: int = DEFAULT_PLAN_MAX_TOKENS,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, int]:
    """Query unanswered frames once each with crash-safe `.started` tracking; stops after any API error."""
    ans_path = Path(answers_path)
    started_path = Path(str(ans_path) + ".started")
    done = read_answers(ans_path) if ans_path.exists() else {}
    by_key = {(f["key"], f["instruction"]): f for f in frames}
    counts = {"asked": 0, "refusals": 0, "errors": 0, "interrupted": 0}

    def base_row(frame: dict[str, Any]) -> dict[str, Any]:
        return {
            "key": frame["key"],
            "instruction": frame["instruction"],
            "frame": frame["frame"],
            "image_sha256": frame["image_sha256"],
            "prompt_sha256": text_hash(vlm_plan_prompt(frame["instruction"])),
            "request": {"model": model, "effort": effort, "max_tokens": max_tokens},
        }

    def err_row(frame: dict[str, Any], error: str, seconds: float | None = None) -> dict[str, Any]:
        return {
            **base_row(frame),
            "text": "",
            "error": error,
            "stop_reason": None,
            "refusal_category": None,
            "model": None,
            "id": None,
            "usage": {},
            "seconds": seconds,
            "date": _utc_now(),
        }

    if started_path.exists():
        for line in started_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["key"], r["instruction"])
            if k not in done and k in by_key:
                row = err_row(by_key[k], "error: the run stopped before the answer was saved")
                _fsync_append(ans_path, row)
                done[k] = row
                counts["interrupted"] += 1

    for frame in frames:
        k = (frame["key"], frame["instruction"])
        if k in done:
            continue
        if limit is not None and counts["asked"] >= limit:
            break
        png = Path(frame["path"]).read_bytes()
        if image_hash(read_png(frame["path"])) != frame["image_sha256"]:
            raise ValueError(f"{frame['path']}: PNG hash does not match frames.jsonl")
        _fsync_append(started_path, {"key": k[0], "instruction": k[1], "date": _utc_now()})
        t0 = time.perf_counter()
        try:
            fields = _extract_answer_fields(
                ask(build_plan_request(frame["instruction"], png, model=model, effort=effort, max_tokens=max_tokens))
            )
            row = {**base_row(frame), **fields, "seconds": time.perf_counter() - t0, "date": _utc_now()}
        except errors as exc:
            row = err_row(frame, f"error: {type(exc).__name__}: {exc}"[:500], seconds=time.perf_counter() - t0)
        _fsync_append(ans_path, row)
        done[k] = row
        counts["asked"] += 1
        if row["error"] == "refusal":
            counts["refusals"] += 1
        elif row["error"]:
            counts["errors"] += 1
            log(f"{k[0]}: {row['error']} — stopping after API error")
            break
        log(f"{counts['asked']}: {k[0]} ({row['stop_reason']}, {row['seconds']:.1f}s)")
    return counts


# ---- HTTP API relay for agent arm -------------------------------------------


def relay_spent_usd(log_path: str | Path) -> float:
    p = Path(log_path)
    if not p.exists():
        return 0.0
    return sum(
        float(json.loads(line).get("cost_usd") or 0.0)
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


class FrontierRelay:
    """Validates model/effort + optional spending cap and forwards agent turns to the Anthropic API."""

    def __init__(
        self,
        ask: Callable[[dict[str, Any]], dict[str, Any]],
        errors: tuple[type[Exception], ...],
        log_path: str | Path,
        *,
        allowed_model: str = DEFAULT_FRONTIER_MODEL,
        allowed_effort: str = DEFAULT_FRONTIER_EFFORT,
        limit_usd: float | None = None,
    ) -> None:
        self.ask = ask
        self.errors = errors
        self.log_path = Path(log_path)
        self.allowed_model = allowed_model
        self.allowed_effort = allowed_effort
        self.limit_usd = limit_usd
        self.lock = threading.Lock()
        self.spent = relay_spent_usd(self.log_path)

    def _validate(self, request: Any) -> str | None:
        if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
            return "the request is not a Messages request"
        if request.get("model") != self.allowed_model:
            return f"the model must be {self.allowed_model}, not {request.get('model')!r}"
        if (request.get("output_config") or {}).get("effort") != self.allowed_effort:
            return f"the effort must be {self.allowed_effort}"
        return None

    def _log(self, row: dict[str, Any]) -> None:
        with self.lock:
            self.spent += float(row.get("cost_usd") or 0.0)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"date": _utc_now(), **row}) + "\n")

    def handle(self, request: Any) -> tuple[int, dict[str, Any]]:
        err = self._validate(request)
        if err is not None:
            return 400, {"error": err}
        if self.limit_usd is not None and self.spent >= self.limit_usd:
            return 402, {"error": f"relay spending limit of {self.limit_usd:.2f} USD reached"}
        t0 = time.perf_counter()
        try:
            message = self.ask(request)
        except self.errors as exc:
            msg = f"{type(exc).__name__}: {exc}"[:500]
            self._log({"seconds": time.perf_counter() - t0, "error": msg})
            return 502, {"error": msg}
        usage = {f: (message.get("usage") or {}).get(f) or 0 for f in USAGE_FIELDS}
        cost = usage_cost(usage, self.allowed_model)
        self._log(
            {
                "seconds": time.perf_counter() - t0,
                "id": message.get("id"),
                "model": message.get("model"),
                "stop_reason": message.get("stop_reason"),
                "turn": sum(m.get("role") == "assistant" for m in request["messages"]) + 1,
                "usage": usage,
                "cost_usd": cost,
            }
        )
        return 200, message


def make_relay_server(relay: FrontierRelay, port: int = DEFAULT_RELAY_PORT) -> http.server.ThreadingHTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(length))
            except ValueError:
                status, answer = 400, {"error": "the request is not JSON"}
            else:
                status, answer = relay.handle(req)
            body = json.dumps(answer).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    return http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
