"""Tests for vpvla.services: RPC transport, visual prompts, SAM 3.1 and VLM."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import msgpack
import numpy as np
import pytest
from helpers import rpc_server, serve_in_thread, socket_path

from vpvla.policy_io import draw_marks
from vpvla.scenes.instructions import INSTRUCTION_SETS, OWN_INSTRUCTIONS
from vpvla.scenes.specs import TASKS
from vpvla.services import sam31
from vpvla.services.cache import LruCache, image_digest
from vpvla.services.depth import align_monocular_depth
from vpvla.services.rpc import RpcClient, RpcServer, _attach_reader, packb, unpackb
from vpvla.services.sam31 import SAM31Model, SAMClient, _cache_text_features, make_sam_handler
from vpvla.services.visual_prompts import (
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_place_target,
    extract_target_from_task,
    filter_top_score,
    split_subtasks,
)
from vpvla.services.vlm import (
    VLMClient,
    build_subtask_detection_prompt,
    build_task_decomposition_prompt,
    clean_mark,
    make_vlm_handler,
    parse_subtask_detection_response,
    parse_task_decomposition_response,
)
from vpvla.sim.timing import METER


class _InMemoryWs:
    """In-memory fake sync websocket backed by an RPC handler."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self._reply: bytes | None = None
        self.closed = False

    def send(self, payload: bytes) -> None:
        req = unpackb(payload)
        self._reply = packb(self._handler(req))

    def recv(self) -> bytes:
        assert self._reply is not None
        out, self._reply = self._reply, None
        return out

    def close(self) -> None:
        self.closed = True


def test_rpc_pack_unpack_and_timing() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    payload = {"arr": arr, "scalar": np.float64(2.5), "text": "ok"}
    unpacked = unpackb(packb(payload))
    np.testing.assert_array_equal(unpacked["arr"], arr)
    assert unpacked["scalar"] == pytest.approx(2.5)
    assert unpacked["text"] == "ok"

    with pytest.raises(ValueError, match="Unsupported dtype"):
        packb({"bad": np.array(["a", "b"], dtype=object)})

    METER.reset()
    rpc = RpcClient(Path("memory"), "sam", _ws=_InMemoryWs(lambda req: {"echo": req["v"] + 1}))
    assert rpc.call({"v": 41}) == {"echo": 42}
    assert METER.snapshot()["sam"]["calls"] == 1

    err_rpc = RpcClient(Path("memory"), "sam", _ws=_InMemoryWs(lambda req: {"error": "boom"}))
    with pytest.raises(RuntimeError, match="unix://memory error: boom"):
        err_rpc.call({})


LARGE = np.arange(200 * 200 * 3, dtype=np.uint32).astype(np.uint8).reshape(200, 200, 3)


def _echo(req: dict[str, Any]) -> dict[str, Any]:
    if req.get("fail"):
        raise ValueError("deep failure")
    time.sleep(req.get("sleep", 0.0))
    return {"image": req.get("image", LARGE)}


def test_rpc_transport_round_trip_and_errors(caplog, monkeypatch) -> None:
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")  # of no use to a Unix socket
    with socket_path() as path:
        with serve_in_thread(RpcServer(_echo, path)):
            client = RpcClient(path, "sam")
            np.testing.assert_array_equal(client.call({"image": LARGE[::-1]})["image"], LARGE[::-1])

            client._ws.send(packb({}))
            raw = client._ws.recv()
            assert b"__shm_ndarray__" in raw

            with pytest.raises(RuntimeError, match="deep failure") as err:
                client.call({"fail": True})
            assert "Server traceback" in str(err.value) and "in _echo" in str(err.value)
            assert "deep failure" in caplog.text and "in _echo" in caplog.text
            np.testing.assert_array_equal(client.call({})["image"], LARGE)  # the connection survives

            names = [client._shm_send._slots[0].name, msgpack.unpackb(raw)["image"][b"name"]]
            client.close()
            _wait_until(lambda: not any(map(_shared, names)))
        assert not list(path.parent.iterdir())


def _shared(name: str) -> bool:
    try:
        _attach_reader(name)
    except FileNotFoundError:
        return False
    return True


def test_requests_of_several_workers_are_answered_one_at_a_time() -> None:
    """A model gives other numbers for the same request in a batch, so no handler may see what another worker asks."""
    running, start = [], threading.Barrier(4)

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        running.append(req["image"][0, 0, 0])
        time.sleep(0.01)
        assert running == [req["image"][0, 0, 0]]
        return {"image": req["image"][::-1], "seen": running.pop()}

    def ask(number: int) -> list[dict[str, Any]]:
        client = RpcClient(path, "sam")
        start.wait()
        try:
            return [client.call({"image": np.full_like(LARGE, number)}) for _ in range(5)]
        finally:
            client.close()

    with rpc_server(handler) as path, ThreadPoolExecutor(4) as workers:
        for number, replies in enumerate(workers.map(ask, range(4))):
            assert all(reply["seen"] == number and (reply["image"] == number).all() for reply in replies)


def test_the_name_of_a_socket_means_that_its_server_listens(monkeypatch) -> None:
    rename, named = os.rename, []

    def checked(src: Path, dst: Path) -> None:
        with socket.socket(socket.AF_UNIX) as probe:
            probe.connect(str(src))  # refused before the server listens
        named.append((dst, dst.exists()))
        rename(src, dst)

    monkeypatch.setattr("vpvla.services.rpc.os.rename", checked)
    with rpc_server(_echo) as path:
        assert named == [(path, False)]


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


def test_client_that_leaves_during_a_call_is_not_a_handler_error(caplog) -> None:
    answered = threading.Event()

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        reply = _echo(req)
        answered.set()
        return reply

    with rpc_server(handler) as path:
        client, other = RpcClient(path, "sam"), RpcClient(path, "sam")
        client._ws.send(packb({"sleep": 0.3}))
        client._ws.socket.shutdown(socket.SHUT_RDWR)
        assert answered.wait(5)
        other.call({})  # by now the server has tried to send the first reply
        other.close()
    assert "RPC handler error" not in caplog.text


def test_lru_cache_and_image_digest() -> None:
    cache = LruCache(2)
    computed: list[str] = []

    def get(key: str) -> str:
        return cache.get_or_compute(key, lambda: computed.append(key) or key.upper())

    assert [get(k) for k in ("a", "b", "a", "c", "a", "b")] == ["A", "B", "A", "C", "A", "B"]
    assert computed == ["a", "b", "c", "b"]  # "a" was used last when "c" arrived, so "b" left
    assert len(cache) == 2

    frame = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    assert image_digest(frame) == image_digest(frame.copy()) == image_digest(np.asfortranarray(frame))
    assert image_digest(frame) != image_digest(frame.reshape(4, 2, 3))


# The rule parser is a fixed baseline, so a change to any of these rows changes what recorded runs measured.
PARSED_INSTRUCTIONS = {
    "put the spoon on the towel": ("spoon", "towel"),
    "put carrot on plate": ("carrot", "plate"),
    "stack the green block on the yellow block": ("green block", "yellow block"),
    "put eggplant into yellow basket": ("eggplant", "yellow basket"),
    "place the spoon on the cloth": ("spoon", "cloth"),
    "set the carrot on the dish": ("set the carrot", "dish"),
    "put the green cube on top of the yellow cube": ("green cube", "top of the yellow cube"),
    "drop the eggplant into the basket": ("drop the eggplant", "basket"),
    "put the utensil on the towel": ("utensil", "towel"),
    "put the orange vegetable on the plate": ("orange vegetable", "plate"),
    "stack the green object on the yellow object": ("green object", "yellow object"),
    "put the purple vegetable into the basket": ("purple vegetable", "basket"),
    "the towel is where the spoon should go": ("towel is where the spoon should go", None),
    "the plate should get the carrot": ("plate should get the carrot", None),
    "the yellow block should end up under the green block": (
        "yellow block should end up under the green block",
        None,
    ),
    "the basket is where the eggplant goes": ("basket is where the eggplant goes", None),
    "put what you would eat soup with on the towel": ("what you would eat soup with", "towel"),
    "put the food that rabbits love on the plate": ("food that rabbits love", "plate"),
    "put the block that is the color of grass on the other block": ("block that is the color of grass", "other block"),
    "put the vegetable that baba ganoush is made from into the basket": (
        "vegetable that baba ganoush is made from",
        "basket",
    ),
    "put the spoon on the towel and the carrot on the plate": ("spoon", "towel and the carrot on the plate"),
    "put the carrot on the plate that is closer to the camera": ("carrot", "plate that is closer to the camera"),
    "put the carrot on the plate that is farther from the camera": ("carrot", "plate that is farther from the camera"),
    "put the sponge on the plate": ("sponge", "plate"),
    "put the soda can on the towel": ("soda can", "towel"),
    "put the eggplant on the plate": ("eggplant", "plate"),
    "put the carrot into the yellow basket": ("carrot", "yellow basket"),
    "put the vegetable that is not orange on the towel": ("vegetable that is not orange", "towel"),
    "put the carrot that is closer to the towel on the plate": ("carrot that is closer to the towel", "plate"),
    "put the yellow cube on the plate, then stack the green cube on it": (
        "yellow cube",
        "plate, then stack the green cube on it",
    ),
    "put the spoon on the towel, the carrot on the plate, and the green cube on the yellow cube": (
        "spoon",
        "towel, the carrot on the plate, and the green cube on the yellow cube",
    ),
    "put the spoon on the plate": ("spoon", "plate"),
    "put the carrot on the towel": ("carrot", "towel"),
}


def test_rule_parser_is_pinned_for_every_registered_instruction() -> None:
    registered = {spec.default_instruction for spec in TASKS.values()}
    registered.update(OWN_INSTRUCTIONS, *INSTRUCTION_SETS.values())
    assert registered == set(PARSED_INSTRUCTIONS)
    parsed = {i: (extract_target_from_task(i), extract_place_target(i)) for i in PARSED_INSTRUCTIONS}
    assert parsed == PARSED_INSTRUCTIONS


def test_visual_prompts_and_text_extraction() -> None:
    assert extract_target_from_task("put the can next to the apple") == "can"
    assert extract_place_target("open drawer") is None
    assert split_subtasks("Put the spoon on the towel, and the carrot on the plate") == [
        "Put the spoon on the towel",
        "the carrot on the plate",
    ]
    assert split_subtasks("") == [""]

    masks = np.zeros((2, 32, 32), dtype=np.uint8)
    masks[0, 10:15, 10:15] = 1
    masks[1, 12:20, 12:20] = 1
    boxes = np.array([[10, 10, 15, 15], [12, 12, 20, 20]], dtype=np.float32)
    scores = np.array([0.4, 0.9], dtype=np.float32)
    fm, fb = filter_top_score(masks, boxes, scores)
    assert fm.shape == (1, 32, 32)
    np.testing.assert_array_equal(fb[0], boxes[1])


def test_failed_local_depth_fit_raises(monkeypatch) -> None:
    import cv2

    sensor = np.full((48, 64), 0.6)
    mask = np.zeros((48, 64), dtype=bool)
    mask[16:32, 20:40] = True
    sensor[mask] = 0.0

    def broken(*args: Any) -> None:
        raise RuntimeError("dilation failed")

    monkeypatch.setattr(cv2, "dilate", broken)
    with pytest.raises(RuntimeError, match="dilation failed"):
        align_monocular_depth(sensor, np.ones((48, 64)), fill_mask=mask)


def test_sam_text_features_are_computed_once_per_prompt() -> None:
    calls: list[tuple[Any, ...]] = []

    def forward_text(captions, input_boxes=None, additional_text=None, device="cuda"):
        calls.append((tuple(captions), input_boxes, additional_text, device))
        return {"language_features": np.zeros(3), "language_mask": np.ones(3)}

    cached = _cache_text_features(forward_text, max_entries=2)
    for _ in range(5):
        for prompt in ("spoon", "towel"):
            state = {}
            state.update(cached([prompt], device="cpu"))  # as Sam3Processor.set_text_prompt does
            assert set(state) == {"language_features", "language_mask"}
            state.clear()  # as reset_all_prompts does
    assert calls == [(("spoon",), None, None, "cpu"), (("towel",), None, None, "cpu")]

    cached(["spoon"], device="cuda:1")
    cached(["spoon"], additional_text=["x"], device="cpu")
    cached(["spoon"], input_boxes="box", device="cpu")
    assert calls[2:] == [
        (("spoon",), None, None, "cuda:1"),
        (("spoon",), None, ["x"], "cpu"),
        (("spoon",), "box", None, "cpu"),
    ]
    cached(["spoon"], device="cpu")  # the oldest entry was evicted
    assert len(calls) == 6


def test_sam31_model_encodes_each_prompt_once_across_frames(monkeypatch) -> None:
    import torch

    encoded: list[list[str]] = []

    class Detector:
        def __init__(self) -> None:
            self.backbone = SimpleNamespace(forward_image=None, forward_text=self.forward_text)

        def forward_text(self, captions, input_boxes=None, additional_text=None, device="cuda"):
            encoded.append(captions)
            return {"language_features": len(captions[0])}

        def to(self, device):
            return self

        def eval(self):
            return self

    class Sam3Processor:
        def __init__(self, model, device) -> None:
            self.model, self.device = model, device

        def set_image(self, image) -> dict[str, Any]:
            return {"backbone_out": {}}

        def reset_all_prompts(self, state) -> None:
            state["backbone_out"].clear()

        def set_text_prompt(self, prompt, state) -> dict[str, Any]:
            state["backbone_out"].update(self.model.backbone.forward_text([prompt], device=self.device))
            score = torch.tensor([float(state["backbone_out"]["language_features"])])
            return {"masks_logits": torch.ones(1, 1, 2, 2), "boxes": torch.zeros(1, 4), "scores": score}

    for name in ("sam3", "sam3.model"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "sam3.model.sam3_image_processor", SimpleNamespace(Sam3Processor=Sam3Processor))
    monkeypatch.setattr(sam31, "_build_sam31_detector", Detector)
    monkeypatch.setattr(sam31, "_load_detector_weights", lambda detector, path: None)

    model = SAM31Model("unused.pt", device="cpu")
    for gray in range(3):
        replies = model.segment_many(np.full((2, 2, 3), gray, dtype=np.uint8), ["spoon", "red towel"])
        assert [float(reply["scores"][0]) for reply in replies] == [len("spoon"), len("red towel")]
    assert encoded == [["spoon"], ["red towel"]]


def test_a_mask_has_the_pixels_that_are_more_likely_than_not() -> None:
    import torch

    likely = torch.tensor([[[[0.0, 0.41, 0.499], [0.5, 0.501, 1.0]]], [[[0.45] * 3, [0.55] * 3]]])
    state = {"masks_logits": likely, "boxes": torch.zeros(2, 4), "scores": torch.tensor([0.9, 0.8])}
    found = sam31.state_to_result(state)
    assert found["masks"].tolist() == [[[0, 0, 0], [0, 1, 1]], [[0, 0, 0], [1, 1, 1]]]
    assert found["masks"].dtype == np.uint8 and found["num_masks"] == 2


def test_sam31_handler_and_client() -> None:
    class FakeSAM:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], float]] = []

        def segment_many(self, image, text_prompts, threshold):
            self.calls.append((list(text_prompts), threshold))
            h, w = image.shape[:2]
            out = []
            for _ in text_prompts:
                m = np.zeros((1, h, w), dtype=np.uint8)
                m[0, 4:12, 4:12] = 1
                out.append(
                    {
                        "masks": m,
                        "boxes": np.array([[4, 4, 12, 12]], dtype=np.float32),
                        "scores": np.array([0.85], dtype=np.float32),
                        "num_masks": 1,
                    }
                )
            return out

    fake = FakeSAM()
    METER.reset()
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    with rpc_server(make_sam_handler(fake)) as path:
        overlay = detect_visual_prompt(SAMClient(path), img, "spoon", "towel")
    rendered = apply_visual_prompt_overlay(img, overlay)
    np.testing.assert_array_equal(rendered, draw_marks(img, overlay.grasp_masks[0], overlay.place_boxes[0]))
    assert rendered.any() and not img.any()
    assert fake.calls == [(["spoon", "towel"], 0.5)]
    assert METER.snapshot()["sam"]["calls"] == 1


def test_vlm_prompts_parsers_and_client() -> None:
    p_det = build_subtask_detection_prompt(
        "put spoon on towel", "pick up spoon", "place spoon on towel", "CLOSED", True, "OPEN"
    )
    assert "GRIPPER: OPEN -> CLOSED" in p_det
    assert "put spoon on towel" in p_det
    p_dec = build_task_decomposition_prompt("put spoon on towel")
    assert '"subtasks"' in p_dec

    assert parse_task_decomposition_response('{"subtasks": ["pick spoon", "place spoon"]}') == [
        "pick spoon",
        "place spoon",
    ]
    assert parse_task_decomposition_response("not json") == []
    det = parse_subtask_detection_response(
        '{"reasoning": "held", "decision": "proceed", "target_object": "spoon", "target_location": "towel"}'
    )
    assert det["decision"] == "proceed" and det["target_location"] == "towel"
    assert parse_subtask_detection_response("bad")["decision"] == "continue"

    class FakeVLM:
        def decompose_task(self, task_description, max_new_tokens=256):
            return {"subtasks": [f"pick for {task_description}"], "raw_response": "{}"}

        def detect_subtask(self, **kwargs):
            return {"decision": "continue", "target_object": "spoon", "target_location": "towel", "reasoning": "ok"}

        def generate(self, images, prompt, max_new_tokens=384):
            return {"text": f"len={len(images)}"}

    METER.reset()
    with rpc_server(make_vlm_handler(FakeVLM())) as path:
        client = VLMClient(path)
        assert client.decompose_task("task") == ["pick for task"]
        assert client.generate([np.zeros((8, 8, 3), dtype=np.uint8)], "hi") == {"text": "len=1"}
        assert client.detect_subtask(None, np.zeros((8, 8, 3), dtype=np.uint8), "t", "s")["target_object"] == "spoon"
    assert METER.snapshot()["vlm"]["calls"] == 3


@pytest.mark.parametrize(
    ("text", "mark"), [("the plate", "the plate"), (" null ", None), ("None", None), ("", None), (None, None)]
)
def test_clean_mark(text, mark) -> None:
    assert clean_mark(text) == mark
