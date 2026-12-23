"""Tests for vpvla.services: RPC transport, visual prompts, SAM 3.1, VLM, and mimic-video."""

from __future__ import annotations

import contextlib
import os
import socket
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace
from typing import Any

import msgpack
import numpy as np
import pytest
from helpers import serve_in_thread, socket_path

from vpvla.runner.servers import allocate_ports
from vpvla.scenes.instructions import INSTRUCTION_SETS, OWN_INSTRUCTIONS
from vpvla.scenes.specs import TASKS
from vpvla.services import sam31, vlm
from vpvla.services.cache import LruCache, image_digest
from vpvla.services.depth import align_monocular_depth
from vpvla.services.mimic_video import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    MimicRpcClient,
    MimicSessions,
    checkpoint_files,
    scale_gripper_opening,
)
from vpvla.services.rpc import RpcClient, RpcServer, _attach_reader, packb, unpackb
from vpvla.services.sam31 import SAM31Model, SAMClient, _cache_text_features, make_sam_handler
from vpvla.services.visual_prompts import (
    VisualPromptOverlay,
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_place_target,
    extract_target_from_task,
    filter_top_score,
    overlay_boxes,
    overlay_crosshair,
    split_subtasks,
)
from vpvla.services.vlm import (
    VLMClient,
    VLMModel,
    build_subtask_detection_prompt,
    build_task_decomposition_prompt,
    clean_mark,
    make_vlm_handler,
    parse_subtask_detection_response,
    parse_task_decomposition_response,
)
from vpvla.sim.timing import ModelMeter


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


def _local_rpc(handler, meter_kind: str, meter: ModelMeter, metadata: dict[str, Any] | None = None) -> RpcClient:
    return RpcClient(
        "127.0.0.1",
        0,
        meter_kind=meter_kind,
        meter=meter,
        _ws=_InMemoryWs(handler),
        _metadata=metadata or {},
    )


def test_rpc_pack_unpack_and_timing() -> None:
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    payload = {"arr": arr, "scalar": np.float64(2.5), "text": "ok"}
    unpacked = unpackb(packb(payload))
    np.testing.assert_array_equal(unpacked["arr"], arr)
    assert unpacked["scalar"] == pytest.approx(2.5)
    assert unpacked["text"] == "ok"

    with pytest.raises(ValueError, match="Unsupported dtype"):
        packb({"bad": np.array(["a", "b"], dtype=object)})

    meter = ModelMeter()
    rpc = _local_rpc(lambda req: {"echo": req["v"] + 1}, "sam", meter, {"model": "SAM31Model"})
    assert rpc.call({"v": 41}) == {"echo": 42}
    assert meter.snapshot()["sam"]["calls"] == 1
    assert rpc.server_metadata["model"] == "SAM31Model"

    err_rpc = _local_rpc(lambda req: {"error": "boom"}, "sam", meter)
    with pytest.raises(RuntimeError, match="boom"):
        err_rpc.call({})


LARGE = np.arange(200 * 200 * 3, dtype=np.uint32).astype(np.uint8).reshape(200, 200, 3)


def _echo(req: dict[str, Any]) -> dict[str, Any]:
    if req.get("fail"):
        raise ValueError("deep failure")
    time.sleep(req.get("sleep", 0.0))
    return {"image": req.get("image", LARGE)}


@contextlib.contextmanager
def _endpoint(kind: str) -> Iterator[dict[str, Any]]:
    """Address arguments that RpcServer and RpcClient share."""
    if kind == "tcp":
        yield {"port": allocate_ports(1)[0]}
    else:
        with socket_path() as path:
            yield {"unix_socket": path}


def _connect(address: dict[str, Any], **kwargs: Any) -> RpcClient:
    return RpcClient(**address, connect_timeout=10.0, retry_interval=0.02, **kwargs)


@pytest.mark.skipif(os.name != "posix", reason="Unix sockets and POSIX shared memory")
@pytest.mark.parametrize("max_batch_size", [1, 4])
@pytest.mark.parametrize("shm", [True, False])
@pytest.mark.parametrize("kind", ["tcp", "unix"])
def test_rpc_transport_round_trip_and_errors(kind, shm, max_batch_size, caplog) -> None:
    batch_sizes: list[int] = []

    def echo_batch(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        batch_sizes.append(len(reqs))
        return [_echo(r) for r in reqs]

    with _endpoint(kind) as address:
        server = RpcServer(
            handler=_echo,
            batch_handler=echo_batch,
            max_batch_size=max_batch_size,
            batch_wait_ms=500.0,
            use_shm=shm,
            **address,
        )
        with serve_in_thread(server):
            client = _connect(address)
            assert client.shm_enabled is shm
            np.testing.assert_array_equal(client.call({"image": LARGE[::-1]})["image"], LARGE[::-1])

            client._ws.send(packb({}))
            raw = client._ws.recv()
            assert (b"__shm_ndarray__" in raw) is shm

            with pytest.raises(RuntimeError, match="deep failure") as err:
                client.call({"fail": True})
            assert "Server traceback" in str(err.value) and "in _echo" in str(err.value)
            assert "deep failure" in caplog.text and "in _echo" in caplog.text
            np.testing.assert_array_equal(client.call({})["image"], LARGE)  # the connection survives

            other = _connect(address)
            with ThreadPoolExecutor(2) as pool:
                replies = list(pool.map(lambda c: c.call({}), (client, other)))
            assert all(np.array_equal(r["image"], LARGE) for r in replies)
            assert batch_sizes == ([] if max_batch_size == 1 else [2])

            sent = client._shm_send._slots[0].name if shm else None
            client.close()
            other.close()
            _wait_until(lambda: server._active_connections == 0)
            if shm:
                for name in (sent, msgpack.unpackb(raw)["image"][b"name"]):
                    with pytest.raises(FileNotFoundError):
                        _attach_reader(name)


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert condition()


@pytest.mark.parametrize("max_batch_size", [1, 4])
def test_idle_server_stops_only_without_clients(max_batch_size) -> None:
    with _endpoint("tcp") as address:
        server = RpcServer(
            handler=_echo,
            batch_handler=lambda reqs: [_echo(r) for r in reqs],
            max_batch_size=max_batch_size,
            idle_timeout=1.0,
            **address,
        )
        with serve_in_thread(server) as thread:
            client = _connect(address)
            time.sleep(1.6)
            client.call({})  # a connected client may be quiet for longer than the timeout
            client.call({"sleep": 1.6})  # and a request may run for longer
            time.sleep(0.6)
            client.call({})
            client.close()
            thread.join(timeout=0.7)  # past the next check, which runs every 0.5 s
            assert thread.is_alive()  # the timeout starts when the last client leaves
            thread.join(timeout=5.0)
            assert not thread.is_alive()


def test_idle_server_without_any_client_stops() -> None:
    with (
        _endpoint("tcp") as address,
        serve_in_thread(RpcServer(handler=_echo, idle_timeout=0.4, **address)) as thread,
    ):
        thread.join(timeout=5.0)
        assert not thread.is_alive()


@pytest.mark.skipif(os.name != "posix", reason="POSIX shared memory")
def test_client_without_shm_gets_inline_replies() -> None:
    with _endpoint("tcp") as address, serve_in_thread(RpcServer(handler=_echo, **address)):
        for use_shm in (False, None):
            client = _connect(address, use_shm=use_shm)
            np.testing.assert_array_equal(client.call({})["image"], LARGE)
            client._ws.send(packb({}))
            assert (b"__shm_ndarray__" in client._ws.recv()) is (use_shm is None)
            client.close()


@pytest.mark.parametrize("max_batch_size", [1, 4])
def test_client_that_leaves_during_a_call_is_not_a_handler_error(max_batch_size, caplog) -> None:
    with _endpoint("tcp") as address:
        server = RpcServer(
            handler=_echo, batch_handler=lambda reqs: [_echo(r) for r in reqs], max_batch_size=max_batch_size, **address
        )
        with serve_in_thread(server):
            client = _connect(address)
            client._ws.send(packb({"sleep": 0.3}))
            client._ws.socket.shutdown(socket.SHUT_RDWR)
            _wait_until(lambda: server._active_connections == 0)
    assert "RPC handler error" not in caplog.text


def test_client_bypasses_proxies_and_keeps_their_variables(monkeypatch) -> None:
    proxy = "http://127.0.0.1:9"
    for name in ("HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, proxy)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    with _endpoint("tcp") as address, serve_in_thread(RpcServer(handler=_echo, **address)):
        client = _connect(address)
        client.call({})
        client.close()
    assert os.environ["HTTP_PROXY"] == os.environ["ALL_PROXY"] == proxy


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

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    cross = overlay_crosshair(img, fm)
    assert cross[15, 15, 0] == 255  # red dot at centroid
    boxed = overlay_boxes(img, fb)
    assert boxed[12, 12, 0] == 255  # red box corner


def test_overlay_pixels_match_training() -> None:
    training = pytest.importorskip("starVLA.dataloader.visual_prompt_utils")
    rng = np.random.default_rng(0)
    for _ in range(100):
        h, w = rng.integers(40, 160, size=2)
        image = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        y, x = rng.integers(0, h), rng.integers(0, w)
        mask[y : y + rng.integers(1, 40), x : x + rng.integers(1, 40)] = 1
        mask &= rng.random((h, w)) < 0.8
        x1, y1 = rng.uniform(-10, w), rng.uniform(-10, h)
        box = np.array([x1, y1, x1 + rng.uniform(1, 60), y1 + rng.uniform(1, 60)], dtype=np.float32)
        overlay = VisualPromptOverlay(
            grasp_masks=mask[None], grasp_boxes=box[None], place_masks=mask[None], place_boxes=box[None]
        )
        np.testing.assert_array_equal(
            apply_visual_prompt_overlay(image, overlay), training.apply_visual_prompts(image, mask, box)
        )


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


def test_sam31_handler_and_client() -> None:
    class FakeSAM:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], float]] = []

        def segment(self, image, text_prompt, threshold=0.5, mask_threshold=0.5):
            return self.segment_many(image, [text_prompt], threshold, mask_threshold)[0]

        def segment_many(self, image, text_prompts, threshold=0.5, mask_threshold=0.5):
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
    meter = ModelMeter()
    client = SAMClient(rpc=_local_rpc(make_sam_handler(fake), "sam", meter, {"model": "SAM31Model"}))
    assert client.model_name == "SAM31Model"

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    overlay = detect_visual_prompt(client, img, "spoon", "towel", batch_prompts=True)
    rendered = apply_visual_prompt_overlay(img, overlay)
    np.testing.assert_array_equal(
        rendered, overlay_boxes(overlay_crosshair(img, overlay.grasp_masks), overlay.place_boxes)
    )
    assert rendered.any() and not img.any()
    assert fake.calls == [(["spoon", "towel"], 0.5)]
    assert meter.snapshot()["sam"]["calls"] == 1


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

    meter = ModelMeter()
    client = VLMClient(rpc=_local_rpc(make_vlm_handler(FakeVLM()), "vlm", meter))
    assert client.decompose_task("task") == ["pick for task"]
    assert client.generate([np.zeros((8, 8, 3), dtype=np.uint8)], "hi") == {"text": "len=1"}
    assert client.detect_subtask(None, np.zeros((8, 8, 3), dtype=np.uint8), "t", "s")["target_object"] == "spoon"
    assert meter.snapshot()["vlm"]["calls"] == 3


@pytest.mark.parametrize(
    ("text", "mark"), [("the plate", "the plate"), (" null ", None), ("None", None), ("", None), (None, None)]
)
def test_clean_mark(text, mark) -> None:
    assert clean_mark(text) == mark


def test_vlm_device_reaches_the_model(monkeypatch) -> None:
    pytest.importorskip("torch")
    device_maps: list[str] = []

    class FakePretrained:
        @classmethod
        def from_pretrained(cls, path, device_map=None, **kwargs):
            if device_map is not None:
                device_maps.append(device_map)
            return cls()

        def eval(self) -> None:
            pass

    fake = SimpleNamespace(Qwen3VLForConditionalGeneration=FakePretrained, AutoProcessor=FakePretrained)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    VLMModel("model")
    VLMModel("model", device="cuda:1")
    assert device_maps == ["auto", "cuda:1"]


def test_vlm_seed_offset_needs_per_query_seeding(monkeypatch, capsys) -> None:
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(vlm, "VLMModel", lambda **kwargs: built.append(kwargs))
    monkeypatch.setattr(vlm, "serve_rpc", lambda *args, **kwargs: None)
    monkeypatch.setattr(vlm.logging, "basicConfig", lambda **kwargs: None)
    with pytest.raises(SystemExit):
        vlm.main(["--seed-offset", "7"])
    assert "--seed-offset requires --seed-per-query" in capsys.readouterr().err
    vlm.main(["--seed-offset", "7", "--seed-per-query"])
    vlm.main([])
    assert [(b["seed_offset"], b["seed_per_query"], b["device"]) for b in built] == [
        (7, True, "auto"),
        (0, False, "auto"),
    ]


def test_mimic_sessions_and_client(tmp_path) -> None:
    assert scale_gripper_opening(GRIPPER_CLOSED) == pytest.approx(0.0)
    assert scale_gripper_opening(GRIPPER_OPEN) == pytest.approx(1.0)

    class FakeVAM:
        def __init__(self) -> None:
            self.action_buffer = None
            self.task = ""

        def reset(self, task: str) -> None:
            self.task = task
            self.action_buffer = None

        def step(self, image, task, pose, gripper):
            self.action_buffer = [1]
            return {
                "world_vector": np.array([0.01, 0.0, 0.0], dtype=np.float32),
                "rot_axangle": np.zeros(3, dtype=np.float32),
                "gripper": np.array([1.0], dtype=np.float32),
                "terminate_episode": np.array([0.0], dtype=np.float32),
            }

    sessions = MimicSessions(FakeVAM, limit=2)
    meter = ModelMeter()
    client = MimicRpcClient(rpc=_local_rpc(sessions.handle, "vla", meter))
    client.reset_session("s1", "put spoon on towel")
    reply = client.step_session(
        "s1", np.zeros((8, 8, 3), dtype=np.uint8), "put spoon on towel", np.zeros(3), np.array([1, 0, 0, 0]), 1.0
    )
    assert reply["new_chunk"] is True
    assert reply["world_vector"].shape == (3,)
    client.reset_session("s2", "t2")
    client.reset_session("s3", "t3")
    assert len(sessions) == 2  # s1 evicted by LRU limit
    client.end_session("s2")
    assert len(sessions) == 1

    with pytest.raises(FileNotFoundError, match="missing checkpoint files"):
        checkpoint_files(tmp_path)
