"""Tests for vpvla.services: RPC transport, visual prompts, SAM 3.1, VLM, and mimic-video."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vpvla.services.mimic_video import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    MimicRpcClient,
    MimicSessions,
    checkpoint_files,
    scale_gripper_opening,
)
from vpvla.services.rpc import RpcClient, packb, unpackb
from vpvla.services.sam31 import SAMClient, make_sam_handler
from vpvla.services.visual_prompts import (
    extract_place_target,
    extract_target_from_task,
    filter_top_score,
    overlay_boxes,
    overlay_crosshair,
    render_visual_prompt,
)
from vpvla.services.vlm import (
    VLMClient,
    build_subtask_detection_prompt,
    build_task_decomposition_prompt,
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


def test_visual_prompts_and_text_extraction() -> None:
    assert extract_target_from_task("put the spoon on the towel") == "spoon"
    assert extract_target_from_task("stack the green block on the yellow block") == "green block"
    assert extract_target_from_task("put carrot on plate") == "carrot"
    assert extract_place_target("put the spoon on the towel") == "towel"
    assert extract_place_target("put eggplant into yellow basket") == "yellow basket"
    assert extract_place_target("open drawer") is None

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
    rendered = render_visual_prompt(client, img, "spoon", "towel", batch_prompts=True)
    assert rendered.shape == img.shape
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
