"""Unified WebSocket + msgpack RPC transport and model services (SAM 3.1, VLM, mimic-video)."""

from .rpc import RpcClient, RpcServer, packb, unpackb
from .visual_prompts import (
    extract_place_target,
    extract_target_from_task,
    overlay_boxes,
    overlay_crosshair,
    render_visual_prompt,
)

__all__ = [
    "RpcClient",
    "RpcServer",
    "extract_place_target",
    "extract_target_from_task",
    "overlay_boxes",
    "overlay_crosshair",
    "packb",
    "render_visual_prompt",
    "unpackb",
]
