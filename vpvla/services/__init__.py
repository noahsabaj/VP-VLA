"""Unified WebSocket + msgpack RPC transport and model services.

Services: policy (QwenOFT), SAM 3.1, VLM, monocular depth and mimic-video.
"""

from .rpc import RpcClient, RpcServer, packb, unpackb
from .visual_prompts import extract_place_target, extract_target_from_task

__all__ = [
    "RpcClient",
    "RpcServer",
    "extract_place_target",
    "extract_target_from_task",
    "packb",
    "unpackb",
]
