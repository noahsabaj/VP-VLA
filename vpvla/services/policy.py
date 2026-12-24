"""VP-VLA policy server, which answers the waiting requests of several workers in one batch, and its client."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from vpvla.policy_io import IMAGE_SIZE
from vpvla.processes import exit_with_launcher

from .rpc import ServiceClient, enable_tf32, serve, service_args


def make_policy_handlers(
    policy: Any,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[list[dict[str, Any]]], list[dict[str, Any]]]]:
    """Answer one request, or a list of them in one batch, with the normalized actions for its example."""

    def handle_batch(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        actions = policy.predict_action(examples=[req["example"] for req in reqs])["normalized_actions"]
        return [{"normalized_actions": chunk} for chunk in actions]

    return lambda req: handle_batch([req])[0], handle_batch


def _compile_vla(vla: Any, max_batch_size: int) -> None:
    import torch

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    for name, layers in vla.qwen_vl_interface.model.named_modules():
        if isinstance(layers, torch.nn.ModuleList) and name.endswith(("layers", "blocks")):
            dynamic = True if (name.endswith("layers") or max_batch_size > 1) else None
            for layer in layers:
                layer.forward = torch.compile(layer.forward, dynamic=dynamic)

    image = np.zeros((*IMAGE_SIZE[::-1], 3), dtype=np.uint8)
    for lang in ("warm up", "warm up the compiled layers with a longer prompt"):
        vla.predict_action(examples=[{"image": [image, image], "lang": lang}])
    if max_batch_size > 1:
        vla.predict_action(
            examples=[
                {"image": [image, image], "lang": "warm up batch"},
                {"image": [image, image], "lang": "warm up batch with a longer prompt"},
            ]
        )
    logging.info("Compiled QwenOFT VLM layers (max_batch_size=%d)", max_batch_size)


class PolicyClient(ServiceClient):
    KIND = "vla"

    def predict(self, example: dict[str, Any]) -> np.ndarray:
        """Normalized actions (steps, 7) for what `vpvla.policy_io.policy_input` returns."""
        return self._rpc.call({"example": example})["normalized_actions"]


def main() -> None:
    run, socket = service_args()
    batch = run.spec.execution.workers  # each worker has one request at a time

    import torch

    from starVLA.model.framework.base_framework import baseframework

    enable_tf32()
    weights, config, base = (run.inputs[role].path for role in ("policy", "policy_config", "policy_base"))
    vla = baseframework.from_pretrained(weights, config, base).to(torch.bfloat16).to("cuda").eval()
    hf_config = vla.qwen_vl_interface.model.config
    for cfg in (hf_config, getattr(hf_config, "text_config", None), getattr(hf_config, "vision_config", None)):
        if cfg is not None:
            cfg._attn_implementation = "sdpa"
    _compile_vla(vla, batch)
    serve(socket, *make_policy_handlers(vla), batch)


if __name__ == "__main__":
    exit_with_launcher()
    main()
