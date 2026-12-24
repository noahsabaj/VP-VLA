"""Unified dynamic-batching QwenOFT / starVLA policy RPC server."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.policy_io import IMAGE_SIZE
from vpvla.processes import exit_with_launcher

from .rpc import ServiceClient, enable_tf32, serve, service_parser

_META_KEYS = frozenset({"type", "request_id"})


def _parse(req: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split an inference request into its examples and the other `predict_action` arguments."""
    mtype = req.get("type", "infer")
    if mtype not in ("infer", "predict_action"):
        raise ValueError(f"Unsupported policy RPC type: {mtype!r}")
    examples = req.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("A policy request needs a non-empty 'examples' list")
    return examples, {k: v for k, v in req.items() if k not in _META_KEYS and k != "examples"}


def _compat_key(kwargs: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(
        (k, v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)) for k, v in sorted(kwargs.items())
    )


def _ok_reply(data: dict[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "ok": True, "type": "inference_result", "data": data}


def make_policy_handlers(
    policy: Any,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[list[dict[str, Any]]], list[dict[str, Any]]]]:
    """Build `(handle_one, handle_batch)` RPC handlers wrapping a starVLA policy."""

    def handle_batch(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any] | None] = [None] * len(reqs)
        groups: dict[tuple[tuple[str, Any], ...], list[tuple[int, list[dict[str, Any]], dict[str, Any]]]] = {}
        for idx, req in enumerate(reqs):
            examples, kw = _parse(req)
            groups.setdefault(_compat_key(kw), []).append((idx, examples, kw))

        for entries in groups.values():
            if len(entries) == 1:
                idx, examples, kw = entries[0]
                results[idx] = _ok_reply(policy.predict_action(examples=examples, **kw))
                continue

            flat_examples: list[dict[str, Any]] = []
            spans: list[tuple[int, int, int]] = []
            for idx, examples, _ in entries:
                start = len(flat_examples)
                flat_examples.extend(examples)
                spans.append((idx, start, len(flat_examples)))

            batch_out = policy.predict_action(examples=flat_examples, **entries[0][2])
            norm_actions = batch_out["normalized_actions"]
            extra = {k: v for k, v in batch_out.items() if k != "normalized_actions"}
            for idx, start, end in spans:
                sliced: dict[str, Any] = {"normalized_actions": np.ascontiguousarray(norm_actions[start:end])}
                for k, v in extra.items():
                    sliced[k] = (
                        np.ascontiguousarray(v[start:end])
                        if isinstance(v, np.ndarray) and v.shape[:1] == (len(flat_examples),)
                        else v
                    )
                results[idx] = _ok_reply(sliced)

        assert all(r is not None for r in results)
        return results

    def handle_one(req: dict[str, Any]) -> dict[str, Any]:
        return handle_batch([req])[0]

    return handle_one, handle_batch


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
        return self._rpc.call({"examples": [example]})["data"]["normalized_actions"][0]


def main() -> None:
    parser = service_parser()
    parser.add_argument("--ckpt_path", type=Path, required=True)
    parser.add_argument("--max-batch-size", type=int, required=True)
    args = parser.parse_args()

    import torch

    from starVLA.model.framework.base_framework import baseframework

    enable_tf32()
    vla = baseframework.from_pretrained(args.ckpt_path).to(torch.bfloat16).to("cuda").eval()
    hf_config = vla.qwen_vl_interface.model.config
    for cfg in (hf_config, getattr(hf_config, "text_config", None), getattr(hf_config, "vision_config", None)):
        if cfg is not None:
            cfg._attn_implementation = "sdpa"
    _compile_vla(vla, args.max_batch_size)
    serve(args.socket, *make_policy_handlers(vla), args.max_batch_size)


if __name__ == "__main__":
    exit_with_launcher()
    main()
