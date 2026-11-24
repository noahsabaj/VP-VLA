"""Unified dynamic-batching QwenOFT / starVLA policy RPC server.

Replaces the legacy single-request `deployment/model_server/server_policy.py` with
`vpvla.services.rpc.RpcServer`:
- Dynamically micro-batches concurrent `predict_action` requests across K sim workers into one
  vectorized GPU forward pass (`examples=[e_1, ..., e_B]`), while dispatching immediately with
  0 ms wait when only 1 worker is connected (e.g. solo energy runs).
- Supports Unix domain sockets + POSIX shared-memory image transfers.
- Preserves exact wire compatibility (`{"status": "ok", "ok": True, "data": {"normalized_actions": ...}}`).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from .rpc import RpcServer

_META_KEYS = frozenset({"type", "request_id"})


def _infer_kwargs(req: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in req.items() if k not in _META_KEYS and k != "examples"}


def _compat_key(kwargs: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    items: list[tuple[str, Any]] = []
    for k in sorted(kwargs):
        v = kwargs[k]
        items.append((k, v if isinstance(v, (bool, int, float, str, type(None))) else repr(v)))
    return tuple(items)


def _ok_reply(req_id: Any, data: dict[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "ok": True, "type": "inference_result", "request_id": req_id, "data": data}


def make_policy_handlers(
    policy: Any,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[list[dict[str, Any]]], list[dict[str, Any]]]]:
    """Build `(handle_one, handle_batch)` RPC handlers wrapping a starVLA policy."""

    def handle_one(req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("request_id", "default")
        mtype = req.get("type", "infer")
        if mtype == "ping":
            return {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}
        if mtype not in ("infer", "predict_action"):
            raise ValueError(f"Unsupported policy RPC type: {mtype!r}")
        payload = {k: v for k, v in req.items() if k not in _META_KEYS}
        output = policy.predict_action(**payload)
        return _ok_reply(req_id, output)

    def handle_batch(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results: list[dict[str, Any] | None] = [None] * len(reqs)
        groups: dict[tuple[tuple[str, Any], ...], list[tuple[int, Any, list[dict[str, Any]], dict[str, Any]]]] = {}

        for idx, req in enumerate(reqs):
            req_id = req.get("request_id", "default")
            mtype = req.get("type", "infer")
            if mtype == "ping":
                results[idx] = {"status": "ok", "ok": True, "type": "ping", "request_id": req_id}
                continue
            if mtype not in ("infer", "predict_action"):
                raise ValueError(f"Unsupported policy RPC type: {mtype!r}")
            examples = req.get("examples")
            if not isinstance(examples, list) or not examples:
                results[idx] = handle_one(req)
                continue
            kw = _infer_kwargs(req)
            groups.setdefault(_compat_key(kw), []).append((idx, req_id, examples, kw))

        for entries in groups.values():
            if len(entries) == 1:
                idx, req_id, examples, kw = entries[0]
                results[idx] = _ok_reply(req_id, policy.predict_action(examples=examples, **kw))
                continue

            flat_examples: list[dict[str, Any]] = []
            spans: list[tuple[int, Any, int, int]] = []
            for idx, req_id, examples, _ in entries:
                start = len(flat_examples)
                flat_examples.extend(examples)
                spans.append((idx, req_id, start, len(flat_examples)))

            batch_out = policy.predict_action(examples=flat_examples, **entries[0][3])
            norm_actions = batch_out["normalized_actions"]
            extra = {k: v for k, v in batch_out.items() if k != "normalized_actions"}
            for idx, req_id, start, end in spans:
                sliced: dict[str, Any] = {"normalized_actions": np.ascontiguousarray(norm_actions[start:end])}
                for k, v in extra.items():
                    if isinstance(v, np.ndarray) and v.shape[:1] == (len(flat_examples),):
                        sliced[k] = np.ascontiguousarray(v[start:end])
                    else:
                        sliced[k] = v
                results[idx] = _ok_reply(req_id, sliced)

        return [r if r is not None else {} for r in results]

    return handle_one, handle_batch


def _compile_vla(vla: Any, max_batch_size: int) -> None:
    import torch

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
    for name, layers in vla.qwen_vl_interface.model.named_modules():
        if isinstance(layers, torch.nn.ModuleList) and name.endswith(("layers", "blocks")):
            dynamic = True if (name.endswith("layers") or max_batch_size > 1) else None
            for layer in layers:
                layer.forward = torch.compile(layer.forward, dynamic=dynamic)

    image = np.zeros((224, 224, 3), dtype=np.uint8)
    for lang in ("warm up", "warm up the compiled layers with a longer prompt"):
        vla.predict_action(
            examples=[{"image": [image, image], "lang": lang}],
            do_sample=False,
            use_ddim=True,
            num_ddim_steps=10,
        )
    if max_batch_size > 1:
        vla.predict_action(
            examples=[
                {"image": [image, image], "lang": "warm up batch"},
                {"image": [image, image], "lang": "warm up batch with a longer prompt"},
            ],
            do_sample=False,
            use_ddim=True,
            num_ddim_steps=10,
        )
    logging.info("Compiled QwenOFT VLM layers (max_batch_size=%d)", max_batch_size)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified dynamic-batching QwenOFT policy RPC server")
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--unix-socket", type=str, default=None)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--attn", type=str, default=None, choices=["flash_attention_2", "sdpa"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--batch-wait-ms", type=float, default=6.0)
    parser.add_argument("--no-shm", action="store_true")
    parser.add_argument("--idle_timeout", "--idle-timeout", dest="idle_timeout", type=int, default=1800)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)

    import torch

    from starVLA.model.framework.base_framework import baseframework

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vla = baseframework.from_pretrained(args.ckpt_path)
    if args.use_bf16:
        vla = vla.to(torch.bfloat16)
    vla = vla.to("cuda").eval()

    if args.attn:
        hf_config = vla.qwen_vl_interface.model.config
        for cfg in (hf_config, getattr(hf_config, "text_config", None), getattr(hf_config, "vision_config", None)):
            if cfg is not None:
                cfg._attn_implementation = args.attn
        logging.info("Policy attention implementation: %s", args.attn)

    if args.compile:
        _compile_vla(vla, args.max_batch_size)

    handle_one, handle_batch = make_policy_handlers(vla)
    RpcServer(
        handler=handle_one,
        batch_handler=handle_batch,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
        use_shm=False if args.no_shm else None,
        metadata={"service": "policy", "env": "simpler_env"},
        idle_timeout=args.idle_timeout,
    ).serve_forever()


if __name__ == "__main__":
    main()
