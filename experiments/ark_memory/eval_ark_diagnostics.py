"""Standalone P0 scaling benchmark & memory footprint diagnostics for Ark vs Full-KV vs Linear."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vpvla.live.ark import ArkConfig, ArkStack
from vpvla.live.ark_policy import ArkTemporalDiffusionConfig, ArkTemporalDiffusionPolicy
from vpvla.live.network import LiveDiffusionConfig


def benchmark_decode_scaling(
    *,
    horizons: tuple[int, ...] = (60, 120, 240, 360, 1000),
    device: str = "cuda",
    d_model: int = 256,
    num_layers: int = 3,
    num_heads: int = 8,
    num_kv_groups: int = 2,
    target_linear_frac: float = 0.85,
) -> dict[str, Any]:
    """Measure pure `ArkStack.step_decode` latency and carried memory across episode horizons."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    modes = [
        ("all_kv", "all_kv", 0.0),
        ("ark_15pct", "periodic_budget", target_linear_frac),
        ("all_linear", "all_linear", 1.0),
    ]
    results: dict[str, Any] = {"device": str(dev), "horizons": list(horizons), "modes": {}}
    max_t = max(horizons)
    tokens = torch.randn((max_t, 1, d_model), device=dev, dtype=torch.float32)

    for label, rmode, lin_frac in modes:
        cfg = ArkConfig(
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_groups=num_kv_groups,
            routing_mode=rmode,  # type: ignore[arg-type]
            target_linear_frac=lin_frac,
        )
        stack = ArkStack(cfg).to(dev).eval()
        # Warmup
        warm_cache = stack.init_cache(batch_size=1, device=dev)
        with torch.inference_mode():
            for i in range(10):
                stack.step_decode(tokens[i], warm_cache)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        cache = stack.init_cache(batch_size=1, device=dev)
        step_ms: list[float] = []
        by_horizon: dict[str, Any] = {}
        horizon_set = set(horizons)
        with torch.inference_mode():
            for t in range(1, max_t + 1):
                t0 = time.perf_counter()
                stack.step_decode(tokens[t - 1], cache)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                step_ms.append((time.perf_counter() - t0) * 1000.0)
                if t in horizon_set:
                    tail = step_ms[max(0, t - 20) : t]
                    by_horizon[str(t)] = {
                        "mean_step_ms_tail20": float(np.mean(tail)),
                        "median_step_ms_all": float(np.median(step_ms)),
                        "carried_scalars": cache.carried_scalars(),
                    }
        results["modes"][label] = by_horizon
    return results


def benchmark_policy_train_and_infer(
    *,
    device: str = "cuda",
    backbone: str = "resnet18",
    image_size: int = 160,
    batch_size: int = 16,
    seq_len: int = 64,
    steps: int = 25,
    use_bf16: bool = True,
    compile_encoder: bool = True,
) -> dict[str, Any]:
    """Measure end-to-end `ArkTemporalDiffusionPolicy` train throughput, VRAM, and online decode."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_amp = bool(use_bf16 and dev.type == "cuda")
    cfg = ArkTemporalDiffusionConfig(
        vision=LiveDiffusionConfig(image_size=image_size, backbone=backbone, chunk_horizon=5, execute_steps=2),
        ark=ArkConfig(d_model=256, num_layers=3, num_heads=8, num_kv_groups=2, target_linear_frac=0.85),
        seq_len=seq_len,
    )
    policy = ArkTemporalDiffusionPolicy(cfg).to(dev)
    if compile_encoder and dev.type == "cuda":
        policy.encoder = torch.compile(policy.encoder)  # type: ignore[assignment]
    opt = torch.optim.Adam(policy.parameters(), lr=3e-4)

    obs_rgb = torch.randint(0, 255, (batch_size, seq_len, 3, image_size, image_size), device=dev, dtype=torch.uint8)
    obs_state = torch.randn((batch_size, seq_len, 8), device=dev, dtype=torch.float32) * 0.1
    prev_act = torch.randn((batch_size, seq_len, 7), device=dev, dtype=torch.float32) * 0.01
    actions = torch.randn((batch_size, seq_len, 5, 7), device=dev, dtype=torch.float32) * 0.01
    chunk_mask = torch.ones((batch_size, seq_len, 5), device=dev, dtype=torch.float32)
    valid_mask = torch.ones((batch_size, seq_len), device=dev, dtype=torch.bool)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Warmup
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, _ = policy.compute_loss(obs_rgb, obs_state, actions, chunk_mask, valid_mask, prev_actions=prev_act)
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    last_metrics: dict[str, Any] = {}
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            loss, last_metrics = policy.compute_loss(
                obs_rgb, obs_state, actions, chunk_mask, valid_mask, prev_actions=prev_act
            )
        loss.backward()
        opt.step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    train_s = time.perf_counter() - t0
    peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0

    # Measure online observe_step vs sample_chunks_step latency
    policy.eval()
    cache = policy.init_cache(batch_size=1, device=dev)
    single_rgb = obs_rgb[0, 0]
    single_state = obs_state[0, 0]
    single_prev = prev_act[0, 0]
    obs_ms: list[float] = []
    infer_ms: list[float] = []
    for i in range(40):
        ts = time.perf_counter()
        if i % 2 == 0:
            policy.sample_chunks_step(single_rgb, single_state, cache, prev_action=single_prev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            infer_ms.append((time.perf_counter() - ts) * 1000.0)
        else:
            policy.observe_step(single_rgb, single_state, cache, prev_action=single_prev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            obs_ms.append((time.perf_counter() - ts) * 1000.0)

    return {
        "device": str(dev),
        "backbone": backbone,
        "image_size": image_size,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "supervised_steps_per_grad_step": batch_size * seq_len,
        "train_steps_per_sec": steps / max(train_s, 1e-6),
        "ms_per_train_step": 1000.0 * train_s / max(steps, 1),
        "supervised_steps_per_sec": (batch_size * seq_len * steps) / max(train_s, 1e-6),
        "peak_vram_gb": float(peak_gb),
        "median_infer_ms": float(np.median(infer_ms)),
        "median_observe_ms": float(np.median(obs_ms)),
        "last_metrics": last_metrics,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Ark scaling and throughput diagnostics")
    p.add_argument("--device", default="cuda")
    p.add_argument("--backbone", default="resnet18", choices=["tiny", "resnet18", "resnet34"])
    p.add_argument("--image-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    scaling = benchmark_decode_scaling(device=args.device)
    policy_res = benchmark_policy_train_and_infer(
        device=args.device,
        backbone=args.backbone,
        image_size=args.image_size,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        compile_encoder=not args.no_compile,
    )
    report = {"decode_scaling": scaling, "policy_benchmark": policy_res}
    print(json.dumps(report, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
