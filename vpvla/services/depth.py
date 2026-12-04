"""Scale-aligned monocular depth completion RPC service (Depth Anything V2) for missing-depth ablations.

Preempts the IROS reviewer question: when an object has missing RGB-D depth (`valid_depth_frac < 0.3`),
can monocular depth completion (Depth Anything V2 aligned per-frame to valid surrounding sensor depth)
rescue the motion planner, or does routing to the RGB-only VLA still win?
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.sim.timing import METER, ModelMeter

from .rpc import RpcClient, RpcServer

DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def align_monocular_depth(
    sensor_depth: np.ndarray,
    mono_pred: np.ndarray,
    *,
    fill_mask: np.ndarray | None = None,
    min_depth: float = 0.05,
    max_depth: float = 2.0,
) -> np.ndarray:
    """Align raw monocular depth/disparity `mono_pred` onto valid `sensor_depth` pixels via robust OLS.

    Fits `sensor_z ≈ a * mono_pred + b` (handles both metric depth and inverse-depth/disparity signs
    automatically) using valid sensor pixels with iterative outlier trimming, then fills missing pixels
    inside `fill_mask` (or all invalid pixels if `fill_mask` is None).
    """
    sensor = np.asarray(sensor_depth, dtype=np.float64)
    mono = np.asarray(mono_pred, dtype=np.float64)
    if mono.shape != sensor.shape:
        import cv2

        mono = cv2.resize(mono.astype(np.float32), (sensor.shape[1], sensor.shape[0]), interpolation=cv2.INTER_LINEAR)
        mono = mono.astype(np.float64)

    valid = np.isfinite(sensor) & (sensor > min_depth) & (sensor < max_depth) & np.isfinite(mono)
    out = sensor.copy()
    target_fill = (sensor <= 1e-3) if fill_mask is None else (np.asarray(fill_mask, dtype=bool) & (sensor <= 1e-3))
    if not target_fill.any() or valid.sum() < 20:
        return out

    # Prefer surrounding valid pixels in a dilated neighborhood when available for tighter local accuracy
    local_valid = valid
    if fill_mask is not None:
        try:
            import cv2

            dilated = cv2.dilate(np.asarray(fill_mask, dtype=np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
            ring = valid & dilated & ~np.asarray(fill_mask, dtype=bool)
            if ring.sum() >= 100:
                local_valid = ring
        except Exception:
            pass

    x = mono[local_valid]
    y = sensor[local_valid]
    # Subsample deterministically if huge so alignment stays < 1 ms
    if len(x) > 8000:
        step = len(x) // 8000
        x = x[::step]
        y = y[::step]

    # Two-pass trimmed least squares (rejects > 2.5*MAD depth-edge outliers)
    def fit_linear(xv: np.ndarray, yv: np.ndarray) -> tuple[float, float]:
        vx = float(np.var(xv))
        if vx < 1e-12:
            return 0.0, float(np.median(yv))
        mx, my = float(np.mean(xv)), float(np.mean(yv))
        a = float(np.mean((xv - mx) * (yv - my)) / vx)
        b = my - a * mx
        return a, b

    a, b = fit_linear(x, y)
    resid = np.abs(y - (a * x + b))
    mad = float(np.median(resid)) + 1e-6
    inliers = resid <= max(0.02, 2.5 * mad)
    if inliers.sum() >= 20:
        a, b = fit_linear(x[inliers], y[inliers])

    filled = np.clip(a * mono[target_fill] + b, min_depth, max_depth)
    out[target_fill] = filled
    return out


class DepthModel:
    """HuggingFace monocular depth estimator with LRU frame cache and bf16 inference."""

    def __init__(
        self,
        model_id: str = DEFAULT_DEPTH_MODEL,
        device: str = "cuda",
        cache_size: int = 16,
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.model_id = model_id
        self.device = device
        self._cache_size = max(1, int(cache_size))
        self._cache: collections.OrderedDict[tuple[tuple[int, ...], bytes], np.ndarray] = collections.OrderedDict()

        logging.info("Loading monocular depth model %s on %s", model_id, device)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        self._use_bf16 = str(device).startswith("cuda") and torch.cuda.is_available()

    def predict(self, image: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        from PIL import Image

        arr = np.ascontiguousarray(image)
        key = (arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=16).digest())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        pil_img = Image.fromarray(arr).convert("RGB")
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            if self._use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = self.model(**inputs).predicted_depth
            else:
                pred = self.model(**inputs).predicted_depth
            pred = (
                F.interpolate(
                    pred.unsqueeze(1).float(),
                    size=arr.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                )
                .squeeze(0)
                .squeeze(0)
            )
        depth_np = pred.cpu().numpy().astype(np.float32)
        self._cache[key] = depth_np
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return depth_np


def make_depth_handler(model: Any):
    def handle(req: dict[str, Any]) -> dict[str, Any]:
        image = req.get("image")
        if image is None:
            raise ValueError("Missing 'image' in depth request")
        return {"depth": model.predict(image)}

    return handle


class DepthClient:
    """Thin RPC client for monocular depth completion."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10096,
        *,
        unix_socket: str | Path | None = None,
        use_shm: bool | None = None,
        meter: ModelMeter = METER,
        rpc: RpcClient | None = None,
    ) -> None:
        self._rpc = rpc or RpcClient(
            host,
            port,
            unix_socket=unix_socket,
            use_shm=use_shm,
            meter_kind="depth",
            meter=meter,
        )
        self.server_metadata = self._rpc.server_metadata

    def predict(self, image: np.ndarray) -> np.ndarray:
        reply = self._rpc.call({"image": np.ascontiguousarray(image)})
        return np.asarray(reply["depth"], dtype=np.float32)

    def close(self) -> None:
        self._rpc.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scale-aligned monocular depth completion RPC server")
    parser.add_argument("--model-id", type=str, default=DEFAULT_DEPTH_MODEL)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10096)
    parser.add_argument("--unix-socket", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--no-shm", action="store_true")
    parser.add_argument("--idle-timeout", type=int, default=-1)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, force=True)
    if args.tf32:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = DepthModel(model_id=args.model_id, device=args.device)
    RpcServer(
        handler=make_depth_handler(model),
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
        use_shm=False if args.no_shm else None,
        metadata={"service": "depth", "model": args.model_id},
        idle_timeout=args.idle_timeout,
    ).serve_forever()


if __name__ == "__main__":
    main()
