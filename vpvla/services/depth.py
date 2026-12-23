"""Raw monocular depth prediction RPC service (Depth Anything V2) for missing-depth ablations.

The simulator worker fits the prediction to its sensor depth on the client side with `align_monocular_depth`.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import numpy as np

from vpvla.config import DEFAULT_DEPTH_MODEL

from .cache import LruCache, image_digest
from .rpc import ServiceClient, add_rpc_args, enable_tf32, serve_rpc


def align_monocular_depth(
    sensor_depth: np.ndarray,
    mono_pred: np.ndarray,
    *,
    fill_mask: np.ndarray | None = None,
    min_depth: float = 0.05,
    max_depth: float = 2.0,
) -> np.ndarray:
    """Fill missing `sensor_depth` from `mono_pred` with a trimmed least-squares fit, depth = a * pred + b.

    A model that predicts inverse depth is not linear in metric depth, so for it this fit is a first-order
    approximation. With `fill_mask`, only the ring of valid pixels around the object is fitted, which keeps
    the error small. The fit uses every valid pixel when that ring has fewer than 100.
    """
    import cv2

    sensor = np.asarray(sensor_depth, dtype=np.float64)
    mono = np.asarray(mono_pred, dtype=np.float64)
    if mono.shape != sensor.shape:
        mono = cv2.resize(
            mono.astype(np.float32), (sensor.shape[1], sensor.shape[0]), interpolation=cv2.INTER_LINEAR
        ).astype(np.float64)

    valid = np.isfinite(sensor) & (sensor > min_depth) & (sensor < max_depth) & np.isfinite(mono)
    out = sensor.copy()
    target_fill = (sensor <= 1e-3) if fill_mask is None else (np.asarray(fill_mask, dtype=bool) & (sensor <= 1e-3))
    if not target_fill.any() or valid.sum() < 20:
        return out

    local_valid = valid
    if fill_mask is not None:
        dilated = cv2.dilate(np.asarray(fill_mask, dtype=np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
        ring = valid & dilated & ~np.asarray(fill_mask, dtype=bool)
        if ring.sum() >= 100:
            local_valid = ring

    x, y = mono[local_valid], sensor[local_valid]
    if len(x) > 8000:
        step = len(x) // 8000
        x, y = x[::step], y[::step]

    def fit_linear(xv: np.ndarray, yv: np.ndarray) -> tuple[float, float]:
        vx = float(np.var(xv))
        if vx < 1e-12:
            return 0.0, float(np.median(yv))
        mx, my = float(np.mean(xv)), float(np.mean(yv))
        a = float(np.mean((xv - mx) * (yv - my)) / vx)
        return a, my - a * mx

    a, b = fit_linear(x, y)
    resid = np.abs(y - (a * x + b))
    inliers = resid <= max(0.02, 2.5 * (float(np.median(resid)) + 1e-6))
    if inliers.sum() >= 20:
        a, b = fit_linear(x[inliers], y[inliers])

    out[target_fill] = np.clip(a * mono[target_fill] + b, min_depth, max_depth)
    return out


class DepthModel:
    """HuggingFace monocular depth estimator with LRU frame cache and bf16 inference."""

    def __init__(self, model_id: str = DEFAULT_DEPTH_MODEL, device: str = "cuda", cache_size: int = 16) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.model_id, self.device = model_id, device
        self._cache = LruCache(cache_size)
        logging.info("Loading monocular depth model %s on %s", model_id, device)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
        self._use_bf16 = str(device).startswith("cuda") and torch.cuda.is_available()

    def predict(self, image: np.ndarray) -> np.ndarray:
        return self._cache.get_or_compute(image_digest(image), lambda: self._predict(image))

    def _predict(self, image: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        from PIL import Image

        arr = np.ascontiguousarray(image)
        inputs = {
            k: v.to(self.device)
            for k, v in self.processor(images=Image.fromarray(arr).convert("RGB"), return_tensors="pt").items()
        }
        with torch.inference_mode():
            if self._use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = self.model(**inputs).predicted_depth
            else:
                pred = self.model(**inputs).predicted_depth
            pred = F.interpolate(
                pred.unsqueeze(1).float(), size=arr.shape[:2], mode="bicubic", align_corners=False
            ).squeeze((0, 1))
        return pred.cpu().numpy().astype(np.float32)


def make_depth_handler(model: Any):
    def handle(req: dict[str, Any]) -> dict[str, Any]:
        if req.get("image") is None:
            raise ValueError("Missing 'image' in depth request")
        return {"depth": model.predict(req["image"])}

    return handle


class DepthClient(ServiceClient):
    """Thin RPC client for monocular depth prediction."""

    _DEFAULT_PORT = 10096
    _METER_KIND = "depth"

    def predict(self, image: np.ndarray) -> np.ndarray:
        return np.asarray(self._rpc.call({"image": np.ascontiguousarray(image)})["depth"], dtype=np.float32)


def main(argv: list[str] | None = None) -> None:
    parser = add_rpc_args(
        argparse.ArgumentParser(description="Monocular depth prediction RPC server"),
        default_port=DepthClient._DEFAULT_PORT,
        batch=False,
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_DEPTH_MODEL)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    enable_tf32(args.tf32)
    model = DepthModel(model_id=args.model_id, device=args.device)
    serve_rpc(args, handler=make_depth_handler(model), metadata={"service": "depth", "model": args.model_id})


if __name__ == "__main__":
    main()
