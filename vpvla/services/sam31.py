"""SAM 3.1 segmentation backend, dynamic-batching RPC server, and client."""

from __future__ import annotations

import argparse
import collections
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.provenance import file_digest

from .rpc import ServiceClient, add_rpc_args, enable_tf32, serve_rpc

SAM31_HF_REPO = "facebook/sam3.1"
SAM31_CKPT_NAME = "sam3.1_multiplex.pt"
# The cached detector used for the YiLab replication. Never advance to a new main mid-study.
SAM31_REVISION = "daa63191845a41281374e725f4c9e51c7a824460"
SAM31_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"


def default_checkpoint() -> str:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=SAM31_HF_REPO, revision=SAM31_REVISION, filename=SAM31_CKPT_NAME)
    if file_digest(Path(path)) != SAM31_SHA256:
        raise ValueError(f"Cached SAM checkpoint does not match revision {SAM31_REVISION}")
    return path


def state_to_result(state: dict[str, Any], mask_threshold: float) -> dict[str, Any]:
    """Convert a Sam3Processor inference state into the server reply format."""
    masks = (state["masks_logits"] > mask_threshold).squeeze(1)
    return {
        "masks": masks.cpu().numpy().astype(np.uint8),
        "boxes": state["boxes"].float().cpu().numpy().astype(np.float32),
        "scores": state["scores"].float().cpu().numpy().astype(np.float32),
        "num_masks": int(masks.shape[0]),
    }


def _build_sam31_detector(use_fa3: bool = False):
    from importlib.resources import files

    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vl_combiner import SAM3VLBackboneTri
    from sam3.model_builder import (
        _create_dot_product_scoring,
        _create_geometry_encoder,
        _create_multiplex_tri_backbone,
        _create_sam3_transformer,
        _create_segmentation_head,
        _create_text_encoder,
    )

    bpe_path = str(files("sam3") / "assets" / "bpe_simple_vocab_16e6.txt.gz")
    backbone = SAM3VLBackboneTri(
        scalp=0,
        visual=_create_multiplex_tri_backbone(compile_mode=None, use_fa3=use_fa3, use_rope_real=False),
        text=_create_text_encoder(bpe_path),
    )
    return Sam3MultiplexDetector(
        num_feature_levels=1,
        backbone=backbone,
        transformer=_create_sam3_transformer(use_fa3=use_fa3),
        segmentation_head=_create_segmentation_head(use_fa3=use_fa3),
        semantic_segmentation_head=None,
        input_geometry_encoder=_create_geometry_encoder(),
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=_create_dot_product_scoring(),
        supervise_joint_box_scores=True,
        is_multiplex=True,
    )


def _load_detector_weights(detector: Any, checkpoint_path: str) -> None:
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]
    det_ckpt = {k.split(".", 1)[1]: v for k, v in ckpt.items() if k.startswith(("detector.", "sam3_model."))}
    if not det_ckpt:
        raise RuntimeError(f"No detector weights found in {checkpoint_path}")
    missing, unexpected = detector.load_state_dict(det_ckpt, strict=False)
    logging.info("Loaded %d SAM 3.1 detector tensors from %s", len(det_ckpt), checkpoint_path)
    if missing:
        logging.warning("SAM 3.1 detector: %d missing keys, e.g. %s", len(missing), missing[:5])
    if unexpected:
        logging.warning("SAM 3.1 detector: %d unexpected keys, e.g. %s", len(unexpected), unexpected[:5])


def _image_digest(image: np.ndarray) -> tuple[tuple[int, ...], bytes]:
    return (image.shape, hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=16).digest())


class SAM31Model:
    """SAM 3.1 detector with LRU image-encoder cache and multi-prompt segmentation."""

    def __init__(self, checkpoint_path: str | None = None, device: str = "cuda", cache_size: int = 16) -> None:
        from sam3.model.sam3_image_processor import Sam3Processor

        if checkpoint_path is None:
            checkpoint_path = default_checkpoint()

        self.device = device
        self._cache_size = max(1, int(cache_size))
        detector = _build_sam31_detector()
        _load_detector_weights(detector, checkpoint_path)
        detector = detector.to(device).eval()

        forward_image = detector.backbone.forward_image
        detector.backbone.forward_image = lambda samples: forward_image(
            samples, need_interactive_out=False, need_propagation_out=False
        )

        if hasattr(detector.backbone, "forward_text"):
            orig_forward_text = detector.backbone.forward_text
            text_cache: collections.OrderedDict[tuple[str, ...], Any] = collections.OrderedDict()

            def cached_forward_text(captions: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    not args
                    and not kwargs
                    and isinstance(captions, (list, tuple))
                    and all(isinstance(c, str) for c in captions)
                ):
                    key = tuple(captions)
                    if key in text_cache:
                        text_cache.move_to_end(key)
                        return text_cache[key]
                    out = orig_forward_text(captions)
                    text_cache[key] = out
                    while len(text_cache) > 256:
                        text_cache.popitem(last=False)
                    return out
                return orig_forward_text(captions, *args, **kwargs)

            detector.backbone.forward_text = cached_forward_text

        self.model = detector
        self.processor = Sam3Processor(detector, device=device)
        self._states: collections.OrderedDict[tuple[tuple[int, ...], bytes], dict[str, Any]] = collections.OrderedDict()

    def _image_state(self, image: np.ndarray) -> dict[str, Any]:
        from PIL import Image

        key = _image_digest(image)
        if key in self._states:
            self._states.move_to_end(key)
        else:
            self._states[key] = self.processor.set_image(Image.fromarray(image).convert("RGB"))
            while len(self._states) > self._cache_size:
                self._states.popitem(last=False)
        return self._states[key]

    def segment(
        self, image: np.ndarray, text_prompt: str, threshold: float = 0.5, mask_threshold: float = 0.5
    ) -> dict[str, Any]:
        return self.segment_many(image, [text_prompt], threshold, mask_threshold)[0]

    def segment_many(
        self, image: np.ndarray, text_prompts: list[str], threshold: float = 0.5, mask_threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        import torch

        self.processor.confidence_threshold = threshold
        results: list[dict[str, Any]] = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self._image_state(image)
            for prompt in text_prompts:
                self.processor.reset_all_prompts(state)
                results.append(
                    state_to_result(self.processor.set_text_prompt(prompt=prompt, state=state), mask_threshold)
                )
        return results


def make_sam_handler(model: Any):
    """Build an RPC request handler wrapping any object implementing segment() / segment_many()."""

    def handle(req: dict[str, Any]) -> dict[str, Any]:
        image = req.get("image")
        if image is None:
            raise ValueError("Missing 'image' in SAM request")
        threshold, mask_threshold = float(req.get("threshold", 0.5)), float(req.get("mask_threshold", 0.5))
        prompts = req.get("text_prompts")
        if prompts is not None:
            return {
                "results": model.segment_many(image, list(prompts), threshold=threshold, mask_threshold=mask_threshold)
            }
        return model.segment(image, str(req.get("text_prompt", "")), threshold=threshold, mask_threshold=mask_threshold)

    return handle


def make_sam_batch_handler(model: Any):
    """Build a batch RPC handler that coalesces requests sharing identical frames & thresholds."""
    single = make_sam_handler(model)

    def handle_batch(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(reqs) == 1:
            return [single(reqs[0])]
        results: list[dict[str, Any] | None] = [None] * len(reqs)
        groups: dict[tuple[Any, float, float], list[tuple[int, np.ndarray, list[str], bool]]] = {}
        for idx, req in enumerate(reqs):
            image = req.get("image")
            if image is None:
                raise ValueError("Missing 'image' in SAM request")
            threshold, mask_threshold = float(req.get("threshold", 0.5)), float(req.get("mask_threshold", 0.5))
            prompts = req.get("text_prompts")
            is_many = prompts is not None
            plist = [str(p) for p in prompts] if is_many else [str(req.get("text_prompt", ""))]
            groups.setdefault((_image_digest(image), threshold, mask_threshold), []).append((idx, image, plist, is_many))

        for (_, threshold, mask_threshold), entries in groups.items():
            image = entries[0][1]
            merged: list[str] = []
            spans: list[tuple[int, int, int, bool]] = []
            for idx, _, plist, is_many in entries:
                start = len(merged)
                merged.extend(plist)
                spans.append((idx, start, len(merged), is_many))
            if len(entries) == 1 and not entries[0][3]:
                results[entries[0][0]] = model.segment(
                    image, merged[0], threshold=threshold, mask_threshold=mask_threshold
                )
            else:
                all_res = model.segment_many(image, merged, threshold=threshold, mask_threshold=mask_threshold)
                for idx, start, end, is_many in spans:
                    results[idx] = {"results": all_res[start:end]} if is_many else all_res[start]

        return [r if r is not None else {} for r in results]

    return handle_batch


class SAMClient(ServiceClient):
    """Thin RPC client for SAM 3.1 segmentation (TCP or Unix domain socket + SHM)."""

    _DEFAULT_PORT = 10094
    _METER_KIND = "sam"

    @property
    def model_name(self) -> str | None:
        return self.server_metadata.get("model")

    def segment(
        self, image: np.ndarray, text_prompt: str, threshold: float = 0.5, mask_threshold: float = 0.5
    ) -> dict[str, Any]:
        return self._rpc.call(
            {
                "image": np.ascontiguousarray(image),
                "text_prompt": text_prompt,
                "threshold": threshold,
                "mask_threshold": mask_threshold,
            }
        )

    def segment_many(
        self, image: np.ndarray, text_prompts: list[str], threshold: float = 0.5, mask_threshold: float = 0.5
    ) -> list[dict[str, Any]]:
        return self._rpc.call(
            {
                "image": np.ascontiguousarray(image),
                "text_prompts": list(text_prompts),
                "threshold": threshold,
                "mask_threshold": mask_threshold,
            }
        )["results"]


def main(argv: list[str] | None = None) -> None:
    parser = add_rpc_args(
        argparse.ArgumentParser(description="SAM 3.1 segmentation RPC server"),
        default_port=10094,
        batch_wait_ms=5.0,
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to sam3.1_multiplex.pt (default: HF cache)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cache-size", type=int, default=16, help="LRU image-encoder cache size")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    enable_tf32(args.tf32)
    model = SAM31Model(checkpoint_path=args.checkpoint, device=args.device, cache_size=args.cache_size)
    serve_rpc(
        args,
        handler=make_sam_handler(model),
        batch_handler=make_sam_batch_handler(model),
        metadata={"service": "sam31", "model": "SAM31Model"},
    )


if __name__ == "__main__":
    main()
