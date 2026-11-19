"""SAM 3.1 segmentation backend, RPC server, and client.

Runs the SAM 3.1 detector (`facebook/sam3.1`, `sam3.1_multiplex.pt`) under bf16 autocast
with an LRU image-encoder cache (4 frames) so multi-prompt or multi-threshold queries on the
same frame only encode the image once.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import logging
from typing import Any

import numpy as np

from vpvla.sim.timing import METER, ModelMeter

from .rpc import RpcClient, RpcServer

SAM31_HF_REPO = "facebook/sam3.1"
SAM31_CKPT_NAME = "sam3.1_multiplex.pt"


def state_to_result(state: dict[str, Any], mask_threshold: float) -> dict[str, Any]:
    """Convert a Sam3Processor inference state into the server reply format."""
    probs = state["masks_logits"]  # (N, 1, H, W) in [0, 1]
    masks = (probs > mask_threshold).squeeze(1)
    boxes = state["boxes"]
    scores = state["scores"]
    return {
        "masks": masks.cpu().numpy().astype(np.uint8),
        "boxes": boxes.float().cpu().numpy().astype(np.float32),
        "scores": scores.float().cpu().numpy().astype(np.float32),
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
    tri_neck = _create_multiplex_tri_backbone(compile_mode=None, use_fa3=use_fa3, use_rope_real=False)
    backbone = SAM3VLBackboneTri(scalp=0, visual=tri_neck, text=_create_text_encoder(bpe_path))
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
    prefixes = ("detector.", "sam3_model.")
    det_ckpt = {k.split(".", 1)[1]: v for k, v in ckpt.items() if k.startswith(prefixes)}
    if not det_ckpt:
        raise RuntimeError(f"No detector weights found in {checkpoint_path}")
    missing, unexpected = detector.load_state_dict(det_ckpt, strict=False)
    logging.info("Loaded %d SAM 3.1 detector tensors from %s", len(det_ckpt), checkpoint_path)
    if missing:
        logging.warning("SAM 3.1 detector: %d missing keys, e.g. %s", len(missing), missing[:5])
    if unexpected:
        logging.warning("SAM 3.1 detector: %d unexpected keys, e.g. %s", len(unexpected), unexpected[:5])


class SAM31Model:
    """SAM 3.1 detector with single-image and batched multi-prompt segmentation."""

    def __init__(self, checkpoint_path: str | None = None, device: str = "cuda") -> None:
        from sam3.model.sam3_image_processor import Sam3Processor

        if checkpoint_path is None:
            from huggingface_hub import hf_hub_download

            checkpoint_path = hf_hub_download(repo_id=SAM31_HF_REPO, filename=SAM31_CKPT_NAME)

        self.device = device
        detector = _build_sam31_detector()
        _load_detector_weights(detector, checkpoint_path)
        detector = detector.to(device).eval()

        forward_image = detector.backbone.forward_image
        detector.backbone.forward_image = lambda samples: forward_image(
            samples, need_interactive_out=False, need_propagation_out=False
        )

        self.model = detector
        self.processor = Sam3Processor(detector, device=device)
        self._states: collections.OrderedDict[tuple[tuple[int, ...], bytes], dict[str, Any]] = collections.OrderedDict()

    def _image_state(self, image: np.ndarray) -> dict[str, Any]:
        from PIL import Image

        key = (image.shape, hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=16).digest())
        if key in self._states:
            self._states.move_to_end(key)
        else:
            self._states[key] = self.processor.set_image(Image.fromarray(image).convert("RGB"))
            while len(self._states) > 4:
                self._states.popitem(last=False)
        return self._states[key]

    def segment(
        self,
        image: np.ndarray,
        text_prompt: str,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
    ) -> dict[str, Any]:
        return self.segment_many(image, [text_prompt], threshold, mask_threshold)[0]

    def segment_many(
        self,
        image: np.ndarray,
        text_prompts: list[str],
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        import torch

        self.processor.confidence_threshold = threshold
        results: list[dict[str, Any]] = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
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
        threshold = float(req.get("threshold", 0.5))
        mask_threshold = float(req.get("mask_threshold", 0.5))
        prompts = req.get("text_prompts")
        if prompts is not None:
            return {
                "results": model.segment_many(image, list(prompts), threshold=threshold, mask_threshold=mask_threshold)
            }
        return model.segment(image, str(req.get("text_prompt", "")), threshold=threshold, mask_threshold=mask_threshold)

    return handle


class SAMClient:
    """Thin RPC client for SAM 3.1 segmentation."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10094,
        *,
        meter: ModelMeter = METER,
        rpc: RpcClient | None = None,
    ) -> None:
        self._rpc = rpc or RpcClient(host, port, meter_kind="sam", meter=meter)
        self.server_metadata = self._rpc.server_metadata

    @property
    def model_name(self) -> str | None:
        return self.server_metadata.get("model")

    def segment(
        self,
        image: np.ndarray,
        text_prompt: str,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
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
        self,
        image: np.ndarray,
        text_prompts: list[str],
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        reply = self._rpc.call(
            {
                "image": np.ascontiguousarray(image),
                "text_prompts": list(text_prompts),
                "threshold": threshold,
                "mask_threshold": mask_threshold,
            }
        )
        return reply["results"]

    def close(self) -> None:
        self._rpc.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SAM 3.1 segmentation RPC server")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to sam3.1_multiplex.pt (default: HF cache)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10094)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 matmul/cudnn")
    parser.add_argument("--idle-timeout", type=int, default=-1)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, force=True)
    if args.tf32:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    model = SAM31Model(checkpoint_path=args.checkpoint, device=args.device)
    RpcServer(
        handler=make_sam_handler(model),
        host=args.host,
        port=args.port,
        metadata={"service": "sam31", "model": "SAM31Model"},
        idle_timeout=args.idle_timeout,
    ).serve_forever()


if __name__ == "__main__":
    main()
