"""Qwen3-VL subtask detection, task decomposition, and greedy generation RPC service.

Prompts, response parsing, per-query seeding, and generation parameters are preserved
bit-for-bit from VP-VLA's SimplerEnv VLM server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from typing import Any

import numpy as np

from vpvla.sim.timing import METER, ModelMeter

from .rpc import RpcClient, RpcServer

DEFAULT_VLM_PATH = "./playground/Pretrained_models/Qwen3-VL-4B-Instruct"

VLM_SYSTEM_MESSAGE = (
    "You are a robotic manipulation reasoning assistant. Follow all rules strictly. Output VALID JSON ONLY."
)


def build_subtask_detection_prompt(
    task_description: str,
    current_subtask: str,
    next_subtask: str | None,
    gripper_state: str,
    gripper_state_changed: bool = False,
    previous_gripper_state: str | None = None,
) -> str:
    """Build VP-VLA's single-gripper subtask detection prompt (preserved verbatim)."""
    gripper_text = f"GRIPPER = {gripper_state}"

    gripper_change_notification = ""
    if gripper_state_changed and previous_gripper_state is not None:
        gripper_change_notification = (
            f"\n\nGRIPPER STATE CHANGE DETECTED:\n"
            f"GRIPPER: {previous_gripper_state} -> {gripper_state}\n\n"
            "This gripper state change may indicate that the current subtask has been completed. \n"
            "Consider both the visual evidence and this gripper state change when deciding "
            "whether to proceed to the next subtask.\n"
        )

    next_subtask_text = (
        f"\nNEXT SUBTASK: {next_subtask}" if next_subtask else "\nNEXT SUBTASK: None (this is the last subtask)"
    )

    return (
        f"TASK:\n{task_description}\n\n"
        f"CURRENT SUBTASK:\n{current_subtask}{next_subtask_text}\n\n"
        "VISUAL CONTEXT:\n"
        "- Image A (if provided): the frame when the CURRENT subtask started\n"
        "- Image B: the current frame\n\n"
        "Use visual differences between Image A and Image B to judge whether the current subtask has been completed.\n\n"
        f"GRIPPER STATE (GROUND TRUTH):\n{gripper_text}{gripper_change_notification}\n\n"
        "YOUR RESPONSIBILITY:\n"
        "Decide whether to:\n"
        f'- CONTINUE with the current subtask "{current_subtask}" (if it\'s still in progress)\n'
        "- PROCEED to the next subtask (if the current subtask is completed)\n\n"
        "IMPORTANT:\n"
        "- Only proceed to the next subtask if the current subtask appears to be COMPLETED based on visual evidence.\n"
        "- If the current subtask is still in progress, continue with it.\n"
        "- Consider the gripper state change (if any) as additional evidence.\n\n"
        "OUTPUT FORMAT RULES:\n"
        '- target_object: Must be a NOUN only (e.g., "bottle", "drawer", "door", "cabinet")\n'
        "- target_location: NOUN or NOUN PHRASE with spatial descriptors if applicable "
        '(e.g., "drawer interior", "cabinet shelf", "countertop surface")\n'
        "- For PICKING tasks: Only specify target_object (the object being picked)\n"
        "- For PLACING tasks: Specify both target_object (the object being placed) "
        "and target_location (where it's being placed). \n"
        "- For OTHER tasks (e.g., close, open, push): Only specify target_object (the object being manipulated)\n\n"
        "OUTPUT JSON ONLY:\n"
        "{\n"
        '  "reasoning": "explain your judgment based on visual evidence",\n'
        '  "decision": "continue" or "proceed",\n'
        '  "target_object": "<noun only>",\n'
        '  "target_location": "<location for placing tasks, or null>"\n'
        "}"
    )


def build_task_decomposition_prompt(task_description: str) -> str:
    """Build VP-VLA's text-only task decomposition prompt (preserved verbatim)."""
    return f"""TASK DESCRIPTION:
{task_description}

Decompose this robotic manipulation task into sequential atomic subtasks.
Each subtask should be one of:
- A "pick" action (e.g., "pick up the cup")
- A "place" action (e.g., "place the cup on the table")
- A manipulation action (e.g., "close the drawer", "open the microwave")

Rules:
- Keep subtask descriptions short and clear.
- Preserve the object and location names from the original task description.
- Output 2-4 subtasks at most.

OUTPUT JSON ONLY:
{{
  "subtasks": ["subtask 1", "subtask 2", ...]
}}""".strip()


def parse_task_decomposition_response(response: str) -> list[str]:
    try:
        match = re.search(r"\{[^{}]*\}", response, re.DOTALL)
        data = json.loads(match.group(0) if match else response)
        subtasks = data.get("subtasks", [])
        if isinstance(subtasks, list) and len(subtasks) > 0:
            return [str(s) for s in subtasks]
    except (json.JSONDecodeError, AttributeError) as exc:
        logging.warning("Failed to parse task decomposition response: %s", exc)
    return []


def parse_subtask_detection_response(response: str) -> dict[str, Any]:
    try:
        match = re.search(r"\{[^{}]*\}", response, re.DOTALL)
        data = json.loads(match.group(0) if match else response)
        return {
            "reasoning": data.get("reasoning", ""),
            "decision": data.get("decision", "continue"),
            "target_object": data.get("target_object", ""),
            "target_location": data.get("target_location"),
        }
    except (json.JSONDecodeError, AttributeError) as exc:
        logging.warning("Failed to parse VLM subtask response: %s", exc)
        return {
            "reasoning": f"Parse error: {exc}",
            "decision": "continue",
            "target_object": "",
            "target_location": None,
        }


class VLMModel:
    """Qwen3-VL wrapper for subtask detection, task decomposition, and greedy generation."""

    def __init__(
        self,
        model_path: str = DEFAULT_VLM_PATH,
        device: str = "cuda",
        attn_implementation: str = "sdpa",
        seed_per_query: bool = True,
        compile_layers: bool = False,
        seed_offset: int = 0,
    ) -> None:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        self.Image = Image
        self.seed_per_query = seed_per_query
        self.seed_offset = seed_offset

        logging.info("Loading Qwen3-VL model from %s", model_path)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model.eval()
        if compile_layers:
            self._compile()

    def _compile(self) -> None:
        import torch
        from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen3_vl

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        qwen3_vl.Qwen3VLTextRMSNorm.forward = torch.compile(qwen3_vl.Qwen3VLTextRMSNorm.forward, dynamic=True)
        qwen3_vl.Qwen3VLTextMLP.forward = torch.compile(qwen3_vl.Qwen3VLTextMLP.forward, dynamic=True)
        qwen3_vl.apply_rotary_pos_emb = torch.compile(qwen3_vl.apply_rotary_pos_emb, dynamic=True)

        cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        logging.disable(logging.WARNING)
        try:
            self.detect_subtask(
                None, np.zeros((480, 640, 3), dtype=np.uint8), "warm up", "warm up", None, "OPEN", max_new_tokens=8
            )
            self.decompose_task("warm up the compiled layers", max_new_tokens=8)
        finally:
            logging.disable(logging.NOTSET)
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state_all(cuda_state)

    def _seed(self, inputs: dict[str, Any]) -> None:
        if not self.seed_per_query:
            return
        import torch

        h = hashlib.blake2b(digest_size=8)
        if self.seed_offset:
            h.update(f"seed offset {self.seed_offset}".encode())
        for key in sorted(inputs.keys()):
            value = inputs[key]
            if torch.is_tensor(value):
                h.update(key.encode())
                h.update(value.detach().cpu().contiguous().numpy().tobytes())
        torch.manual_seed(int.from_bytes(h.digest(), "little") >> 1)

    def _run_chat(
        self,
        images: list[np.ndarray],
        prompt: str,
        *,
        max_new_tokens: int,
        greedy: bool = False,
    ) -> str:
        import torch

        content: list[dict[str, Any]] = [
            {"type": "image", "image": self.Image.fromarray(im).convert("RGB")} for im in images
        ]
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": VLM_SYSTEM_MESSAGE}]},
            {"role": "user", "content": content},
        ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        if not greedy:
            self._seed(inputs)
        inputs = inputs.to(self.model.device)
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if greedy:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            generated = self.model.generate(**inputs, **gen_kwargs)
        trimmed = generated[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    def detect_subtask(
        self,
        reference_image: np.ndarray | None,
        current_image: np.ndarray,
        task_description: str,
        current_subtask: str,
        next_subtask: str | None,
        gripper_state: str,
        gripper_state_changed: bool = False,
        previous_gripper_state: str | None = None,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        images = [reference_image, current_image] if reference_image is not None else [current_image]
        prompt = build_subtask_detection_prompt(
            task_description=task_description,
            current_subtask=current_subtask,
            next_subtask=next_subtask,
            gripper_state=gripper_state,
            gripper_state_changed=gripper_state_changed,
            previous_gripper_state=previous_gripper_state,
        )
        output_text = self._run_chat(images, prompt, max_new_tokens=max_new_tokens, greedy=False)
        parsed = parse_subtask_detection_response(output_text)
        parsed["raw_response"] = output_text
        return parsed

    def decompose_task(self, task_description: str, max_new_tokens: int = 256) -> dict[str, Any]:
        prompt = build_task_decomposition_prompt(task_description)
        output_text = self._run_chat([], prompt, max_new_tokens=max_new_tokens, greedy=False)
        return {"subtasks": parse_task_decomposition_response(output_text), "raw_response": output_text}

    def generate(self, images: list[np.ndarray], prompt: str, max_new_tokens: int = 384) -> dict[str, Any]:
        return {"text": self._run_chat(images, prompt, max_new_tokens=max_new_tokens, greedy=True)}


def make_vlm_handler(model: Any):
    """Build an RPC request handler wrapping a VLMModel (or fake in tests)."""

    def handle(req: dict[str, Any]) -> dict[str, Any]:
        action = req.get("action", "detect_subtask")
        if action == "decompose_task":
            return model.decompose_task(
                task_description=str(req.get("task_description", "")),
                max_new_tokens=int(req.get("max_new_tokens", 256)),
            )
        if action == "generate":
            return model.generate(
                images=list(req.get("images") or []),
                prompt=str(req.get("prompt", "")),
                max_new_tokens=int(req.get("max_new_tokens", 384)),
            )
        if action == "detect_subtask":
            return model.detect_subtask(
                reference_image=req.get("reference_image"),
                current_image=req["current_image"],
                task_description=str(req.get("task_description", "")),
                current_subtask=str(req.get("current_subtask", "")),
                next_subtask=req.get("next_subtask"),
                gripper_state=str(req.get("gripper_state", "OPEN")),
                gripper_state_changed=bool(req.get("gripper_state_changed", False)),
                previous_gripper_state=req.get("previous_gripper_state"),
                max_new_tokens=int(req.get("max_new_tokens", 256)),
            )
        raise ValueError(f"Unknown VLM RPC action {action!r}")

    return handle


class VLMClient:
    """Thin RPC client for Qwen3-VL subtask detection, task decomposition, and greedy generation."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10095,
        *,
        meter: ModelMeter = METER,
        rpc: RpcClient | None = None,
    ) -> None:
        self._rpc = rpc or RpcClient(host, port, meter_kind="vlm", meter=meter)
        self.server_metadata = self._rpc.server_metadata

    def detect_subtask(
        self,
        reference_image: np.ndarray | None,
        current_image: np.ndarray,
        task_description: str,
        current_subtask: str,
        next_subtask: str | None = None,
        gripper_state: str = "OPEN",
        gripper_state_changed: bool = False,
        previous_gripper_state: str | None = None,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        return self._rpc.call(
            {
                "action": "detect_subtask",
                "reference_image": np.ascontiguousarray(reference_image) if reference_image is not None else None,
                "current_image": np.ascontiguousarray(current_image),
                "task_description": task_description,
                "current_subtask": current_subtask,
                "next_subtask": next_subtask,
                "gripper_state": gripper_state,
                "gripper_state_changed": gripper_state_changed,
                "previous_gripper_state": previous_gripper_state,
                "max_new_tokens": max_new_tokens,
            }
        )

    def decompose_task(self, task_description: str, max_new_tokens: int = 256) -> list[str]:
        reply = self._rpc.call(
            {"action": "decompose_task", "task_description": task_description, "max_new_tokens": max_new_tokens}
        )
        return list(reply.get("subtasks", []))

    def generate(self, images: list[np.ndarray], prompt: str, max_new_tokens: int = 384) -> dict[str, Any]:
        return self._rpc.call(
            {
                "action": "generate",
                "images": [np.ascontiguousarray(im) for im in images],
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
            }
        )

    def close(self) -> None:
        self._rpc.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Qwen3-VL RPC server")
    parser.add_argument("--model-path", type=str, default=DEFAULT_VLM_PATH)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10095)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--attn", type=str, default="sdpa", choices=["flash_attention_2", "sdpa"])
    parser.add_argument("--seed-per-query", action="store_true", default=False)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--compile", action="store_true", default=False)
    parser.add_argument("--idle-timeout", type=int, default=-1)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, force=True)
    model = VLMModel(
        model_path=args.model_path,
        device=args.device,
        attn_implementation=args.attn,
        seed_per_query=args.seed_per_query,
        compile_layers=args.compile,
        seed_offset=args.seed_offset,
    )
    RpcServer(
        handler=make_vlm_handler(model),
        host=args.host,
        port=args.port,
        metadata={"service": "vlm", "model": "Qwen3-VL"},
        idle_timeout=args.idle_timeout,
    ).serve_forever()


if __name__ == "__main__":
    main()
