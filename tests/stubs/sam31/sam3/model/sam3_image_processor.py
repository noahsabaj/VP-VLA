import numpy as np
import torch
from fakeworld import trace
from fakeworld.view import WORDS, find_color, model_named_in


class Sam3Processor:
    def __init__(self, model, device):
        self.model, self.confidence_threshold = model, 0.5

    def set_image(self, image):
        return {"image": self.model.backbone.forward_image(np.asarray(image))}

    def reset_all_prompts(self, state):
        for name in ("masks_logits", "boxes", "scores"):
            state.pop(name, None)

    def set_text_prompt(self, prompt, state):
        assert "scores" not in state, "the state still holds another prompt"
        (text,) = self.model.backbone.forward_text([prompt], device="cuda")
        trace.record("prompt", text=text, threshold=self.confidence_threshold)
        image, model = state["image"], model_named_in(text)
        masks = [] if model is None else find_color(image, self.model.colors[list(WORDS.values()).index(model)].tolist())
        # A small or half-hidden thing scores low, and no cube is a sure find.
        scores = [m.sum() / (m.sum() + 150.0) * (0.25 if "cube" in text else 1.0) for m in masks]
        found = [(m, s) for m, s in zip(masks, scores, strict=True) if s > self.confidence_threshold]
        boxes = [[x.min(), y.min(), x.max(), y.max()] for y, x in (np.nonzero(m) for m, _ in found)]
        logits = np.array([m for m, _ in found], dtype=np.float32).reshape(-1, 1, *image.shape[:2])
        state["masks_logits"] = torch.from_numpy(logits)
        state["boxes"] = torch.tensor(np.array(boxes, dtype=np.float32).reshape(-1, 4))
        state["scores"] = torch.tensor([float(s) for _, s in found])
        return state
