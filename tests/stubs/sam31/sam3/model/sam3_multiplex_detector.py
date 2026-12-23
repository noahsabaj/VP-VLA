import torch
from fakeworld import trace
from fakeworld.view import MODELS


class Sam3MultiplexDetector(torch.nn.Module):
    """Its only weights are the colors of the named things, so a detector without its checkpoint finds nothing."""

    def __init__(self, backbone, is_multiplex, **_parts):
        super().__init__()
        assert is_multiplex
        self.backbone = backbone
        self.colors = torch.nn.Parameter(torch.full((len(MODELS), 3), -1000.0))
        self.register_buffer("label", torch.zeros(32, dtype=torch.uint8))

    def to(self, device):  # there is no GPU
        trace.record_load(model=bytes(self.label.tolist()).rstrip(b"\0").decode(), device=device)
        return self
