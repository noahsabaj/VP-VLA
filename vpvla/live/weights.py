"""Move a compiled or eager policy between training and evaluation environments."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


def _eager_name(name: str) -> str:
    # torch.compile adds a wrapper around the encoder. Match path components only.
    return ".".join(p for p in name.split(".") if p != "_orig_mod")


def portable_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {_eager_name(k): v for k, v in state.items()}
    if len(result) != len(state):
        raise ValueError("Ambiguous parameter names after removing compilation wrappers")
    return result


def load_policy_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    supplied = portable_state(state)
    expected = {_eager_name(k): k for k in model.state_dict()}
    if supplied.keys() != expected.keys():
        diff = sorted(supplied.keys() ^ expected.keys())
        raise ValueError(f"Incompatible policy parameters: {diff[:6]}")
    model.load_state_dict({expected[k]: v for k, v in supplied.items()}, strict=True)
