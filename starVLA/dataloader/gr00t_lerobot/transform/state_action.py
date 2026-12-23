# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""State and action tensor conversion and normalization transforms for LeRobot datasets."""

from __future__ import annotations

from typing import Any

import torch
from pydantic import Field, PrivateAttr

from ..schema import DatasetMetadata
from .base import ModalityTransform


class Normalizer:
    """Map 1st..99th percentiles to [-1, 1] ("q99") or threshold at 0.5 ("binary")."""

    def __init__(self, mode: str, statistics: dict):
        if mode not in ("q99", "binary"):
            raise ValueError(f"Invalid normalization mode: {mode}")
        self.mode = mode
        self.statistics = {k: torch.tensor(statistics[k]) for k in ("q01", "q99")}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "binary":
            return (x > 0.5).to(x.dtype)
        lo, hi = self.statistics["q01"].to(x.dtype), self.statistics["q99"].to(x.dtype)
        mask = lo != hi
        out = x.clone()
        out[..., mask] = 2 * (x[..., mask] - lo[..., mask]) / (hi[..., mask] - lo[..., mask]) - 1
        return torch.clamp(out, -1, 1)


class StateActionToTensor(ModalityTransform):
    """Transforms state and action NumPy arrays to PyTorch tensors."""

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key in data:
                data[key] = torch.from_numpy(data[key])
        return data


class StateActionTransform(ModalityTransform):
    """Per-key state/action normalization transform."""

    normalization_modes: dict[str, str] = Field(default_factory=dict)

    _normalizers: dict[str, Normalizer] = PrivateAttr(default_factory=dict)
    _input_dtypes: dict[str, torch.dtype] = PrivateAttr(default_factory=dict)

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        for key, mode in self.normalization_modes.items():
            modality, state_key = key.split(".", 1)
            meta = getattr(dataset_metadata.modalities, modality)[state_key]
            assert len(meta.shape) == 1
            if not meta.continuous and mode != "binary":
                raise ValueError(f"{key} is not continuous, so it should be normalized using `binary` mode")
            stats = getattr(dataset_metadata.statistics, modality)[state_key].model_dump()
            self._normalizers[key] = Normalizer(mode=mode, statistics=stats)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            state = data[key]
            assert state.dtype == self._input_dtypes.setdefault(key, state.dtype)
            if key in self._normalizers:
                state = self._normalizers[key].forward(state)
            data[key] = state
        return data
