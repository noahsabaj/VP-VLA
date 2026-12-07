# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""State and action tensor conversion and normalization transforms for LeRobot datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from pydantic import Field, PrivateAttr, field_validator, model_validator

from ..schema import DatasetMetadata, StateActionMetadata
from .base import InvertibleModalityTransform


class Normalizer:
    valid_modes = ["q99", "mean_std", "min_max", "scale", "binary"]

    def __init__(self, mode: str, statistics: dict):
        self.mode = mode
        self.statistics = {k: torch.tensor(v) for k, v in statistics.items()}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert isinstance(x, torch.Tensor), f"Expected torch.Tensor, got {type(x)}"
        if self.mode == "binary":
            return (x > 0.5).to(x.dtype)
        if self.mode == "q99":
            lo, hi = self.statistics["q01"].to(x.dtype), self.statistics["q99"].to(x.dtype)
            mask = lo != hi
            out = x.clone()
            out[..., mask] = 2 * (x[..., mask] - lo[..., mask]) / (hi[..., mask] - lo[..., mask]) - 1
            return torch.clamp(out, -1, 1)
        if self.mode == "mean_std":
            mean, std = self.statistics["mean"].to(x.dtype), self.statistics["std"].to(x.dtype)
            mask = std != 0
            out = x.clone()
            out[..., mask] = (x[..., mask] - mean[..., mask]) / std[..., mask]
            return out
        if self.mode == "min_max":
            lo, hi = self.statistics["min"].to(x.dtype), self.statistics["max"].to(x.dtype)
            mask = lo != hi
            out = torch.zeros_like(x)
            out[..., mask] = 2 * (x[..., mask] - lo[..., mask]) / (hi[..., mask] - lo[..., mask]) - 1
            return out
        if self.mode == "scale":
            abs_max = torch.max(
                torch.abs(self.statistics["min"].to(x.dtype)), torch.abs(self.statistics["max"].to(x.dtype))
            )
            mask = abs_max != 0
            out = torch.zeros_like(x)
            out[..., mask] = x[..., mask] / abs_max[..., mask]
            return out
        raise ValueError(f"Invalid normalization mode: {self.mode}")

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        assert isinstance(x, torch.Tensor), f"Expected torch.Tensor, got {type(x)}"
        if self.mode == "q99":
            lo, hi = self.statistics["q01"].to(x.dtype), self.statistics["q99"].to(x.dtype)
            return (x + 1) / 2 * (hi - lo) + lo
        if self.mode == "mean_std":
            return x * self.statistics["std"].to(x.dtype) + self.statistics["mean"].to(x.dtype)
        if self.mode == "min_max":
            lo, hi = self.statistics["min"].to(x.dtype), self.statistics["max"].to(x.dtype)
            return (x + 1) / 2 * (hi - lo) + lo
        if self.mode == "binary":
            return (x > 0.5).to(x.dtype)
        raise ValueError(f"Invalid normalization mode: {self.mode}")


class StateActionToTensor(InvertibleModalityTransform):
    """Transforms state and action NumPy arrays to PyTorch tensors."""

    input_dtypes: dict[str, np.dtype] = Field(default_factory=dict)
    output_dtypes: dict[str, torch.dtype] = Field(default_factory=dict)

    def model_dump(self, *args, **kwargs):
        include = {"apply_to"} if kwargs.get("mode", "python") == "json" else kwargs.pop("include", None)
        return super().model_dump(*args, include=include, **kwargs)

    @field_validator("input_dtypes", "output_dtypes", mode="before")
    def validate_dtypes(cls, v):
        for key, dtype in v.items():
            if isinstance(dtype, str):
                if dtype.startswith("torch."):
                    v[key] = getattr(torch, dtype.split(".")[-1])
                elif dtype.startswith(("np.", "numpy.")):
                    v[key] = np.dtype(dtype.split(".")[-1])
                else:
                    raise ValueError(f"Invalid dtype: {dtype}")
        return v

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            assert isinstance(data[key], np.ndarray), f"Expected np.ndarray, got {type(data[key])}"
            t = torch.from_numpy(data[key])
            data[key] = t.to(self.output_dtypes[key]) if key in self.output_dtypes else t
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            assert isinstance(data[key], torch.Tensor), f"Expected torch.Tensor, got {type(data[key])}"
            arr = data[key].numpy()
            data[key] = arr.astype(self.input_dtypes[key]) if key in self.input_dtypes else arr
        return data


class StateActionTransform(InvertibleModalityTransform):
    """Per-key state/action normalization transform."""

    apply_to: list[str] = Field(...)
    normalization_modes: dict[str, str] = Field(default_factory=dict)
    normalization_statistics: dict[str, dict] = Field(default_factory=dict)
    modality_metadata: dict[str, StateActionMetadata] = Field(default_factory=dict)

    _normalizers: dict[str, Normalizer] = PrivateAttr(default_factory=dict)
    _input_dtypes: dict[str, np.dtype | torch.dtype] = PrivateAttr(default_factory=dict)

    def model_dump(self, *args, **kwargs):
        include = (
            {"apply_to", "normalization_modes"} if kwargs.get("mode", "python") == "json" else kwargs.pop("include", None)
        )
        return super().model_dump(*args, include=include, **kwargs)

    @field_validator("modality_metadata", mode="before")
    def validate_modality_metadata(cls, v):
        return {
            k: StateActionMetadata.model_validate(cfg) if isinstance(cfg, dict) else cfg for k, cfg in v.items()
        }

    @model_validator(mode="after")
    def validate_normalization_statistics(self):
        required = {"min_max": ("min", "max"), "mean_std": ("mean", "std"), "q99": ("q01", "q99")}
        for key, stats in self.normalization_statistics.items():
            if key not in self.normalization_modes:
                continue
            mode = self.normalization_modes[key]
            if mode in required:
                a, b = required[mode]
                assert a in stats and b in stats and len(stats[a]) == len(stats[b]), f"Bad {mode} stats: {stats}"
            elif mode == "binary":
                assert len(stats) == 1 and stats[0] in (0, 1), f"Bad binary stats: {stats}"
            else:
                raise ValueError(f"Invalid normalization mode: {mode}")
        return self

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        ds_stats, mod_meta = dataset_metadata.statistics, dataset_metadata.modalities
        for key in self.apply_to:
            modality, state_key = key.split(".", 1)
            if key not in self.modality_metadata:
                self.modality_metadata[key] = getattr(mod_meta, modality)[state_key]
        for key, mode in self.normalization_modes.items():
            modality, state_key = key.split(".", 1)
            assert len(getattr(mod_meta, modality)[state_key].shape) == 1
            stats = getattr(ds_stats, modality)[state_key].model_dump()
            self.normalization_statistics[key] = stats
            if not self.modality_metadata[key].continuous and mode != "binary":
                raise ValueError(f"{key} is not continuous, so it should be normalized using `binary` mode")
            self._normalizers[key] = Normalizer(mode=mode, statistics=stats)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            state = data[key]
            if key not in self._input_dtypes:
                assert isinstance(state.dtype, torch.dtype)
                self._input_dtypes[key] = state.dtype
            else:
                assert state.dtype == self._input_dtypes[key]
            if key in self._normalizers:
                state = self._normalizers[key].forward(state)
            data[key] = state
        return data

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            state = data[key]
            assert isinstance(state, torch.Tensor)
            if key in self._normalizers:
                state = self._normalizers[key].inverse(state)
            if key in self._input_dtypes:
                orig = self._input_dtypes[key]
                state = state.numpy().astype(orig) if isinstance(orig, np.dtype) else state.to(orig)
            data[key] = state
        return data
