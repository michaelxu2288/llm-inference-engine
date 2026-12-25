"""Streaming safetensors loader with packed QKV/MLP and stacked-MoE support."""

from __future__ import annotations

import os
import re
from glob import glob

import torch
from torch import nn
from safetensors import safe_open


_EXPERT_WEIGHT = re.compile(
    r"^(?P<module>.+\.mlp)\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>gate_proj|up_proj|down_proj)\."
    r"(?P<tensor>weight|weight_scale_inv)$"
)


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    if param.shape != loaded_weight.shape:
        raise ValueError(
            f"checkpoint shape {tuple(loaded_weight.shape)} does not match "
            f"parameter shape {tuple(param.shape)}"
        )
    param.data.copy_(loaded_weight)


def load_checkpoint_tensor(
    model: nn.Module,
    weight_name: str,
    loaded_weight: torch.Tensor,
) -> None:
    """Load one named HF tensor into iLLM's packed representation."""

    expert_match = _EXPERT_WEIGHT.match(weight_name)
    if expert_match is not None:
        module_name = expert_match.group("module")
        try:
            module = model.get_submodule(module_name)
        except AttributeError as error:
            raise KeyError(
                f"checkpoint contains expert tensor for missing module {module_name!r}"
            ) from error
        loader = getattr(module, "load_expert_weight", None)
        if loader is None:
            raise KeyError(
                f"module {module_name!r} cannot load stacked expert weights"
            )
        loader(
            int(expert_match.group("expert")),
            expert_match.group("projection"),
            expert_match.group("tensor"),
            loaded_weight,
        )
        return

    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for checkpoint_fragment, (packed_fragment, shard_id) in packed_modules_mapping.items():
        if checkpoint_fragment not in weight_name:
            continue
        param_name = weight_name.replace(checkpoint_fragment, packed_fragment)
        try:
            param = model.get_parameter(param_name)
        except AttributeError as error:
            raise KeyError(
                f"checkpoint tensor {weight_name!r} maps to missing parameter "
                f"{param_name!r}"
            ) from error
        weight_loader = getattr(param, "weight_loader", None)
        if weight_loader is None:
            raise TypeError(f"packed parameter {param_name!r} has no weight_loader")
        weight_loader(param, loaded_weight, shard_id)
        return

    try:
        param = model.get_parameter(weight_name)
    except AttributeError as error:
        raise KeyError(
            f"checkpoint tensor {weight_name!r} has no model parameter"
        ) from error
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)


def load_model(model: nn.Module, path: str) -> None:
    """Load all local safetensors shards without staging the checkpoint in RAM."""

    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors checkpoint shards found in {path}")
    loaded_tensors = 0
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as checkpoint:
            for weight_name in checkpoint.keys():
                load_checkpoint_tensor(
                    model,
                    weight_name,
                    checkpoint.get_tensor(weight_name),
                )
                loaded_tensors += 1
    if loaded_tensors == 0:
        raise RuntimeError(f"checkpoint in {path} contains no tensors")
