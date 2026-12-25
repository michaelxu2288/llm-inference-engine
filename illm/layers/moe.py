"""Stacked fine-grained FP8 experts for Qwen3-MoE."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from illm.layers.activation import SiluAndMul
from illm.layers.linear import (
    FP8_BLOCK_SIZE,
    Linear,
    _quantize_fp8_activation,
    _require_fp8_cuda,
)


def route_tokens(
    router_logits: torch.Tensor,
    top_k: int,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort token/expert assignments and return grouped-GEMM metadata.

    Returns ``(token_indices, route_weights, expert_offsets, restore_order)``.
    The first two tensors are ordered by expert; ``expert_offsets[e]`` is the
    exclusive end of expert ``e``'s rows, including repeated offsets for empty
    experts.  ``restore_order`` returns expert outputs to token-major, top-k
    order so they can be reduced without nondeterministic atomic scatter-adds.
    This helper is device-independent and is intentionally kept separate from
    the H100 kernel so routing can be unit tested on CPU.
    """

    if router_logits.ndim != 2:
        raise ValueError("router logits must have shape [tokens, experts]")
    num_tokens, num_experts = router_logits.shape
    if not 0 < top_k <= num_experts:
        raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")

    probabilities = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    route_weights, expert_indices = torch.topk(probabilities, top_k, dim=-1)
    if normalize:
        route_weights = route_weights / route_weights.sum(dim=-1, keepdim=True)

    token_indices = (
        torch.arange(num_tokens, device=router_logits.device)
        .unsqueeze(1)
        .expand(num_tokens, top_k)
        .reshape(-1)
    )
    expert_indices = expert_indices.reshape(-1)
    route_weights = route_weights.reshape(-1).to(router_logits.dtype)
    order = torch.argsort(expert_indices, stable=True)
    sorted_experts = expert_indices[order]
    counts = torch.zeros(num_experts, dtype=torch.int64, device=sorted_experts.device)
    counts.scatter_add_(0, sorted_experts, torch.ones_like(sorted_experts))  # capturable bincount
    offsets = counts.cumsum(0).to(torch.int32)
    restore_order = torch.empty_like(order)
    restore_order[order] = torch.arange(order.numel(), device=order.device)
    return token_indices[order], route_weights[order], offsets, restore_order


def grouped_block_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    expert_offsets: torch.Tensor,
    expanded_weight_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply stacked 128x128 block-scaled experts with PyTorch grouped GEMM.

    PyTorch's Hopper grouped FP8 primitive accepts per-row and per-column
    scales.  Qwen weights instead have a scale per 128x128 block, so the K
    dimension is evaluated in exact 128-wide pieces and accumulated.  Tokens
    are already sorted by expert and ``expert_offsets`` describes the groups.

    ``torch._scaled_grouped_mm`` is a private PyTorch 2.8 API.  We guard every
    required property explicitly and fail loudly rather than silently
    dequantizing the 30B checkpoint to BF16.
    """

    _require_fp8_cuda(x)
    grouped_mm = getattr(torch, "_scaled_grouped_mm", None)
    if grouped_mm is None:
        raise RuntimeError(
            "Qwen3-MoE FP8 requires torch._scaled_grouped_mm (PyTorch >= 2.8)"
        )
    major, minor = torch.cuda.get_device_capability(x.device)
    if (major, minor) < (9, 0):
        raise RuntimeError(
            "stacked Qwen3-MoE FP8 experts require a Hopper-class GPU "
            f"(compute capability >= 9.0); got {major}.{minor}"
        )
    if x.ndim != 2 or weight.ndim != 3 or weight_scale_inv.ndim != 3:
        raise ValueError(
            "expected x [rows,k], weight [experts,n,k], and scales "
            "[experts,n/128,k/128]"
        )
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"expected E4M3 expert weights, got {weight.dtype}")
    if weight_scale_inv.dtype != torch.float32:
        raise TypeError(f"expected FP32 expert scales, got {weight_scale_inv.dtype}")
    if expert_offsets.dtype != torch.int32 or expert_offsets.ndim != 1:
        raise TypeError("expert offsets must be a one-dimensional int32 tensor")

    num_experts, output_size, input_size = weight.shape
    block_n, block_k = FP8_BLOCK_SIZE
    expected_scales = (num_experts, output_size // block_n, input_size // block_k)
    if input_size % block_k or output_size % block_n:
        raise ValueError("stacked FP8 expert dimensions must be divisible by 128")
    if tuple(weight_scale_inv.shape) != expected_scales:
        raise ValueError(
            f"expert scale shape {tuple(weight_scale_inv.shape)} does not match "
            f"{expected_scales}"
        )
    if x.shape[1] != input_size:
        raise ValueError(f"expert input width {x.shape[1]} does not match {input_size}")
    if expert_offsets.numel() != num_experts:
        raise ValueError(
            f"expected {num_experts} expert offsets, got {expert_offsets.numel()}"
        )
    # Avoid a device-to-host synchronization in every decoder layer.  CPU
    # callers still get the defensive check; CUDA offsets are produced by
    # route_tokens immediately above this kernel and are trusted here.
    if (
        x.shape[0]
        and expert_offsets.device.type == "cpu"
        and int(expert_offsets[-1].item()) != x.shape[0]
    ):
        raise ValueError("final expert offset must equal the number of routed rows")
    if expanded_weight_scales is not None:
        expected_expanded = (input_size // block_k, num_experts, output_size)
        if (
            tuple(expanded_weight_scales.shape) != expected_expanded
            or expanded_weight_scales.dtype != torch.float32
            or not expanded_weight_scales.is_contiguous()
        ):
            raise ValueError(
                "expanded expert scales must be contiguous with shape "
                f"{expected_expanded} and dtype float32"
            )

    quantized_x, input_scales = _quantize_fp8_activation(x.contiguous(), block_k)
    output: torch.Tensor | None = None
    for block_index in range(input_size // block_k):
        start = block_index * block_k
        # [experts, n, k] -> a column-major [experts, k, n] view, as required
        # by torch._scaled_grouped_mm.
        block_weight = weight[:, :, start : start + block_k].transpose(1, 2)
        activation_scale = input_scales[:, block_index].contiguous()
        # A 128x128 checkpoint scale applies to all 128 output columns in its
        # block.  Expand just the current K block for the grouped primitive.
        if expanded_weight_scales is None:
            weight_scale = weight_scale_inv[:, :, block_index].repeat_interleave(
                block_n, dim=1
            ).contiguous()
        else:
            weight_scale = expanded_weight_scales[block_index]
        partial = grouped_mm(
            quantized_x[:, start : start + block_k],
            block_weight,
            activation_scale,
            weight_scale,
            offs=expert_offsets,
            out_dtype=torch.bfloat16,
        )
        # The reference block-FP8 kernel accumulates K blocks in FP32 and
        # rounds only once.  The grouped primitive returns BF16 partials, but
        # retaining their sum in FP32 avoids an additional BF16 rounding at
        # every one of Qwen's 6 or 16 K blocks.
        output = partial.float() if output is None else output.add_(partial)
    if output is None:
        raise RuntimeError("grouped FP8 input width must contain at least one block")
    return output.to(x.dtype)


class FusedMoE(nn.Module):
    """Qwen3 top-k router with all expert weights stacked by expert ID."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        normalize: bool,
    ) -> None:
        super().__init__()
        if hidden_size % 128 or intermediate_size % 128:
            raise ValueError("Qwen3 FP8 expert dimensions must be divisible by 128")
        if not 0 < top_k <= num_experts:
            raise ValueError("invalid number of experts per token")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.normalize = normalize

        # The router is listed in modules_to_not_convert in the official
        # checkpoint and therefore remains in the model's BF16 dtype.
        self.gate = Linear(hidden_size, num_experts, bias=False)
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size,
                hidden_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.gate_up_proj_scale_inv = nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size // 128,
                hidden_size // 128,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size,
                dtype=torch.float8_e4m3fn,
            ),
            requires_grad=False,
        )
        self.down_proj_scale_inv = nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size // 128,
                intermediate_size // 128,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        # torch._scaled_grouped_mm consumes one scale per output column while
        # the checkpoint stores one per 128 columns.  Cache the expanded,
        # K-major views after loading: this costs ~864 MiB for all 48 layers of
        # Qwen3-30B-A3B, but removes 22 allocations/kernels per layer/forward.
        self._gate_up_expanded_scales: torch.Tensor | None
        self._down_expanded_scales: torch.Tensor | None
        self.register_buffer("_gate_up_expanded_scales", None, persistent=False)
        self.register_buffer("_down_expanded_scales", None, persistent=False)
        self.activation = SiluAndMul()
        self.far_weights = None
        self.near_rows = 0
        self.far_rows = 0

    @staticmethod
    def _expand_scales(scales: torch.Tensor) -> torch.Tensor:
        return scales.repeat_interleave(128, dim=1).permute(2, 0, 1).contiguous()

    def prepare_expanded_scales(self) -> None:
        """Materialize grouped-GEMM scale layouts once after checkpoint load."""

        if self._gate_up_expanded_scales is None:
            self._gate_up_expanded_scales = self._expand_scales(
                self.gate_up_proj_scale_inv
            )
        if self._down_expanded_scales is None:
            self._down_expanded_scales = self._expand_scales(
                self.down_proj_scale_inv
            )

    def load_expert_weight(
        self,
        expert_id: int,
        projection: str,
        tensor_name: str,
        loaded_weight: torch.Tensor,
    ) -> None:
        """Copy one official per-expert checkpoint tensor into stacked storage."""

        if not 0 <= expert_id < self.num_experts:
            raise ValueError(f"expert id {expert_id} is out of range")
        if projection in {"gate_proj", "up_proj"}:
            parameter = (
                self.gate_up_proj_scale_inv
                if tensor_name == "weight_scale_inv"
                else self.gate_up_proj
            )
            width = self.intermediate_size // 128 if tensor_name == "weight_scale_inv" else self.intermediate_size
            shard = 0 if projection == "gate_proj" else 1
            destination = parameter.data[expert_id].narrow(0, shard * width, width)
        elif projection == "down_proj":
            parameter = (
                self.down_proj_scale_inv
                if tensor_name == "weight_scale_inv"
                else self.down_proj
            )
            destination = parameter.data[expert_id]
        else:
            raise ValueError(f"unknown expert projection {projection!r}")
        if tensor_name not in {"weight", "weight_scale_inv"}:
            raise ValueError(f"unknown expert tensor {tensor_name!r}")
        if destination.shape != loaded_weight.shape:
            raise ValueError(
                f"expert tensor shape {tuple(loaded_weight.shape)} does not match "
                f"destination {tuple(destination.shape)}"
            )
        destination.copy_(loaded_weight)
        if tensor_name == "weight_scale_inv":
            if projection in {"gate_proj", "up_proj"}:
                self._gate_up_expanded_scales = None
            else:
                self._down_expanded_scales = None

    def split_experts(self, device):
        half = self.num_experts // 2
        self.far_device = device
        self.far_weights = []
        for weight, scale in [
            (self.gate_up_proj, self.gate_up_proj_scale_inv),
            (self.down_proj, self.down_proj_scale_inv),
        ]:
            far_scale = scale.data[half:].to(device)
            self.far_weights.append((weight.data[half:].to(device), far_scale, self._expand_scales(far_scale)))
            weight.data = weight.data[0:half].clone()
            scale.data = scale.data[0:half].clone()
        self._gate_up_expanded_scales = None
        self._down_expanded_scales = None

    def run_experts(self, rows, offsets, weights):
        (gate_up, gate_up_scale, gate_up_expanded), (down, down_scale, down_expanded) = weights
        hidden = grouped_block_fp8_linear(rows, gate_up, gate_up_scale, offsets, gate_up_expanded)
        return grouped_block_fp8_linear(self.activation(hidden), down, down_scale, offsets, down_expanded)

    def run_split(self, routed, expert_offsets):
        half = self.num_experts // 2
        num_near = int(expert_offsets[half - 1])
        num_far = len(routed) - num_near
        self.near_rows += num_near
        self.far_rows += num_far
        outputs = []
        if num_far > 0:
            far_rows = routed[num_near:].to(self.far_device, non_blocking=True)
            far_offsets = (expert_offsets[half:] - num_near).to(self.far_device, non_blocking=True)
            with torch.cuda.device(self.far_device):
                far_output = self.run_experts(far_rows, far_offsets, self.far_weights)
        if num_near > 0:
            near_weights = [
                (self.gate_up_proj, self.gate_up_proj_scale_inv, self._gate_up_expanded_scales),
                (self.down_proj, self.down_proj_scale_inv, self._down_expanded_scales),
            ]
            outputs.append(self.run_experts(routed[0:num_near], expert_offsets[0:half], near_weights))
        if num_far > 0:
            outputs.append(far_output.to(routed.device, non_blocking=True))
        return torch.cat(outputs)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        original_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        router_logits = self.gate(hidden_states)
        token_indices, route_weights, expert_offsets, restore_order = route_tokens(
            router_logits, self.top_k, self.normalize
        )
        self.prepare_expanded_scales()
        routed = hidden_states[token_indices]
        if self.far_weights is not None:
            expert_output = self.run_split(routed, expert_offsets)
        else:
            gate_up = grouped_block_fp8_linear(
                routed,
                self.gate_up_proj,
                self.gate_up_proj_scale_inv,
                expert_offsets,
                self._gate_up_expanded_scales,
            )
            activated = self.activation(gate_up)
            expert_output = grouped_block_fp8_linear(
                activated,
                self.down_proj,
                self.down_proj_scale_inv,
                expert_offsets,
                self._down_expanded_scales,
            )
        expert_output.mul_(route_weights[:, None].to(expert_output.dtype))
        # Restore the original [token, top-k] order and use a fixed-width
        # reduction.  CUDA index_add_ uses atomics for duplicate token indices
        # and caused run-to-run logit drift after 48 MoE layers.
        output = expert_output[restore_order].reshape(
            hidden_states.shape[0], self.top_k, self.hidden_size
        ).sum(dim=1)
        return output.reshape(original_shape)
