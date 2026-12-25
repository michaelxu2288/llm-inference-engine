"""Dense and fine-grained FP8 linear layers used by Qwen3.

The official Qwen FP8 checkpoints store weights in E4M3 with one inverse
scale per 128x128 weight block.  Activations remain BF16 and are quantized
dynamically in 1x128 blocks immediately before the matrix multiplication.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import nn
import torch.nn.functional as F


FP8_BLOCK_SIZE = (128, 128)
WeightShard = int | str


class WeightLoaderParameter(nn.Parameter):
    """A parameter that carries the callback used by the checkpoint loader."""

    weight_loader: Callable[..., None]


def fp8_quantization_config(config) -> dict | None:
    """Return a validated fine-grained FP8 config, or ``None`` for BF16.

    iLLM intentionally supports the serialized format used by Qwen's
    ``-FP8`` checkpoints only.  Treating another quantization format as a
    normal floating checkpoint would silently produce invalid logits, so an
    unsupported quantizer is rejected explicitly.
    """

    quantization = getattr(config, "quantization_config", None)
    if quantization is None:
        return None
    if not isinstance(quantization, Mapping):
        if hasattr(quantization, "to_dict"):
            quantization = quantization.to_dict()
        else:
            raise ValueError("quantization_config must be a mapping")
    quantization = dict(quantization)
    if quantization.get("quant_method") != "fp8":
        raise ValueError(
            "iLLM supports only fine-grained FP8 quantized checkpoints"
        )
    if quantization.get("activation_scheme", "dynamic") != "dynamic":
        raise ValueError("fine-grained FP8 requires dynamic activation scaling")
    if quantization.get("fmt", "e4m3") != "e4m3":
        raise ValueError("fine-grained FP8 requires the e4m3 checkpoint format")
    block_size = tuple(quantization.get("weight_block_size", FP8_BLOCK_SIZE))
    if block_size != FP8_BLOCK_SIZE:
        raise ValueError(
            "iLLM supports only 128x128 fine-grained FP8 weight blocks"
        )
    quantization["weight_block_size"] = block_size
    return quantization


def _check_fp8_dimensions(input_size: int, output_size: int) -> None:
    block_n, block_k = FP8_BLOCK_SIZE
    if input_size % block_k or output_size % block_n:
        raise ValueError(
            "fine-grained FP8 linear dimensions must be divisible by 128; "
            f"got output={output_size}, input={input_size}"
        )


def _require_fp8_cuda(tensor: torch.Tensor) -> None:
    if tensor.device.type != "cuda":
        raise RuntimeError("fine-grained FP8 inference requires a CUDA tensor")
    major, minor = torch.cuda.get_device_capability(tensor.device)
    if (major, minor) < (8, 9):
        raise RuntimeError(
            "fine-grained FP8 inference requires compute capability >= 8.9; "
            f"got {major}.{minor}"
        )


def _quantize_fp8_activation(
    x: torch.Tensor,
    block_size: int = FP8_BLOCK_SIZE[1],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous groups along the last dimension to E4M3.

    Each group receives one FP32 inverse scale.  Computing the absolute
    maximum in FP32 matches the checkpoint's dynamic activation recipe, and a
    unit scale for all-zero groups avoids a zero division without changing the
    quantized values.
    """

    if x.ndim == 0:
        raise ValueError("FP8 activation quantization requires a tensor dimension")
    if block_size <= 0:
        raise ValueError(f"FP8 activation block size must be positive, got {block_size}")
    if x.shape[-1] % block_size:
        raise ValueError(
            "FP8 activation width must be divisible by the block size; "
            f"got width={x.shape[-1]}, block_size={block_size}"
        )

    blocks_per_row = x.shape[-1] // block_size
    blocks = x.float().reshape(-1, blocks_per_row, block_size)
    absmax = blocks.abs().amax(dim=-1)
    scales = absmax / 448.0
    scales = torch.where(absmax == 0, torch.ones_like(scales), scales)
    quantized = (
        blocks.div(scales.unsqueeze(-1))
        .clamp_(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    scale_shape = (*x.shape[:-1], blocks_per_row)
    return quantized.reshape(x.shape).contiguous(), scales.reshape(scale_shape)


def _expand_weight_scales(weight_scale_inv: torch.Tensor) -> torch.Tensor:
    """Return K-major rowwise scales accepted by ``torch._scaled_mm``."""

    return (
        weight_scale_inv.repeat_interleave(FP8_BLOCK_SIZE[0], dim=0)
        .transpose(0, 1)
        .unsqueeze(1)
        .contiguous()
    )


def _block_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None,
    expanded_weight_scales: torch.Tensor | None,
) -> torch.Tensor:
    """Implementation shared by the functional and cached module paths."""

    _require_fp8_cuda(x)
    scaled_mm = getattr(torch, "_scaled_mm", None)
    if scaled_mm is None:
        raise RuntimeError("fine-grained FP8 requires torch._scaled_mm (PyTorch >= 2.8)")
    if x.device != weight.device or x.device != weight_scale_inv.device:
        raise ValueError("FP8 input, weight, and weight scales must be on one device")
    if weight.ndim != 2 or weight_scale_inv.ndim != 2:
        raise ValueError("expected weight [n,k] and scales [n/128,k/128]")
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"expected E4M3 weight, got {weight.dtype}")
    if weight_scale_inv.dtype != torch.float32:
        raise TypeError(f"expected FP32 weight scales, got {weight_scale_inv.dtype}")
    if x.shape[-1] != weight.shape[-1]:
        raise ValueError(
            f"linear input width {x.shape[-1]} does not match weight {weight.shape[-1]}"
        )

    output_size, input_size = weight.shape
    _check_fp8_dimensions(input_size, output_size)
    block_n, block_k = FP8_BLOCK_SIZE
    expected_scales = (output_size // block_n, input_size // block_k)
    if tuple(weight_scale_inv.shape) != expected_scales:
        raise ValueError(
            f"linear scale shape {tuple(weight_scale_inv.shape)} does not match "
            f"{expected_scales}"
        )
    expected_expanded = (input_size // block_k, 1, output_size)
    if expanded_weight_scales is not None and (
        tuple(expanded_weight_scales.shape) != expected_expanded
        or expanded_weight_scales.dtype != torch.float32
        or expanded_weight_scales.device != x.device
        or not expanded_weight_scales.is_contiguous()
    ):
        raise ValueError(
            "expanded linear scales must be contiguous on the input device with "
            f"shape {expected_expanded} and dtype float32"
        )

    original_shape = x.shape
    x_2d = x.reshape(-1, input_size).contiguous()
    quantized_x, input_scales = _quantize_fp8_activation(x_2d, block_k)
    # Materialize K-major storage with explicit shape rather than relying on
    # ``contiguous()``: PyTorch may legally preserve arbitrary strides for
    # size-one dimensions, while _scaled_mm requires scale_a.stride(0) == 1.
    activation_scales = torch.empty(
        input_size // block_k,
        x_2d.shape[0],
        1,
        dtype=input_scales.dtype,
        device=input_scales.device,
    )
    activation_scales.copy_(input_scales.transpose(0, 1).unsqueeze(-1))
    output: torch.Tensor | None = None
    for block_index in range(input_size // block_k):
        start = block_index * block_k
        block_weight = weight[:, start : start + block_k].transpose(0, 1)
        activation_scale = activation_scales[block_index]
        if expanded_weight_scales is None:
            weight_scale = (
                weight_scale_inv[:, block_index]
                .repeat_interleave(block_n)
                .unsqueeze(0)
                .contiguous()
            )
        else:
            weight_scale = expanded_weight_scales[block_index]
        partial = scaled_mm(
            quantized_x[:, start : start + block_k],
            block_weight,
            activation_scale,
            weight_scale,
            out_dtype=torch.bfloat16,
        )
        output = partial.float() if output is None else output.add_(partial)

    if output is None:
        raise RuntimeError("FP8 linear input width must contain at least one block")
    output = output.to(x.dtype)
    if bias is not None:
        output = output + bias
    return output.reshape(*original_shape[:-1], output_size)


def block_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply one Qwen-style W8A8 128x128 block-scaled linear operation."""

    return _block_fp8_linear(x, weight, weight_scale_inv, bias, None)


class Linear(nn.Module):
    """A dense BF16 linear or a serialized fine-grained FP8 linear."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        quant_config: dict | None = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.quant_config = quant_config
        self.is_fp8 = quant_config is not None
        self.weight_scale_inv: WeightLoaderParameter | None
        self._expanded_weight_scales: torch.Tensor | None
        self.bias: WeightLoaderParameter | None

        if self.is_fp8:
            _check_fp8_dimensions(input_size, output_size)
            self.weight = WeightLoaderParameter(
                torch.empty(
                    output_size,
                    input_size,
                    dtype=torch.float8_e4m3fn,
                ),
                requires_grad=False,
            )
            self.weight_scale_inv = WeightLoaderParameter(
                torch.empty(
                    output_size // FP8_BLOCK_SIZE[0],
                    input_size // FP8_BLOCK_SIZE[1],
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            self.weight_scale_inv.weight_loader = self.weight_loader
            self.register_buffer(
                "_expanded_weight_scales", None, persistent=False
            )
        else:
            # Checkpoint loading immediately overwrites the uninitialized data.
            self.weight = WeightLoaderParameter(torch.empty(output_size, input_size))
            self.register_parameter("weight_scale_inv", None)
            self.register_buffer(
                "_expanded_weight_scales", None, persistent=False
            )
        self.weight.weight_loader = self.weight_loader

        if bias:
            self.bias = WeightLoaderParameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: WeightShard | None = None,
    ) -> None:
        if shard_id is not None:
            raise TypeError("an unpacked linear weight does not accept a shard id")
        param.data.copy_(loaded_weight)
        if param is self.weight_scale_inv:
            self._expanded_weight_scales = None

    def prepare_expanded_scales(self) -> None:
        """Cache the rowwise scale layout used by dense FP8 GEMMs."""

        if not self.is_fp8 or self._expanded_weight_scales is not None:
            return
        weight_scale_inv = self.weight_scale_inv
        if weight_scale_inv is None:
            raise RuntimeError("an FP8 linear layer is missing its weight scales")
        self._expanded_weight_scales = _expand_weight_scales(weight_scale_inv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_fp8:
            self.prepare_expanded_scales()
            weight_scale_inv = self.weight_scale_inv
            if weight_scale_inv is None:
                raise RuntimeError("an FP8 linear layer is missing its weight scales")
            return _block_fp8_linear(
                x,
                self.weight,
                weight_scale_inv,
                self.bias,
                self._expanded_weight_scales,
            )
        return F.linear(x, self.weight, self.bias)


class MergedLinear(Linear):
    """Several projections packed along the output dimension."""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
        quant_config: dict | None = None,
    ):
        self.output_sizes = output_sizes
        if quant_config is not None and any(
            size % FP8_BLOCK_SIZE[0] for size in output_sizes
        ):
            raise ValueError(
                "each projection packed into an FP8 linear must end on a "
                "128-row block boundary"
            )
        super().__init__(input_size, sum(output_sizes), bias, quant_config)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: WeightShard | None = None,
    ) -> None:
        if not isinstance(shard_id, int):
            raise TypeError("a merged linear weight requires an integer shard id")
        if param is self.weight_scale_inv:
            scale_sizes = [size // FP8_BLOCK_SIZE[0] for size in self.output_sizes]
            offset = sum(scale_sizes[:shard_id])
            size = scale_sizes[shard_id]
        else:
            offset = sum(self.output_sizes[:shard_id])
            size = self.output_sizes[shard_id]
        destination = param.data.narrow(0, offset, size)
        if destination.shape != loaded_weight.shape:
            raise ValueError(
                f"packed shard shape {tuple(loaded_weight.shape)} does not match "
                f"destination {tuple(destination.shape)}"
            )
        destination.copy_(loaded_weight)
        if param is self.weight_scale_inv:
            self._expanded_weight_scales = None


class QKVLinear(Linear):
    """Q, K, and V projections packed in that order."""

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        num_heads: int,
        num_kv_heads: int | None = None,
        bias: bool = False,
        quant_config: dict | None = None,
    ):
        num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.head_size = head_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        output_sizes = [
            num_heads * head_size,
            num_kv_heads * head_size,
            num_kv_heads * head_size,
        ]
        if quant_config is not None and any(
            size % FP8_BLOCK_SIZE[0] for size in output_sizes
        ):
            raise ValueError(
                "Q, K, and V widths must each end on a 128-row FP8 block boundary"
            )
        self.output_sizes = output_sizes
        super().__init__(hidden_size, sum(output_sizes), bias, quant_config)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: WeightShard | None = None,
    ) -> None:
        if not isinstance(shard_id, str):
            raise TypeError("a QKV weight requires a string shard id")
        shard_index = {"q": 0, "k": 1, "v": 2}.get(shard_id)
        if shard_index is None:
            raise ValueError(f"unknown shard_id {shard_id!r}")
        if param is self.weight_scale_inv:
            sizes = [size // FP8_BLOCK_SIZE[0] for size in self.output_sizes]
        else:
            sizes = self.output_sizes
        offset = sum(sizes[:shard_index])
        destination = param.data.narrow(0, offset, sizes[shard_index])
        if destination.shape != loaded_weight.shape:
            raise ValueError(
                f"packed {shard_id} shape {tuple(loaded_weight.shape)} does not "
                f"match destination {tuple(destination.shape)}"
            )
        destination.copy_(loaded_weight)
        if param is self.weight_scale_inv:
            self._expanded_weight_scales = None
