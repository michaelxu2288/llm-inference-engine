import json
import os
from dataclasses import dataclass, field
from typing import Literal

from transformers import AutoConfig, Qwen3Config, Qwen3MoeConfig

from illm.layers.linear import fp8_quantization_config


def parse_engine_options(items):
    options = {}
    for item in items:
        name, value = item.split("=")
        options[name] = json.loads(value)
    return options


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 64
    max_model_len: int = 4096
    block_size: int = 16
    num_kv_blocks: int | None = None
    enable_prefix_caching: bool = True
    batching_policy: Literal["fcfs", "sjf"] = "fcfs"
    decode_iterations: int = 1
    cuda_graphs: bool = False
    split_kv_tokens: int = 0
    kv_offload: bool = False
    pipeline_stages: int = 1
    pipeline_microbatches: int = 1
    expert_devices: int = 1
    hf_config: Qwen3Config | Qwen3MoeConfig = field(init=False)
    # A model may declare several stop tokens: Qwen3's generation_config lists both
    # <|im_end|> (151645) and <|endoftext|> (151643).
    eos: set[int] = field(default_factory=set)

    def __post_init__(self):
        if not os.path.isdir(self.model):
            raise ValueError(f"model must be a local directory: {self.model}")
        hf_config = AutoConfig.from_pretrained(self.model)
        if not isinstance(hf_config, (Qwen3Config, Qwen3MoeConfig)):
            raise ValueError(
                "iLLM supports Qwen3 and Qwen3-MoE checkpoints; "
                f"got model_type={getattr(hf_config, 'model_type', None)!r}"
            )
        self.hf_config = hf_config
        model_type = hf_config.model_type
        quant_config = fp8_quantization_config(self.hf_config)
        if model_type == "qwen3_moe" and quant_config is None:
            raise ValueError(
                "Qwen3-MoE support currently requires an official fine-grained "
                "FP8 checkpoint"
            )
        self.max_model_len = min(
            self.max_model_len,
            self.hf_config.max_position_embeddings,
        )

        if self.max_model_len <= 0:
            raise ValueError("max_model_len must be positive")
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if (
            self.block_size <= 0
            or self.block_size > 64
            or self.block_size & (self.block_size - 1)
        ):
            raise ValueError("block_size must be a power of two between 1 and 64")
        blocks_per_max_sequence = (
            self.max_model_len + self.block_size - 1
        ) // self.block_size
        if self.num_kv_blocks is None:
            # Reserve max_num_seqs logical maximum-length regions at block
            # granularity.
            self.num_kv_blocks = self.max_num_seqs * blocks_per_max_sequence
        elif self.num_kv_blocks < blocks_per_max_sequence:
            raise ValueError(
                "num_kv_blocks must hold at least one max_model_len sequence"
            )
        if self.batching_policy not in {"fcfs", "sjf"}:
            raise ValueError(f"unknown batching_policy: {self.batching_policy}")
        if self.decode_iterations <= 0:
            raise ValueError("decode_iterations must be positive")
