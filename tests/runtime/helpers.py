from types import SimpleNamespace
from typing import cast

import torch
from torch.overrides import TorchFunctionMode

from illm.config import Config


class CpuTensorMode(TorchFunctionMode):
    """Run metadata tensor operations on CPU without prescribing a CUDA API.

    Accept direct CUDA factories, .cuda(), .to(), and pinned staging buffers.
    Device placement itself is checked separately by the CUDA tests.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func in (torch.Tensor.cuda, torch.Tensor.pin_memory):
            return args[0]
        if func is torch.Tensor.to and len(args) > 1:
            device = args[1]
            if isinstance(device, (str, torch.device, int)):
                args = (args[0], torch.device("cpu"), *args[2:])
        if "device" in kwargs:
            kwargs["device"] = "cpu"
        if "pin_memory" in kwargs:
            kwargs["pin_memory"] = False
        return func(*args, **kwargs)


def scheduler_config(
    *,
    batching_policy="fcfs",
    max_num_seqs=8,
    max_num_batched_tokens=128,
    block_size=4,
    num_kv_blocks=128,
    enable_prefix_caching=False,
    eos=None,
) -> Config:
    return cast(Config, SimpleNamespace(
        batching_policy=batching_policy,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        num_kv_blocks=num_kv_blocks,
        enable_prefix_caching=enable_prefix_caching,
        eos=set() if eos is None else set(eos),
    ))
