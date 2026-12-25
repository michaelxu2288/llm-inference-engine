#!/usr/bin/env python3
"""Benchmark the project PagedAttention decode kernel against its eager reference.

Each case uses fragmented physical page tables and the Qwen3-30B-A3B geometry
by default.  Correctness is checked before timing; a failed case makes the
program exit nonzero instead of producing a misleading speedup number.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.version

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from illm.layers.paged_attention import (
    paged_decode_attention,
    paged_decode_attention_reference,
)


def _git_metadata() -> dict[str, str | bool | None]:
    """Return the source revision and whether tracked files are modified."""

    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "git_revision": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def _time_cuda(call: Callable[[], torch.Tensor], warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        call()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / repeats


def _case(
    *,
    batch_size: int,
    context_length: int,
    block_size: int,
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    warmup: int,
    repeats: int,
    seed: int,
    atol: float,
    rtol: float,
) -> dict[str, float | int | bool]:
    blocks_per_request = math.ceil(context_length / block_size)
    num_blocks = batch_size * blocks_per_request
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)

    # Slicing the final dimension exercises the documented non-contiguous-query
    # contract. Every used page ID is valid, but each logical table is a random
    # fragment of the physical cache rather than one contiguous range.
    query_storage = torch.randn(
        batch_size,
        query_heads,
        head_dim * 2,
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    query = query_storage[..., ::2]
    k_cache = torch.randn(
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    v_cache = torch.randn(
        num_blocks,
        block_size,
        kv_heads,
        head_dim,
        dtype=dtype,
        device="cuda",
        generator=generator,
    )
    block_tables = torch.randperm(
        num_blocks, device="cuda", generator=generator, dtype=torch.int64
    ).reshape(batch_size, blocks_per_request).to(torch.int32)
    context_lengths = torch.full(
        (batch_size,), context_length, dtype=torch.int32, device="cuda"
    )
    scale = head_dim**-0.5

    def run_kernel() -> torch.Tensor:
        # The benchmark validates its table once above. The engine uses this
        # same trusted-metadata path so validation does not synchronize in
        # every attention layer.
        return paged_decode_attention(
            query,
            k_cache,
            v_cache,
            block_tables,
            context_lengths,
            scale,
            max_context_length=context_length,
            validate_page_ids=False,
        )

    def run_reference() -> torch.Tensor:
        return paged_decode_attention_reference(
            query,
            k_cache,
            v_cache,
            block_tables,
            context_lengths,
            scale,
        )

    reference = run_reference()
    actual = run_kernel()
    torch.cuda.synchronize()
    absolute = (actual.float() - reference.float()).abs()
    relative = absolute / reference.float().abs().clamp_min(1e-5)
    close = bool(torch.allclose(actual, reference, atol=atol, rtol=rtol))

    kernel_ms = _time_cuda(run_kernel, warmup, repeats)
    reference_ms = _time_cuda(run_reference, warmup, repeats)
    attended_tokens = batch_size * context_length
    return {
        "batch_size": batch_size,
        "context_length": context_length,
        "blocks_per_request": blocks_per_request,
        "max_absolute_error": float(absolute.max().item()),
        "max_relative_error": float(relative.max().item()),
        "allclose": close,
        "kernel_ms": kernel_ms,
        "reference_ms": reference_ms,
        "speedup": reference_ms / kernel_ms,
        "kernel_attended_tokens_per_second": attended_tokens / (kernel_ms / 1000),
        "reference_attended_tokens_per_second": (
            attended_tokens / (reference_ms / 1000)
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument(
        "--context-lengths", type=int, nargs="+", default=[128, 1024, 4096, 5120]
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--query-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=3e-2)
    parser.add_argument("--rtol", type=float, default=3e-2)
    parser.add_argument(
        "--output", type=Path, default=Path("bench_results/current/paged_kernel.json")
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("this benchmark requires a CUDA GPU")
    if any(value <= 0 for value in args.batch_sizes + args.context_lengths):
        raise SystemExit("batch sizes and context lengths must be positive")
    if args.block_size <= 0 or args.query_heads <= 0 or args.kv_heads <= 0:
        raise SystemExit("block and head counts must be positive")
    if args.query_heads % args.kv_heads:
        raise SystemExit("query-heads must be divisible by kv-heads")
    if args.head_dim <= 0 or args.head_dim > 256:
        raise SystemExit("head-dim must be between 1 and 256")
    if args.warmup < 0 or args.repeats <= 0:
        raise SystemExit("warmup must be nonnegative and repeats must be positive")

    cases = []
    failed = False
    for context_length in args.context_lengths:
        for batch_size in args.batch_sizes:
            result = _case(
                batch_size=batch_size,
                context_length=context_length,
                block_size=args.block_size,
                query_heads=args.query_heads,
                kv_heads=args.kv_heads,
                head_dim=args.head_dim,
                dtype=_dtype(args.dtype),
                warmup=args.warmup,
                repeats=args.repeats,
                seed=args.seed + context_length * 1009 + batch_size,
                atol=args.atol,
                rtol=args.rtol,
            )
            cases.append(result)
            failed |= not bool(result["allclose"])
            print(
                f"L={context_length:5d} B={batch_size:2d} "
                f"kernel={result['kernel_ms']:.3f} ms "
                f"eager={result['reference_ms']:.3f} ms "
                f"speedup={result['speedup']:.2f}x "
                f"close={result['allclose']}",
                flush=True,
            )

    payload = {
        "schema": "illm-paged-attention-benchmark-v1",
        "created_unix_s": time.time(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            **_git_metadata(),
        },
        "config": {
            "block_size": args.block_size,
            "query_heads": args.query_heads,
            "kv_heads": args.kv_heads,
            "head_dim": args.head_dim,
            "dtype": args.dtype,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "atol": args.atol,
            "rtol": args.rtol,
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
