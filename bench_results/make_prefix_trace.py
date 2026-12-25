#!/usr/bin/env python3
"""Build an exact-token workload from a filtered Azure trace interval.

The selected rows keep their Azure prompt lengths, output lengths, and relative
arrival pattern. A configurable fraction receives the same exact token prefix;
all remaining token IDs are deterministic and request-specific.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from bench_online import load_azure_trace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--azure-trace",
        type=Path,
        default=REPO / "traces/AzureLLMInferenceTrace_conv.csv",
    )
    parser.add_argument("--trace-start", type=float, default=400)
    parser.add_argument("--trace-duration", type=float, default=180)
    parser.add_argument("--max-model-len", type=int, default=5120)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-requests", type=int, default=24)
    parser.add_argument("--shared-fraction", type=float, default=0.5)
    parser.add_argument("--shared-prefix-tokens", type=int, default=1024)
    parser.add_argument("--min-prompt-tokens", type=int, default=1280)
    parser.add_argument("--min-output-tokens", type=int, default=32)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _even_subset(values: list, count: int) -> list:
    """Choose ``count`` ordered values across the complete source interval."""
    if count > len(values):
        raise ValueError(f"requested {count} rows, but only {len(values)} are eligible")
    if count == 1:
        return [values[len(values) // 2]]
    return [
        values[round(index * (len(values) - 1) / (count - 1))]
        for index in range(count)
    ]


def main() -> int:
    args = build_parser().parse_args()
    if args.num_requests <= 0:
        raise SystemExit("--num-requests must be positive")
    if not 0 <= args.shared_fraction <= 1:
        raise SystemExit("--shared-fraction must be between 0 and 1")
    if args.shared_prefix_tokens <= 0 or args.min_prompt_tokens <= 0:
        raise SystemExit("prompt and prefix token counts must be positive")
    if args.min_prompt_tokens <= args.shared_prefix_tokens:
        raise SystemExit("--min-prompt-tokens must exceed --shared-prefix-tokens")
    if not 0 < args.min_output_tokens <= args.max_output_tokens:
        raise SystemExit("output-token bounds must be positive and ordered")
    if not args.azure_trace.is_file():
        raise SystemExit(f"Azure trace does not exist: {args.azure_trace}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        use_fast=True,
        local_files_only=args.offline,
    )
    tokenizer_path = Path(args.tokenizer)
    resolved_tokenizer = (
        str(tokenizer_path.resolve()) if tokenizer_path.exists() else args.tokenizer
    )
    tokenizer_revision = getattr(tokenizer, "_commit_hash", None)
    if not isinstance(tokenizer_revision, str):
        init_kwargs = getattr(tokenizer, "init_kwargs", {})
        if isinstance(init_kwargs, dict):
            candidate_revision = init_kwargs.get("_commit_hash")
            tokenizer_revision = (
                candidate_revision if isinstance(candidate_revision, str) else None
            )
    resolved_path = Path(resolved_tokenizer)
    if tokenizer_revision is None and resolved_path.parent.name == "snapshots":
        tokenizer_revision = resolved_path.name
    special_ids = set(tokenizer.all_special_ids)
    ordinary_ids = [
        token_id for token_id in range(len(tokenizer)) if token_id not in special_ids
    ]
    if len(ordinary_ids) < 1024:
        raise SystemExit("tokenizer has too few ordinary token IDs for this workload")

    azure, skipped, window = load_azure_trace(
        args.azure_trace,
        args.max_model_len,
        args.trace_start,
        args.trace_duration,
    )
    eligible = [
        request
        for request in azure
        if request.source["azure_context_tokens"] >= args.min_prompt_tokens
        and args.min_output_tokens
        <= request.source["azure_generated_tokens"]
        <= args.max_output_tokens
    ]
    try:
        selected = _even_subset(eligible, args.num_requests)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    rng = random.Random(args.seed)
    shared_count = round(args.num_requests * args.shared_fraction)
    shared_requests = set(rng.sample(range(args.num_requests), shared_count))

    def stream(start: int, length: int, stride: int) -> list[int]:
        size = len(ordinary_ids)
        return [ordinary_ids[(start + index * stride) % size] for index in range(length)]

    common_prefix = stream(
        args.seed * 7919 + 17,
        args.shared_prefix_tokens,
        31,
    )
    rows = []
    for request_index, request in enumerate(selected):
        prompt_tokens = int(request.source["azure_context_tokens"])
        output_tokens = int(request.source["azure_generated_tokens"])
        base = (args.seed + 1) * 104729 + request_index * 10007
        if request_index in shared_requests:
            prompt = common_prefix + stream(
                base + 313,
                prompt_tokens - args.shared_prefix_tokens,
                41 + 2 * request_index,
            )
        else:
            prompt = stream(base, prompt_tokens, 37 + 2 * request_index)
        source = dict(request.source)
        source.update({
            "workload": "controlled-azure-prefix-v1",
            "materialized_prompt_tokens": prompt_tokens,
            "shares_common_prefix": request_index in shared_requests,
            "shared_prefix_tokens": (
                args.shared_prefix_tokens if request_index in shared_requests else 0
            ),
        })
        rows.append({
            "request_id": f"controlled-{request_index:04d}",
            "timestamp": request.timestamp,
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "max_tokens": output_tokens,
            "ignore_eos": True,
            "source": source,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    args.output.write_text(encoded, encoding="utf-8")
    manifest = {
        "schema": "illm-controlled-azure-prefix-trace-v1",
        "trace": str(args.output),
        "sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
        "source_trace": str(args.azure_trace),
        "source_trace_sha256": hashlib.sha256(args.azure_trace.read_bytes()).hexdigest(),
        "source_trace_start_s": args.trace_start,
        "source_trace_duration_s": args.trace_duration,
        "source_rows_filtered_by_engine_limit": dict(skipped),
        "source_window_start_timestamp": window.start_timestamp,
        "tokenizer": args.tokenizer,
        "resolved_tokenizer": resolved_tokenizer,
        "tokenizer_revision": tokenizer_revision,
        "num_requests": args.num_requests,
        "shared_requests": shared_count,
        "shared_fraction": args.shared_fraction,
        "shared_prefix_tokens": args.shared_prefix_tokens,
        "min_prompt_tokens": args.min_prompt_tokens,
        "output_token_range": [args.min_output_tokens, args.max_output_tokens],
        "seed": args.seed,
        "selection": "evenly spaced eligible rows in source order",
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Trace: {args.output}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
