#!/bin/bash
# Prefix-cache hit rate and prefill chunk size. Usage: scripts/cache_sweep.sh <prefix|chunk>
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODEL="${MODEL:?set MODEL to the local Qwen3-30B-A3B-FP8 snapshot}"
STUDY="${1:?usage: cache_sweep.sh <prefix|chunk>}"

run_prefix() {
    for FRACTION in 0 0.5 1; do
        TAG="${FRACTION/./p}"
        TRACE="bench_results/current/prefix_f${TAG}.jsonl"
        "$PYTHON" bench_results/make_prefix_trace.py \
            --tokenizer "$MODEL" --offline --output "$TRACE" \
            --shared-fraction "$FRACTION" --shared-prefix-tokens 1024 \
            --min-prompt-tokens 1280 --min-output-tokens 32 \
            --max-output-tokens 128
        for CACHE in on off; do
            CACHE_FLAG="--prefix-caching"
            if [[ "$CACHE" == off ]]; then CACHE_FLAG="--no-prefix-caching"; fi
            "$PYTHON" bench_results/run_pareto_sweep.py \
                --model "$MODEL" --offline --trace "$TRACE" \
                --rates 0.20 --repeats 1 \
                --trace-start 0 --trace-duration 180 \
                --warmup-time 20 --measure-time 60 --wind-down-time 0 \
                --max-model-len 5120 --max-num-seqs 16 \
                --max-num-batched-tokens 5120 --num-kv-blocks 512 \
                --max-concurrency 0 --log-engine-stats "$CACHE_FLAG" \
                --output-dir "bench_results/current/prefix_f${TAG}_${CACHE}"
        done
    done
}

run_chunk() {
    TRACE="bench_results/current/long_prompts.jsonl"
    "$PYTHON" bench_results/make_prefix_trace.py \
        --tokenizer "$MODEL" --offline --output "$TRACE" \
        --shared-fraction 0 --shared-prefix-tokens 1024 \
        --num-requests 20 --min-prompt-tokens 3072 \
        --min-output-tokens 64 --max-output-tokens 512
    for BUDGET in 5120 1024 256; do
        "$PYTHON" bench_results/run_pareto_sweep.py \
            --model "$MODEL" --offline --trace "$TRACE" \
            --rates 0.25 --repeats 1 \
            --trace-start 0 --trace-duration 180 \
            --warmup-time 30 --measure-time 90 --wind-down-time 0 \
            --max-model-len 5120 --max-num-seqs 16 \
            --max-num-batched-tokens "$BUDGET" --num-kv-blocks 1024 \
            --max-concurrency 0 --no-prefix-caching --log-engine-stats \
            --output-dir "bench_results/current/chunk_b${BUDGET}"
    done
}

case "$STUDY" in
    prefix) run_prefix ;;
    chunk) run_chunk ;;
    *) echo "study must be prefix or chunk" >&2; exit 2 ;;
esac
