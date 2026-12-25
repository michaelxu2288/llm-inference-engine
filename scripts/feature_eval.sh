#!/bin/bash
# Runs behind the results in the README, one feature per call.
# Usage: MODEL=... DRAFT=... scripts/feature_eval.sh <baseline|graphs|split|pipeline|experts|offload|spec|kernels|correctness>
# pipeline and experts need two GPUs, everything else needs one.
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODEL="${MODEL:?set MODEL to a local Qwen3-30B-A3B-FP8 snapshot}"
OUT=bench_results/current
mkdir -p "$OUT"

sweep() {
    local name="$1" rates="$2"; shift 2
    "$PYTHON" bench_results/run_pareto_sweep.py --model "$MODEL" --offline --rates $rates --repeats 1 \
        --trace-start 400 --trace-duration 180 --warmup-time 120 --measure-time 180 --wind-down-time 0 \
        --max-model-len 5120 --max-num-batched-tokens 512 --max-num-seqs 64 --max-concurrency 0 \
        --log-engine-stats --output-dir "$OUT/$name" "$@"
}

case "${1:?usage: feature_eval.sh <feature>}" in
    baseline) sweep baseline "0.25 0.7 1.0" ;;
    graphs)   sweep graphs "0.25 0.7 1.0" --engine-option cuda_graphs=true ;;
    split)    sweep split "0.25 0.7 1.0" --engine-option cuda_graphs=true --engine-option split_kv_tokens=256 ;;
    pipeline) sweep pipeline "0.25 0.7 1.0" --engine-option cuda_graphs=true --engine-option pipeline_stages=2 \
                  --engine-option pipeline_microbatches="${MICROBATCHES:-2}" ;;
    experts)  sweep experts "0.25 0.7 1.0" --engine-option expert_devices=2 ;;
    offload)  sweep offload "0.15 0.25 0.5" --num-kv-blocks 2048 --no-prefix-caching --engine-option kv_offload=true ;;
    spec)     : "${DRAFT:?set DRAFT to a local Qwen3-0.6B snapshot}"
              "$PYTHON" eval/spec_decode.py run --model "$MODEL" --suite mtbench --mode baseline --output "$OUT/spec_baseline.json"
              for K in 2 4 6; do
                  "$PYTHON" eval/spec_decode.py run --model "$MODEL" --suite mtbench --mode speculative \
                      --engine-factory eval.spec_adapter:create_engine \
                      --method-options "{\"draft_model\":\"$DRAFT\",\"draft_length\":$K}" --output "$OUT/spec_k$K.json"
              done ;;
    kernels)  "$PYTHON" bench_results/benchmark_decode_latency.py --model "$MODEL" --engine-option cuda_graphs=true
              "$PYTHON" bench_results/benchmark_split_decode.py
              "$PYTHON" bench_results/benchmark_kv_offload.py --model "$MODEL" ;;
    correctness) mkdir -p eval_results
              "$PYTHON" eval/correctness.py --model "$MODEL" --offline --prompts eval/data/prompts.dev.jsonl \
                  --hf-reference eval_results/hf_reference.dev.pt --engine-option cuda_graphs=true ;;
    *) echo "unknown feature: $1" >&2; exit 2 ;;
esac
