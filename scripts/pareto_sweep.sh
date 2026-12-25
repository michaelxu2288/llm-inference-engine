#!/bin/bash
# One latency/throughput sweep over three request rates.
# Usage: scripts/pareto_sweep.sh <fcfs|sjf> <decode-iterations>
set -euo pipefail

PYTHON="${PYTHON:-python}"
MODEL="${MODEL:?set MODEL to a local Qwen3-30B-A3B-FP8 snapshot}"
POLICY="${1:?usage: pareto_sweep.sh <fcfs|sjf> <decode-iterations>}"
DITER="${2:?usage: pareto_sweep.sh <fcfs|sjf> <decode-iterations>}"
case "$POLICY" in
    fcfs|sjf) ;;
    *) echo "batching policy must be fcfs or sjf" >&2; exit 2 ;;
esac
# Unique port per job: nodes host two GPUs, so two jobs can share a node and
# must not race for one port (the runner would otherwise benchmark whichever
# server won the bind).
PORT=$((10000 + ${SLURM_JOB_ID:-0} % 20000))

# Exact-length H100 calibration selected 0.10 requests/s as light load, 0.16
# in the transition region, and 0.24 as overload. Every retained row from the
# [400, 580) source interval fits the 5120-token model limit.
#
# Each point sends two unmeasured minutes followed by three measured minutes.
# Calibration showed that a one-minute warmup was too short near capacity.
# Model startup and draining add time beyond these five minutes of traffic.
exec "$PYTHON" bench_results/run_pareto_sweep.py \
    --model "$MODEL" \
    --offline \
    --rates 0.10 0.16 0.24 \
    --repeats 1 \
    --trace-start 400 \
    --trace-duration 180 \
    --warmup-time 120 \
    --measure-time 180 \
    --wind-down-time 0 \
    --max-model-len 5120 \
    --max-num-batched-tokens 5120 \
    --max-num-seqs 64 \
    --max-concurrency 0 \
    --batching-policy "$POLICY" \
    --decode-iterations "$DITER" \
    --port "$PORT" \
    --output-dir "bench_results/current/${POLICY}_d${DITER}"
