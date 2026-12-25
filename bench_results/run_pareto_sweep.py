#!/usr/bin/env python3
"""Run a reproducible online-serving rate sweep with a fresh server per point."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
# Exact-Azure calibration on one H100 samples light load, the transition
# region, and overload without spending a fourth fresh-server run per sweep.
DEFAULT_RATES = (0.10, 0.16, 0.24)
DEFAULT_TRACE_START_S = 400
DEFAULT_TRACE_DURATION_S = 180
DEFAULT_WARMUP_TIME_S = 120
DEFAULT_MEASURE_TIME_S = 180
DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-FP8"
DEFAULT_MODEL_REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"


def rate_tag(rate: float) -> str:
    return f"{rate:g}".replace(".", "p")


def server_is_healthy(port: int) -> bool:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        response.read()
        return response.status == 200
    except OSError:
        return False
    finally:
        connection.close()


def wait_for_server(process: subprocess.Popen, port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited during startup with status {process.returncode}")
        if server_is_healthy(port):
            # A healthy port plus a live child proves the child owns the port:
            # losing a bind race kills the loser at startup.
            if process.poll() is not None:
                raise RuntimeError(
                    f"another server owns port {port}; our server exited "
                    f"with status {process.returncode}"
                )
            return
        time.sleep(0.5)
    raise RuntimeError(f"server did not become healthy within {timeout_s:g}s")


def default_port() -> int:
    """One port per job: cluster nodes host two GPUs, so two sweeps can share a
    node and must never race for one hardcoded port."""
    seed = os.environ.get("SLURM_JOB_ID") or str(os.getpid())
    return 10000 + int(seed) % 20000


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=30)
        return
    except subprocess.TimeoutExpired:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def command_output(command: list[str]) -> str | None:
    try:
        return subprocess.run(
            command,
            cwd=REPO,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_config(args, output_dir: Path) -> None:
    config = {
        "model": args.model,
        "model_revision": args.model_revision,
        "trace": str(args.trace),
        "prompt_dataset": str(args.prompt_dataset),
        "prompt_dataset_sha256": command_output([
            "sha256sum", str(args.prompt_dataset),
        ]),
        "trace_start_s": args.trace_start,
        "trace_duration_s": args.trace_duration,
        "rates_requests_per_second": args.rates,
        "repeats": args.repeats,
        "warmup_time_s": args.warmup_time,
        "measure_time_s": args.measure_time,
        "wind_down_time_s": args.wind_down_time,
        "fixed_output_tokens": args.fixed_output_tokens,
        "max_concurrency": args.max_concurrency,
        "timeout_s": args.timeout,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_model_len": args.max_model_len,
        "block_size": args.block_size,
        "num_kv_blocks": args.num_kv_blocks,
        "enable_prefix_caching": args.prefix_caching,
        "log_engine_stats": args.log_engine_stats,
        "batching_policy": args.batching_policy,
        "decode_iterations": args.decode_iterations,
        "server_host": "127.0.0.1",
        "server_port": args.port,
        "fresh_server_per_point": True,
        "rate_order": "ascending on odd repeats, descending on even repeats",
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--short"]),
        "gpu": command_output([
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ]),
    }
    path = output_dir / "sweep_config.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        comparable_keys = set(config) - {
            "git_status",
            "rates_requests_per_second",
            "server_port",
        }
        if any(previous.get(key) != config.get(key) for key in comparable_keys):
            raise RuntimeError(
                f"{path} describes a different sweep; choose a new --output-dir"
            )
        previous["rates_requests_per_second"] = sorted(set(
            previous.get("rates_requests_per_second", [])
            + config["rates_requests_per_second"]
        ))
        previous["git_status"] = config["git_status"]
        previous["server_port"] = config["server_port"]
        path.write_text(json.dumps(previous, indent=2) + "\n", encoding="utf-8")
    else:
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def run_point(args, output_dir: Path, rate: float, repeat: int) -> None:
    tag = f"r{rate_tag(rate)}_rep{repeat}"
    summary_path = output_dir / f"summary_{tag}.json"
    results_path = output_dir / f"results_{tag}.jsonl"
    server_log_path = output_dir / f"server_{tag}.log"
    benchmark_log_path = output_dir / f"benchmark_{tag}.log"

    if summary_path.exists() and results_path.exists():
        print(f"[skip] rate={rate:g} repeat={repeat}: outputs already exist", flush=True)
        return
    if server_is_healthy(args.port):
        raise RuntimeError(f"port {args.port} already has a healthy server")

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    server_command = [
        sys.executable,
        "serve.py",
        "--model", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--max-model-len", str(args.max_model_len),
        "--block-size", str(args.block_size),
        "--batching-policy", args.batching_policy,
        "--decode-iterations", str(args.decode_iterations),
    ]
    for option in args.engine_option:
        server_command += ["--engine-option", option]
    if args.num_kv_blocks is not None:
        server_command += ["--num-kv-blocks", str(args.num_kv_blocks)]
    if not args.prefix_caching:
        server_command.append("--disable-prefix-caching")
    if not args.log_engine_stats:
        server_command.append("--no-log-stats")
    benchmark_command = [
        sys.executable,
        "bench_online.py",
        "--trace", str(args.trace),
        "--prompt-dataset", str(args.prompt_dataset),
        "--trace-start", str(args.trace_start),
        "--trace-duration", str(args.trace_duration),
        "--request-rate", str(rate),
        "--warmup-time", str(args.warmup_time),
        "--measure-time", str(args.measure_time),
        "--wind-down-time", str(args.wind_down_time),
        "--max-concurrency", str(args.max_concurrency),
        "--max-model-len", str(args.max_model_len),
        "--timeout", str(args.timeout),
        "--base-url", f"http://127.0.0.1:{args.port}/v1",
        "--tokenizer", args.model,
        "--output", str(results_path),
        "--summary", str(summary_path),
    ]
    # JSONL traces may request a uniform override. Azure rejects this flag and
    # always uses each row's GeneratedTokens value.
    if args.fixed_output_tokens is not None:
        benchmark_command += [
            "--fixed-output-tokens", str(args.fixed_output_tokens),
        ]

    print(f"[start] rate={rate:g} req/s repeat={repeat}", flush=True)
    with server_log_path.open("w", encoding="utf-8") as server_log:
        process = subprocess.Popen(
            server_command,
            cwd=REPO,
            env=env,
            text=True,
            stdout=server_log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(process, args.port, args.server_start_timeout)
            with benchmark_log_path.open("w", encoding="utf-8") as benchmark_log:
                benchmark = subprocess.run(
                    benchmark_command,
                    cwd=REPO,
                    env=env,
                    text=True,
                    stdout=benchmark_log,
                    stderr=subprocess.STDOUT,
                )
            if benchmark.returncode not in (0, 2) or not summary_path.exists():
                raise RuntimeError(
                    f"benchmark failed with status {benchmark.returncode}; "
                    f"see {benchmark_log_path}"
                )
        finally:
            stop_server(process)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    measured = summary["requests"]["measured"]
    print(
        f"[done] rate={rate:g} repeat={repeat}: "
        f"{measured['succeeded']}/{measured['attempted']} succeeded, "
        f"p95 TTFT={summary['latency_ms']['ttft']['p95']:.1f} ms, "
        f"p95 TPOT={summary['latency_ms']['tpot']['p95']:.1f} ms, "
        f"drain={summary['phases']['drain_s']:.1f}s",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=float, nargs="+", default=list(DEFAULT_RATES))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--warmup-time", type=float, default=DEFAULT_WARMUP_TIME_S,
        help="unmeasured load that builds the initial in-flight request set",
    )
    parser.add_argument("--measure-time", type=float, default=DEFAULT_MEASURE_TIME_S)
    parser.add_argument("--wind-down-time", type=float, default=0)
    parser.add_argument("--trace-start", type=float, default=DEFAULT_TRACE_START_S)
    parser.add_argument(
        "--trace-duration", type=float, default=DEFAULT_TRACE_DURATION_S,
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=REPO / "traces/AzureLLMInferenceTrace_conv.csv",
    )
    parser.add_argument(
        "--prompt-dataset",
        type=Path,
        default=REPO / "traces/benchmark_prompts.jsonl",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )
    parser.add_argument(
        "--model-revision",
        default=DEFAULT_MODEL_REVISION,
        help="immutable Hugging Face revision used when --model is an ID",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="resolve the model only from the local Hugging Face cache",
    )
    parser.add_argument(
        "--fixed-output-tokens", type=int,
        help="JSONL-only uniform output override; Azure always uses GeneratedTokens",
    )
    parser.add_argument("--max-model-len", type=int, default=5120)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=5120)
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="token rows per physical KV-cache block",
    )
    parser.add_argument(
        "--num-kv-blocks",
        type=int,
        help="physical KV-cache blocks (omit for the engine-derived default)",
    )
    parser.add_argument(
        "--prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable or disable exact prompt-prefix reuse",
    )
    parser.add_argument(
        "--log-engine-stats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="retain per-step cache/progress counters in each server log",
    )
    parser.add_argument(
        "--batching-policy",
        choices=("fcfs", "sjf"),
        default="fcfs",
        help="request ordering used by the server",
    )
    parser.add_argument(
        "--decode-iterations",
        type=int,
        default=1,
        help="decode model calls retained per scheduling decision",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=0,
        help="cap on outstanding requests; 0 (the default) means no cap, so an "
             "engine that falls behind shows a growing backlog instead of having "
             "its arrivals throttled",
    )
    parser.add_argument("--engine-option", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument(
        "--port",
        type=int,
        help="server port (default: derived from the Slurm job ID / PID)",
    )
    parser.add_argument("--server-start-timeout", type=float, default=300)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO / "bench_results/pareto/full",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.port is None:
        args.port = default_port()
    if args.repeats < 1:
        raise SystemExit("--repeats must be positive")
    if any(rate <= 0 for rate in args.rates):
        raise SystemExit("all --rates must be positive")
    if not args.trace.is_file():
        raise SystemExit(f"trace does not exist: {args.trace}")
    if not args.prompt_dataset.is_file():
        raise SystemExit(f"prompt dataset does not exist: {args.prompt_dataset}")
    if args.fixed_output_tokens is not None and args.fixed_output_tokens < 1:
        raise SystemExit("--fixed-output-tokens must be positive when given")
    if args.decode_iterations < 1:
        raise SystemExit("--decode-iterations must be positive")
    if args.block_size < 1:
        raise SystemExit("--block-size must be positive")
    if args.num_kv_blocks is not None and args.num_kv_blocks < 1:
        raise SystemExit("--num-kv-blocks must be positive when given")
    model_path = Path(args.model).expanduser()
    if model_path.is_dir():
        args.model = str(model_path.resolve())
    else:
        from huggingface_hub import snapshot_download

        args.model = snapshot_download(
            args.model,
            revision=args.model_revision,
            local_files_only=args.offline,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_config(args, args.output_dir)

    for repeat in range(1, args.repeats + 1):
        rates = args.rates if repeat % 2 else list(reversed(args.rates))
        for rate in rates:
            run_point(args, args.output_dir, rate, repeat)
    print(f"Sweep complete: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
