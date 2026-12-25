#!/usr/bin/env python3
"""Single-request speculative decoding benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = REPO / "eval/data/spec_decode.jsonl"
SCHEMA = "illm-spec-decode-v1"
COUNTERS = ("proposed_draft_tokens", "accepted_draft_tokens", "verification_rounds")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_prompts(path: Path, suite: str) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = set()
    for row in rows:
        for key in ("id", "category", "suite", "prompt"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"invalid prompt field {key}: {row.get('id')}")
        if row["id"] in ids:
            raise ValueError(f"duplicate prompt ID: {row['id']}")
        ids.add(row["id"])
    source_suite = "mtbench" if suite == "mtbench-full" else suite
    selected = [row for row in rows if suite == "all" or row["suite"] == source_suite
                or (suite == "smoke" and row.get("smoke") is True)]
    if suite == "mtbench":
        # The bundled source is ordered by question ID. Keep two per category
        # to bound runtime while exercising all eight workload categories.
        counts = defaultdict(int)
        balanced = []
        for row in selected:
            category = row["category"]
            if counts[category] < 2:
                balanced.append(row)
                counts[category] += 1
        selected = balanced
    if not selected:
        raise ValueError(f"no prompts in suite {suite}")
    return selected


def read_counters(engine) -> dict:
    getter = getattr(engine, "get_speculation_stats", None)
    if not callable(getter):
        raise ValueError("speculative mode requires engine.get_speculation_stats()")
    stats = getter()
    if not isinstance(stats, dict):
        raise ValueError("get_speculation_stats() must return a dictionary")
    result = {}
    for key in COUNTERS:
        value = stats.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative Python integer")
        result[key] = value
    return result


def run_request(engine, prompt_ids, params, *, speculative, synchronize,
                timeout=600.0, clock=perf_counter) -> dict:
    """Time prefill separately; each decode step returns committed token deltas.

    Synchronization covers all devices used by the engine. Counter reads and
    text decoding are outside the timed decode region. No per-step CUDA timing
    or synchronization is added by the driver.
    """
    if not engine.is_finished():
        raise ValueError("the benchmark requires an idle engine before each request")
    instrumented = speculative or callable(getattr(engine, "get_speculation_stats", None))
    initial = read_counters(engine) if instrumented else None
    synchronize()
    started = clock()
    request_id = engine.add_request(list(prompt_ids), params)
    tokens = []
    first_done = False
    decode_started = None
    finished = False
    steps = 0
    decode_steps = 0
    eos = set(engine.config.eos)
    try:
        while not finished:
            if clock() - started > timeout:
                raise TimeoutError(f"request exceeded {timeout:g} seconds")
            steps += 1
            if steps > len(prompt_ids) + params.max_tokens + 8:
                raise RuntimeError("engine made too many steps without completing")
            outputs, _ = engine.step()  # Work count is not an output-token count.
            if len(outputs) != 1 or outputs[0].seq_id != request_id:
                raise ValueError("each step must return one delta for the active request")
            output = outputs[0]
            delta = list(output.new_token_ids)
            if any(type(token) is not int or token < 0 for token in delta):
                raise ValueError("output tokens must be nonnegative Python integers")
            if first_done:
                decode_steps += 1
                if not delta:
                    raise ValueError("a decode step must commit at least one token")
            elif len(delta) > 1:
                raise ValueError("prefill must return exactly one first target token")
            tokens.extend(delta)
            if len(tokens) > params.max_tokens:
                raise ValueError("engine exceeded the output limit")
            if any(token in eos for token in tokens[:-1]):
                raise ValueError("engine committed tokens after EOS")
            should_finish = bool(tokens) and (
                tokens[-1] in eos or len(tokens) == params.max_tokens)
            finished = bool(output.finished)
            if finished != should_finish or engine.is_finished() != finished:
                raise ValueError("inconsistent EOS/output-limit or engine completion state")
            if finished:
                reason = "stop" if tokens[-1] in eos else "length"
                if output.finish_reason != reason:
                    raise ValueError(f"expected finish_reason={reason}")
            if not first_done and delta:
                synchronize()
                prefill_seconds = clock() - started
                if instrumented and read_counters(engine) != initial:
                    raise ValueError("draft proposals/verification must start after prefill")
                first_done = True
                decode_started = clock()
        synchronize()
        decode_seconds = clock() - decode_started if decode_steps else 0.0
        stats = None
        if instrumented:
            final = read_counters(engine)
            changes = {key: final[key] - initial[key] for key in COUNTERS}
            proposed, accepted, rounds = (changes[key] for key in COUNTERS)
            if min(changes.values()) < 0 or accepted > proposed or accepted > len(tokens) - 1:
                raise ValueError("invalid cumulative speculative counter deltas")
            if proposed and not rounds:
                raise ValueError("draft proposals require a verification round")
            if not speculative and any(changes.values()):
                raise ValueError("baseline mode must disable speculative decoding")
            stats = changes if speculative else None
        if decode_steps and (not math.isfinite(decode_seconds) or decode_seconds <= 0):
            raise ValueError("invalid decode elapsed time")
        return {
            "token_ids": tokens, "output_tokens": len(tokens),
            "decode_tokens": len(tokens) - 1, "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds, "decode_steps": decode_steps,
            "finish_reason": output.finish_reason, "speculation": stats,
        }
    finally:
        if not engine.is_finished():
            engine.abort_seq(request_id)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups["overall"].append(row)
        groups[f"{row['suite']}/{row['category']}"].append(row)
    result = {}
    for name, items in groups.items():
        tokens = sum(row["decode_tokens"] for row in items)
        seconds = sum(row["decode_seconds"] for row in items)
        stats = [row["speculation"] for row in items if row["speculation"] is not None]
        proposed = sum(row[COUNTERS[0]] for row in stats)
        accepted = sum(row[COUNTERS[1]] for row in stats)
        rounds = sum(row[COUNTERS[2]] for row in stats)
        result[name] = {
            "requests": len(items), "decode_tokens": tokens,
            "decode_seconds": seconds, "decode_tps": ratio(tokens, seconds),
            "acceptance_rate": ratio(accepted, proposed),
            "committed_tokens_per_verification": ratio(tokens, rounds),
            "proposed_draft_tokens": proposed if stats else None,
            "accepted_draft_tokens": accepted if stats else None,
            "verification_rounds": rounds if stats else None,
            "first_token_only_requests": sum(row["decode_tokens"] == 0 for row in items),
        }
    return result


def compare_runs(baseline: dict, candidate: dict) -> dict:
    for run in (baseline, candidate):
        if run.get("schema") != SCHEMA or run.get("complete") is not True:
            raise ValueError("comparison requires two complete benchmark result files")
    if baseline["metadata"]["mode"] != "baseline":
        raise ValueError("the first result must be target-only baseline mode")
    # Method-specific configuration and code commits may differ. The workload,
    # target, precision, hardware and common execution settings must match.
    if baseline["metadata"]["comparison_key"] != candidate["metadata"]["comparison_key"]:
        raise ValueError("target, workload, software, hardware, or common settings differ")

    def index(run):
        indexed = {(row["id"], row["repeat"]): row for row in run["results"]}
        if len(indexed) != len(run["results"]):
            raise ValueError("duplicate prompt/repeat result")
        return indexed

    left, right = index(baseline), index(candidate)
    if not left or left.keys() != right.keys():
        raise ValueError("comparison requires the same prompt IDs and repeats")
    mismatches = []
    for key, before in left.items():
        after = right[key]
        if before["prompt_token_ids"] != after["prompt_token_ids"]:
            raise ValueError(f"prompt tokenization differs: {key}")
        a, b = before["token_ids"], after["token_ids"]
        if a != b or before["finish_reason"] != after["finish_reason"]:
            pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            mismatches.append({
                "id": key[0], "repeat": key[1], "first_difference_index": pos,
                "baseline_token": a[pos] if pos < len(a) else None,
                "candidate_token": b[pos] if pos < len(b) else None,
                "baseline_length": len(a), "candidate_length": len(b),
            })
    base_summary, cand_summary = summarize(list(left.values())), summarize(list(right.values()))
    groups = {}
    for name, values in base_summary.items():
        other = cand_summary[name]
        groups[name] = {
            "baseline": values, "candidate": other,
            "decode_tps_speedup": ratio(other["decode_tps"], values["decode_tps"])
            if other["decode_tps"] is not None else None,
        }
    return {
        "schema": "illm-spec-comparison-v1", "requests": len(left),
        "exact_matches": len(left) - len(mismatches), "mismatches": mismatches,
        "status": "investigate_mismatches" if mismatches else "exact_match",
        "summary": groups,
    }


def write_json(path: Path, value: dict):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=REPO, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--porcelain")}


def run(args):
    if args.output.exists():
        raise FileExistsError(f"choose a new output path: {args.output}")
    if args.mode == "speculative" and not args.engine_factory:
        raise ValueError("--mode speculative requires --engine-factory module:function")
    options = json.loads(args.method_options)
    if not isinstance(options, dict):
        raise ValueError("--method-options must be a JSON object")
    if options and not args.engine_factory:
        raise ValueError("--method-options requires an explicit engine factory")
    # Set offline mode before importing model libraries. Only local checkpoints
    # and the committed prompt file are used by this driver.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from illm import LLM, SamplingParams

    model = Path(args.model).expanduser().resolve()
    if not model.is_dir():
        raise ValueError(f"model must be a local checkpoint directory: {model}")
    if not torch.cuda.is_available():
        raise ValueError("this benchmark requires a CUDA allocation")
    prompts = load_prompts(args.prompts, args.suite)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    engine_kwargs = {
        "max_model_len": args.max_model_len, "max_num_seqs": 1,
        "max_num_batched_tokens": args.prefill_budget,
        "enable_prefix_caching": False, "decode_iterations": 1,
    }
    if args.engine_factory:
        module, name = args.engine_factory.split(":", 1)
        factory = getattr(importlib.import_module(module), name)
        engine = factory(model=str(model), mode=args.mode,
                         engine_kwargs=dict(engine_kwargs), method_options=options)
    else:
        engine = LLM(str(model), **engine_kwargs)

    def synchronize():
        # A custom multi-process engine must also join remote device work.
        hook = getattr(engine, "benchmark_synchronize", None)
        if hook is not None:
            hook()
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)

    try:
        actual = {key: getattr(engine.config, key) for key in engine_kwargs}
        if actual != engine_kwargs:
            raise ValueError(f"engine did not apply common benchmark settings: {actual}")
        speculative = args.mode == "speculative"
        if speculative:
            read_counters(engine)
        prepared = []
        for row in prompts:
            tokens = list(engine.tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False,
            ))
            if not tokens or len(tokens) + args.max_new_tokens > engine.config.max_model_len:
                raise ValueError(f"{row['id']}: {len(tokens)} prompt + {args.max_new_tokens} "
                                 "output tokens exceed max_model_len; no truncation is applied")
            prepared.append((row, tokens))
        versions = {name: importlib.metadata.version(name)
                    for name in ("torch", "transformers", "triton")}
        devices = [{"name": torch.cuda.get_device_name(i),
                    "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                    "capability": list(torch.cuda.get_device_capability(i))}
                   for i in range(torch.cuda.device_count())]
        target_files = {p.name: digest(p.read_bytes()) for p in model.iterdir()
                        if p.is_file() and p.suffix in (".json", ".jinja")}
        comparison_key = {
            "target_model": str(model), "target_file_sha256": target_files,
            "dataset_sha256": digest(args.prompts.read_bytes()), "suite": args.suite,
            "prompt_ids": [row["id"] for row, _ in prepared],
            "max_new_tokens": args.max_new_tokens, "temperature": 0, "ignore_eos": False,
            "enable_thinking": False, "seed": args.seed, "repeats": args.repeats,
            "warmup_passes": args.warmup,
            "common_engine_settings": actual, "eos_ids": sorted(engine.config.eos),
            "num_kv_blocks": engine.config.num_kv_blocks, "block_size": engine.config.block_size,
            "chat_template": engine.tokenizer.chat_template,
            "software": versions, "cuda": torch.version.cuda, "devices": devices,
        }
        metadata = {
            "mode": args.mode, "engine_factory": args.engine_factory,
            "method_options": options, "comparison_key": comparison_key,
            "git": git_info(), "created_at": datetime.now(timezone.utc).isoformat(),
            "command": sys.argv, "warmup_requests": args.warmup * len(prepared),
            "request_timeout_seconds": args.request_timeout,
            "num_kv_blocks": engine.config.num_kv_blocks, "block_size": engine.config.block_size,
        }
        output = {"schema": SCHEMA, "complete": False, "metadata": metadata,
                  "results": [], "summary": {}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Refuse to replace a previous experiment.
        with args.output.open("x") as stream:
            json.dump(output, stream)
        for index in range(args.warmup):
            for row, tokens in prepared:
                run_request(engine, tokens, SamplingParams(temperature=0, max_tokens=args.max_new_tokens),
                            speculative=speculative, synchronize=synchronize,
                            timeout=args.request_timeout)
                print(f"warmup={index} {row['id']}", flush=True)
        for repeat in range(args.repeats):
            for row, prompt_ids in prepared:
                result = run_request(
                    engine, prompt_ids, SamplingParams(temperature=0, max_tokens=args.max_new_tokens),
                    speculative=speculative, synchronize=synchronize, timeout=args.request_timeout,
                )
                result.update({"id": row["id"], "suite": row["suite"],
                               "category": row["category"], "repeat": repeat,
                               "prompt_token_ids": prompt_ids, "prompt_tokens": len(prompt_ids),
                               "text": engine.tokenizer.decode(result["token_ids"], skip_special_tokens=True)})
                output["results"].append(result)
                output["summary"] = summarize(output["results"])
                write_json(args.output, output)
                tps = ratio(result["decode_tokens"], result["decode_seconds"])
                print(f"{row['id']} repeat={repeat} output={result['output_tokens']} "
                      f"decode_tps={tps if tps is not None else 'N/A'}", flush=True)
        if speculative and not output["summary"]["overall"]["proposed_draft_tokens"]:
            raise ValueError("speculative run proposed no draft tokens")
        output["complete"] = True
        write_json(args.output, output)
        print(json.dumps(output["summary"], indent=2))
    finally:
        engine.exit()


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("run", help="run the benchmark on an engine")
    benchmark.add_argument("--model", required=True)
    benchmark.add_argument("--mode", choices=("baseline", "speculative"), default="baseline")
    benchmark.add_argument("--engine-factory", help="module:function, see eval/spec_adapter.py")
    benchmark.add_argument("--method-options", default="{}", help="JSON passed only to the factory")
    benchmark.add_argument("--prompts", type=Path, default=DATA)
    benchmark.add_argument("--suite", choices=("smoke", "mtbench", "mtbench-full", "long", "all"),
                           default="mtbench", help="mtbench selects two prompts per category (16 total)")
    benchmark.add_argument("--max-new-tokens", type=positive, default=128)
    benchmark.add_argument("--max-model-len", type=positive, default=5120)
    benchmark.add_argument("--prefill-budget", type=positive, default=5120)
    benchmark.add_argument("--repeats", type=positive, default=1)
    benchmark.add_argument("--warmup", type=positive, default=1,
                           help="untimed passes over the selected workload (default: 1)")
    benchmark.add_argument("--seed", type=int, default=0)
    benchmark.add_argument("--request-timeout", type=positive, default=600)
    benchmark.add_argument("--output", type=Path, required=True)
    comparison = commands.add_parser("compare", help="compare two completed runs; CPU only")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        report = compare_runs(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
