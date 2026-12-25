import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from illm import LLM, SamplingParams
from illm.config import parse_engine_options


def synchronize():
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def start_decoding(llm, prompt, batch):
    for _ in range(batch):
        llm.add_request(prompt, SamplingParams(temperature=0, max_tokens=20, ignore_eos=True))
    work = 1
    while work > 0:
        _, work = llm.step()
    llm.step()
    llm.step()


def finish(llm):
    while not llm.is_finished():
        llm.step()


def mark_calls(llm):
    run = llm.model_runner.run

    def marked_run(batch):
        synchronize()
        name = "decode "
        if batch.is_prefill:
            name = "prefill "
        torch.cuda.nvtx.range_push(name + str(sum(batch.query_lengths)))
        tokens = run(batch)
        synchronize()
        torch.cuda.nvtx.range_pop()
        return tokens

    llm.model_runner.run = marked_run


parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--engine-option", action="append", default=[])
parser.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64])
parser.add_argument("--contexts", type=int, nargs="+", default=[64, 1024, 4096])
args = parser.parse_args()
llm = LLM(args.model, max_model_len=5120, max_num_batched_tokens=16384,
          enable_prefix_caching=False, **parse_engine_options(args.engine_option))
prompts = []
for line in open(REPO / "eval/data/spec_decode.jsonl"):
    row = json.loads(line)
    if row["category"] == "context-4096":
        long_prompt = llm.tokenizer.encode(row["prompt"])
    else:
        prompts.append(row["prompt"])
outputs = llm.generate(prompts[0:5], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)
for output in outputs:
    print(output["token_ids"])  # compare between runs

mark_calls(llm)
print("batch context step_ms")
for batch in args.batches:
    for context in args.contexts:
        if batch * context > 80000:
            continue  # KV pool
        start_decoding(llm, long_prompt[0:context], batch)
        synchronize()
        start = time.perf_counter()
        for _ in range(10):
            llm.step()
        synchronize()
        print(batch, context, round((time.perf_counter() - start) * 100, 1), flush=True)
        finish(llm)

start_decoding(llm, long_prompt[0:64], 1)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    llm.step()
    synchronize()
kernel_ms = 0
launches = 0
for event in prof.key_averages():
    if event.device_type == DeviceType.CUDA and not event.is_user_annotation:
        kernel_ms += event.self_device_time_total / 1000
    if event.key == "cudaLaunchKernel":
        launches = event.count
print("one step:", round(kernel_ms, 1), "ms of GPU kernels,", launches, "launches")
finish(llm)
llm.exit()
