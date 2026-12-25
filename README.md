# llm inference engine

An inference engine for Qwen3 and Qwen3-MoE models, built around a paged KV cache. It batches requests as they arrive, reuses cached prefixes, and serves an OpenAI-compatible API. The target is Qwen3-30B-A3B in FP8 on one or two H100s.

## What I wrote and what I didn't

This builds on [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) by Xingkai Yu (MIT) and a starter codebase that grew out of it. The model code, the HTTP server, the page pool and prefix index, the benchmark and eval tools, and the tests came with that starter. Anything not in this table is not mine:

| Part | Where |
|---|---|
| Paged KV cache: allocating pages as a request grows, sharing and publishing cached prefixes, evicting when memory runs out | `illm/engine/block_manager.py`, `llm_engine.py` |
| Chunked prefill, so one long prompt can't block everyone else | `illm/engine/scheduler.py`, `model_runner.py` |
| Triton attention kernel that reads through page tables, plus a split version for long contexts | `illm/layers/paged_attention.py` |
| CUDA graphs for decode, captured per batch size | `illm/engine/cuda_graphs.py` |
| Speculative decoding with a small draft model | `illm/engine/speculative.py` |
| Saving a paused request's KV cache to host memory instead of recomputing it | `illm/engine/kv_offload.py` |
| Pipeline parallelism over two GPUs | `illm/engine/pipeline.py` |
| Splitting the MoE experts across two GPUs | `illm/layers/moe.py` |
| Benchmarks for the above | `bench_results/benchmark_*.py`, `analyze_expert_trace.py` |

## Results

One NVIDIA H100 NVL unless noted, PyTorch 2.8.0 (CUDA 12.8), Triton 3.4.0, Qwen3-30B-A3B-FP8.

| | Before | After | With |
|---|---|---|---|
| One decode step, 1 request | 199 ms | 59 ms | CUDA graphs |
| Kernel launches per decode step | 11,780 | 11 | CUDA graphs |
| Median time per output token at 0.25 requests/s | 235 ms | 113 ms | CUDA graphs |
| Tokens per second, 1 request, 16 MT-Bench prompts | 5.0 | 9.6 | Qwen3-0.6B drafting 4 tokens, no CUDA graphs on either side |
| Getting about 4,000 tokens of KV cache back | 888 ms | 7.7 ms | restoring from host memory instead of recomputing |
| GPU memory | 64 GB on one | 32 GB on each of two | pipeline parallelism |

The split attention kernel is about 5x faster than the plain one at 4,096 tokens with 1 request, and slower at 128 tokens. The engine uses it for batches of 8 or fewer, and without CUDA graphs it also waits until the context reaches 1,024 tokens.

First-token answers match Hugging Face on all four check prompts, and the 40-question quality sample scores the same with CUDA graphs on and off. The serving, speculative decoding and memory rows were measured just before a final cleanup of the code. Everything else was repeated after it.

## Limits

- Speculative decoding takes one greedy request at a time. Its output isn't always identical to normal decoding: 4 of the 16 prompts matched exactly, and the others split where two tokens were nearly tied.
- Splitting the experts is about memory, not speed. A decode step goes from 198 ms to 262 ms because of the extra transfers and launches.
- More pipeline microbatches keep the GPUs busier but make each request slower.
- The attention kernels need Linux and an NVIDIA GPU.

## Run it

```bash
pip install -e .
hf download Qwen/Qwen3-30B-A3B-FP8 --local-dir qwen3-30b-fp8

python serve.py --model qwen3-30b-fp8 --max-model-len 5120 \
    --engine-option cuda_graphs=true --engine-option split_kv_tokens=256
```

Then talk to `http://localhost:8000/v1` with any OpenAI client. Or skip the server:

```python
from illm import LLM, SamplingParams

llm = LLM("qwen3-30b-fp8", max_model_len=4096)
print(llm.generate(["Explain a KV cache in one sentence."], SamplingParams(temperature=0, max_tokens=64)))
llm.exit()
```

Every feature is off by default and turned on with `--engine-option name=value`:

| Option | Default | |
|---|---|---|
| `cuda_graphs` | `false` | record decode once per batch size and replay it |
| `split_kv_tokens` | `0` | slice size for the split attention kernel, 256 works well |
| `kv_offload` | `false` | keep a paused request's KV cache in host memory |
| `pipeline_stages` | `1` | set to 2 to split the layers over two GPUs |
| `pipeline_microbatches` | `1` | how many batches are in flight in the pipeline |
| `expert_devices` | `1` | set to 2 to split the experts over two GPUs |

## Test it

```bash
python -m unittest discover -s tests -p 'test_*.py'          # skips the GPU tests without a GPU
MODEL=/path/to/snapshot scripts/check.sh                     # tests, correctness and quality on one GPU
MODEL=/path/to/snapshot scripts/feature_eval.sh graphs       # one row of the results
```

`eval/README.md` explains the checks and `doc/bench_online.md` explains the load test, which replays a real Azure request trace.

## License

MIT, see [LICENSE](LICENSE). The MT-Bench prompts in `eval/data` keep their own Apache 2.0 license.
