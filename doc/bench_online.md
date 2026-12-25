# Online trace benchmark

[`bench_online.py`](../bench_online.py) replays timestamped traffic against the
iLLM OpenAI-compatible server. It uses an open-loop arrival clock: when a
request is due, earlier unfinished requests do not move its scheduled arrival.
If `--max-concurrency` is full, client-side waiting is included in TTFT and E2E.

The workload combines two sources:

- the Azure 2023 conversation trace supplies real arrival timing and the exact
  prompt and output token counts for each request;
- a separate JSONL corpus supplies meaningful prompts from real
  datasets because Azure does not publish customer text.

For each Azure arrival, the client constructs exactly `ContextTokens` token
IDs from the real-prompt corpus. Whenever a corpus prompt fits in that length,
the client preserves one complete prompt at the end of the request and fills
any older context on its left with distinct corpus records. If a filler only
partly fits, only that far-left filler is truncated. If `ContextTokens` is
shorter than every corpus prompt, truncating one prompt is unavoidable and the
request metadata labels that case explicitly. The client sends token IDs
directly to the completions API, avoiding a text retokenization that could
change the count. The same row's `GeneratedTokens` becomes the exact output
length.

The bundled default [`traces/benchmark_prompts.jsonl`](../traces/benchmark_prompts.jsonl)
contains 256 conversation prefixes sampled from
`HuggingFaceH4/ultrachat_200k` (`train_sft`, MIT license) at pinned dataset and
Qwen tokenizer revisions. Its
[`manifest`](../traces/benchmark_prompts.manifest.json) records revisions,
token-length range, and SHA-256. The corpus is pinned; the utility that
rebuilt it is not in this tree.

## Quick start

Install the HTTP benchmark dependency:

```bash
pip install -e '.[benchmark]'
```

Download the pinned Azure trace:

```bash
mkdir -p traces
curl -L \
  https://raw.githubusercontent.com/Azure/AzurePublicDataset/790921015d50dd6aae7f7e47f39ba0e235ad6b08/data/AzureLLMInferenceTrace_conv.csv \
  -o traces/AzureLLMInferenceTrace_conv.csv
echo '2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8  traces/AzureLLMInferenceTrace_conv.csv' \
  | sha256sum --check
```

Prepare a real-prompt corpus with one object per line:

```json
{"id":"arc-42","prompt":"Which property explains why ice floats on water? ...","source":{"dataset":"allenai/ai2_arc","split":"test"}}
{"id":"gsm8k-17","prompt":"A school bought 8 boxes with 24 pencils each. ...","source":{"dataset":"openai/gsm8k","split":"test"}}
```

`prompt` is required and must be nonempty. `id` (or `request_id`) is optional
but should be stable and unique. `source` is optional metadata. The file should
contain enough varied examples and enough total tokenized text to construct
the Azure lengths of interest. Use the same immutable corpus for every rate in
a comparison.

Start the server:

```bash
python serve.py \
  --model Qwen/Qwen3-30B-A3B-FP8 \
  --model-revision d206ba732169f29bb77fbf80fc2c4b81d4d30782 \
  --offline \
  --max-model-len 5120
```

Run a short functional smoke replay at 0.10 requests/second. Each request uses
its own prompt and output lengths from the trace:

```bash
python bench_online.py \
  --trace traces/AzureLLMInferenceTrace_conv.csv \
  --prompt-dataset traces/benchmark_prompts.jsonl \
  --prompt-seed 0 \
  --trace-start 400 \
  --trace-duration 180 \
  --request-rate 0.10 \
  --warmup-time 5 \
  --measure-time 20 \
  --wind-down-time 0 \
  --max-model-len 5120
```

`--trace-duration 180` selects three minutes on the source trace clock. The
client sends traffic for 5 seconds of warmup and 20 seconds of measurement,
then stops arrivals and drains unfinished requests. This short run checks that
the server, trace adapter, exact token-count contract, and result files work;
it is too short to use as a performance result. Use the sweep
for reported measurements: `scripts/pareto_sweep.sh <fcfs|sjf> <decode_iterations>`
fixes the trace interval, offered rates, phase lengths, engine limits, and
output paths.

## CLI flags

### Input and server

| Flag | Default | Meaning |
| --- | --- | --- |
| `--trace PATH` | required | Azure CSV arrival trace, or a normalized prompt-bearing JSONL trace. |
| `--trace-format {auto,azure,jsonl}` | `auto` | Parser selection. `auto` treats `.csv` as Azure and `.json`/`.jsonl` as line-delimited JSON. |
| `--prompt-dataset PATH` | `traces/benchmark_prompts.jsonl` | JSONL corpus of real prompts used to construct exact-length Azure token-ID prompts. Override it to compare another pinned corpus. |
| `--prompt-seed N` | `0` | Changes the deterministic corpus ordering used to construct Azure prompts. It does not change token counts or arrival timing. |
| `--base-url URL` | `http://localhost:8000/v1` | API prefix. It must end in `/v1`; preflight calls `/health` and `/v1/models`. |
| `--model ID` | discovered model | `model` value sent in HTTP requests. It does not load or change the server model. |
| `--tokenizer ID_OR_PATH` | served model | Tokenizer used to count real corpus prompts. Set it when `/v1/models` returns a non-loadable alias. It must match the server tokenizer. |

### Trace timing and offered rate

| Flag | Default | Meaning |
| --- | --- | --- |
| `--trace-start SEC` | `0` | Start offset from the trace's earliest timestamp. This is source-trace time, not a benchmark delay or row number. |
| `--trace-duration SEC` | through trace end | Length of the half-open source interval `[start, start + duration)`. This selects trace data; it does not set benchmark run time. |
| `--request-rate R` | required | Target average arrivals in requests/second. One scale factor is applied to every source gap, preserving bursts, quiet periods, and ties. |

The selected interval becomes a cyclic pattern. It repeats continuously when
the configured benchmark phases last longer than one scaled trace cycle.
Repetition does not restart at a phase boundary.

### Benchmark phases and client load

| Flag | Default | Meaning |
| --- | --- | --- |
| `--warmup-time SEC` | `10` | Send normal traffic for this many seconds before measurement. These arrivals are excluded from final latency and throughput distributions. `0` disables warmup. |
| `--measure-time SEC` | `60` | Scheduled-arrival interval included in final statistics. It must be greater than zero. |
| `--wind-down-time SEC` | warmup time | Continue normal unmeasured traffic after measurement so measured tail requests finish under load. Then stop arrivals and drain. `0` disables wind-down. |
| `--max-concurrency N` | `256` | Maximum dispatched, unfinished HTTP requests. Waiting for a client slot counts in TTFT/E2E. Use `0` for no client-side limit, as the sweep does. This is not the server batch-size limit. |
| `--timeout SEC` | `300` | Hard per-request deadline after dispatch. Stream activity does not reset it. |

Phases are assigned by scheduled arrival using half-open intervals:

```text
warmup      [0, W)
measurement [W, W + M)
wind-down   [W + M, W + M + D)
drain       no arrivals; wait for all unfinished requests
```

There are no barriers between phases. A warmup request may overlap
measurement, and a measured request remains measured if it completes during
wind-down or drain. This avoids dropping slow tail requests from statistics.

### Token and generation controls

| Flag | Default | Meaning |
| --- | --- | --- |
| `--fixed-output-tokens N` | unset | JSONL-only override that gives every request the same output length and disables EOS stopping. Azure already uses each row's exact `GeneratedTokens`, so it rejects this flag. |
| `--max-model-len N` | `4096` | Local prompt-plus-output limit; it must match the server. Azure rows whose `ContextTokens + GeneratedTokens` exceed this value are filtered. The sweep uses `5120`, which retains every row in its selected interval. |
| `--temperature X` | `0` | Sampling temperature from 0 through 2. `0` is greedy. Azure output length is independent of sampling because EOS stopping is disabled. |
| `--default-max-tokens N` | `128` | Budget for a prompt-bearing JSONL row that omits `max_tokens`; ignored when fixed output is set. |

Every request uses SSE streaming and asks for
`stream_options.include_usage=true`. The iLLM server emits a final usage
frame before `[DONE]`; completion counts and TPOT use that exact server count,
not retokenized visible text.
For Azure, the client requires the server usage to report exactly
`ContextTokens` prompt tokens and `GeneratedTokens` completion tokens, with
`finish_reason="length"`. A mismatch fails the request. For JSONL,
`--fixed-output-tokens` must be positive and smaller than
`--max-model-len`.

### Result files

| Flag | Default | Meaning |
| --- | --- | --- |
| `--output PATH` | `online_benchmark_results.jsonl` | One record per attempted request, including phase, schedule/dispatch timing, exact usage, finish reason, and source metadata. |
| `--summary PATH` | `online_benchmark_summary.json` | Aggregate configuration, hashes, request counts, latency/throughput metrics, and Azure exact-length validation. |
| `--save-text` | off | Retain generated text in per-request results. Timing and token counts do not depend on this. |

The result paths must differ from each other and from the trace. For Azure,
neither result path may overwrite the prompt dataset. A completed run exits
with status 2 if any measured request fails its HTTP, SSE, timeout, or
token-length contract.

## Exact Azure token lengths

The Azure adapter uses:

| CSV column | Use |
| --- | --- |
| `TIMESTAMP` | Source arrival time and temporal pattern. |
| `ContextTokens` | Exact number of prompt token IDs sent to the server. |
| `GeneratedTokens` | Exact `max_tokens`; the client sends `ignore_eos=true` so an EOS token does not stop generation early. |

An Azure row is replayable only when:

```text
ContextTokens + GeneratedTokens <= max_model_len
```

Rows that exceed the configured limit are counted as filtered rather than
having either trace length clamped. The sweep uses
`--max-model-len 5120`, which is large enough for every row in its selected
Azure interval.

The client tokenizes the pinned real-prompt corpus once and gives it a stable
ordering determined by `--prompt-seed`. The replay index chooses where to
start scanning that order. It selects a prompt no longer than `ContextTokens`
and keeps that entire prompt as the newest context, at the end of the token-ID
list. When more tokens are needed, successive distinct records are prepended.
Those records closest to the primary prompt remain complete; only the far-left
record is shortened when it does not fit exactly. If no record is short enough
to fit whole, the client deterministically takes a prefix of one record and
labels the materialization as a truncated real-prompt prefix. The resulting
JSON request carries `prompt` as a token-ID list, not as text. Per-request
metadata identifies the primary prompt, lists contributors in token order, and
records which contributor (if any) was truncated.

The final server usage frame independently checks both trace counts. Aggregate
`azure_prompt_matching` reports local materialization exactness separately
from server-observed prompt-count exactness and coverage. It retains
`all_prompt_lengths_exact` as a combined check: it is true only when every
measured prompt was built to the target locally and every measured request
received an equal server usage count. The same section reports completion
length checks and source-prompt coverage. In a successful Azure run, every
local and server-observed prompt-length error is zero.

Admission, prefill-token throughput, and total prompt-token accounting always
use exact server usage. For a successful Azure request, this prompt count is
equal to `ContextTokens` by contract.

The repository copy of the Azure trace is distributed under CC-BY-4.0. Preserve
attribution to Pratyush Patel et al., “Splitwise: Efficient generative LLM
inference using phase splitting,” ISCA 2024.

## Prompt-bearing trace JSONL

Instead of Azure plus a corpus, a trace may carry its own requests:

```json
{"request_id":"r1","timestamp":0.0,"prompt":"Explain paged attention.","prompt_tokens":6,"max_tokens":64}
{"request_id":"r2","timestamp":0.2,"messages":[{"role":"user","content":"Write a CUDA kernel."}],"max_tokens":128}
```

Each line requires `timestamp` and exactly one of `prompt` or `messages`.
Optional fields are `request_id`, `max_tokens`, `prompt_tokens`, and `source`.
When `prompt_tokens` is present it is used for local admission, then replaced
by exact server usage in successful result accounting. Without it, the server
decides whether the request fits. `--fixed-output-tokens` may also be used with
this format to enforce uniform generation length.

## Metrics

All user-visible latency starts at scheduled arrival, including client
scheduler lag and concurrency wait:

```text
TTFT = first nonempty streamed content - scheduled arrival
E2E  = data: [DONE] received - scheduled arrival
TPOT = (E2E - TTFT) / (server completion tokens - 1)
```

TPOT is unavailable for fewer than two output tokens. Latency distributions
include successful measurement-phase arrivals only; failures are counted by
type. The raw summary divides the measured cohort by `--measure-time` to show
how much work arrived during measurement. The Pareto aggregation tool instead
divides completed requests and their exact server-reported tokens by the time
from measurement start through the last measured request's completion. Use
this **drained-cohort throughput** in reports: unlike the raw arrival-window
rate, it cannot make an overloaded server appear to keep up merely because its
backlog finishes later during drain.

The selected source pattern is scaled uniformly. If it contains `N` arrivals,
its replay period is `N / request_rate`; therefore a short measurement window
covering only part of a bursty cycle can have a scheduled rate slightly
different from the requested long-run average.

## Validation

Run the GPU-free tests with:

```bash
python -m unittest \
  tests.test_bench_online \
  tests.test_pareto_sweep \
  tests.test_serve_protocol -v
```

For reported comparisons, retain both result files plus the GPU/model revision,
server command, Azure trace hash, prompt-corpus hash, tokenizer, prompt seed,
source interval, request rate, phase times, and output-length policy.
