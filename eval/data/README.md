# Evaluation data

`prompts.dev.jsonl` holds four short prompts for the correctness check. `quality.dev.jsonl` holds 40
questions from [MMLU](https://github.com/hendrycks/test), [ARC](https://allenai.org/data/arc),
[HellaSwag](https://github.com/rowanz/hellaswag) and [GSM8K](https://github.com/openai/grade-school-math);
each row records where it came from.

## Speculative decoding prompts

`spec_decode.jsonl` contains the full text of 88 prompts. The benchmark reads
this file locally and does not download datasets.

| Suite | Prompts | Content |
|---|---:|---|
| `mtbench` | 16 | First two questions by ID from each MT-Bench category; the default |
| `mtbench-full` | 80 | All MT-Bench first-turn prompts, with original category labels |
| `smoke` | 8 | First question by ID from each MT-Bench category; a subset of the 80 |
| `long` | 8 | Synthetic field-note documents: four cases at each of two context lengths |
| `all` | 88 | MT-Bench plus the long-context supplement |

The standard settings are greedy decoding, normal EOS stopping, at most 128
output tokens, one request at a time, and the target model's chat template with
thinking disabled. One untimed workload pass is followed by one measured repeat.
The 16-prompt subset keeps every category represented while bounding
runtime; all 80 source prompts remain in the committed JSONL. See
`scripts/feature_eval.sh` for commands.
The first token is produced by prefill and excluded from decode TPS.

### MT-Bench source and attribution

Source: LMSYS / FastChat, `fastchat/llm_judge/data/mt_bench/question.jsonl`,
revision `b494d0c6b4e7935f1764f8439e75da3e66beccc7`.

- [Pinned source](https://github.com/lm-sys/FastChat/blob/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge/data/mt_bench/question.jsonl)
- Lianmin Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*,
  2023, [arXiv:2306.05685](https://arxiv.org/abs/2306.05685).
- The upstream FastChat Apache 2.0 license is retained in `MT_BENCH_LICENSE.txt`.

**Changes from the source:** each record retains only the first user turn;
records are ordered by question ID and gain new IDs, suite labels, smoke
selection, and provenance. The first-turn prompt text is unchanged. Second
turns and reference answers are omitted. This is a generation-speed workload
using MT-Bench prompts, not the official multi-turn MT-Bench quality score.
It uses no judge model or API.

### Long-context supplement

These eight prompts were authored for this benchmark. They ask for a handover
memo using facts near the start of a fictional document, followed by unrelated
station records. Each case has an approximately 2K-token and 4K-token version.
`expected_facts` supports manual checks; the driver does not score memo quality.
These synthetic inputs test long-context access. Report their results
separately from MT-Bench; their repeated structure is not representative of all
natural documents.

Lengths were measured with the pinned Qwen3 tokenizer and the benchmark's
chat template. Exact lengths are recorded in `spec_decode.manifest.json`.
Other tokenizers can produce different lengths. The driver checks that the
entire prompt plus output allowance fits, and records actual token counts.
The new synthetic text and builder use this repository's MIT license.

### Provenance and rebuilding

`spec_decode.manifest.json` records the dataset hash, source revision/hash,
upstream license hash, builder hash, smoke IDs, and long-context lengths.
The builder is here for provenance. The benchmark runs on the committed JSONL.

To reproduce the file, download the pinned source and its `LICENSE` to local
files, then run:

```bash
python eval/data/build_spec_prompts.py \
  --mtbench-source /path/to/question.jsonl \
  --upstream-license /path/to/FastChat-LICENSE \
  --tokenizer "$MODEL" --output-dir /path/to/rebuilt-data
```

The builder verifies the source hash and uses only local tokenizer files.
