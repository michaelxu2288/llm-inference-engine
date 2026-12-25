# Checks

Run everything from the repository root. With an editable install, make sure it points at this checkout. Both evaluation scripts refuse to run against another one.

## Unit tests

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Most tests run without a GPU. The CUDA ones skip themselves when there isn't one.

## Correctness against Hugging Face (one H100)

Four prompts, one per length bucket:

```bash
python eval/correctness.py \
  --model /path/to/Qwen3-30B-A3B-FP8/snapshot --offline \
  --prompts eval/data/prompts.dev.jsonl \
  --hf-reference eval_results/hf_reference.dev.pt \
  --output eval_results/correctness.dev.json
```

The first run loads the Hugging Face model to compute the reference and caches it in the `--hf-reference` file. Later runs skip that load. It passes when:

- first-token logit NRMSE is at most 0.07;
- the first token matches Hugging Face, each prompt run alone;
- batched and single runs agree on the first token, allowing a logit gap of at most 0.15 after normalizing by the RMS of the single run.

Longer outputs are compared and reported, but a mismatch doesn't fail the check. FP8 matmuls can break near-ties differently for each batch shape.

## Quality sample (one H100, about 2 minutes)

40 questions: 12 MMLU, 12 ARC-Challenge, 8 HellaSwag and 8 GSM8K.

```bash
python eval/quality_eval.py \
  --model /path/to/Qwen3-30B-A3B-FP8/snapshot \
  --data eval/data/quality.dev.jsonl \
  --mmlu-samples 12 --arc-samples 12 --hellaswag-samples 8 --gsm8k-samples 8 \
  --output eval_results/quality.dev.json
```

A sample this small catches a broken kernel or cache. It is not a benchmark score.

`scripts/check.sh` runs all of the above in order.
