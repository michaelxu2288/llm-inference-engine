#!/bin/bash
# One-GPU check: unit tests, a deterministic smoke test, correctness against
# Hugging Face, and a small quality sample.
# Usage: MODEL=/path/to/snapshot scripts/check.sh
set -euo pipefail

PYTHON="${PYTHON:-python}"
export MODEL="${MODEL:?set MODEL to a local Qwen3-30B-A3B-FP8 snapshot}"
mkdir -p eval_results

echo "########## [1/4] unit tests ##########"
"$PYTHON" -m unittest discover -s tests -p 'test_*.py' -v 2>&1 | tail -15

echo "########## [2/4] deterministic smoke test ##########"
"$PYTHON" - <<'PY'
import os
from illm import LLM, SamplingParams

llm = LLM(os.environ["MODEL"], max_model_len=4096,
          max_num_batched_tokens=4096, max_num_seqs=8)
try:
    print(llm.generate(["Hello, iLLM."],
                       SamplingParams(temperature=0, max_tokens=4),
                       use_tqdm=False)[0])
finally:
    llm.exit()
PY

echo "########## [3/4] differential correctness (dev prompts) ##########"
"$PYTHON" eval/correctness.py --model "$MODEL" --offline \
    --prompts eval/data/prompts.dev.jsonl \
    --hf-reference eval_results/hf_reference.dev.pt \
    --output eval_results/correctness.dev.json

echo "########## [4/4] quality sample (dev slice) ##########"
"$PYTHON" eval/quality_eval.py --model "$MODEL" \
    --data eval/data/quality.dev.jsonl \
    --mmlu-samples 12 --arc-samples 12 --hellaswag-samples 8 --gsm8k-samples 8 \
    --output eval_results/quality.dev.json
echo "########## CHECK COMPLETE ##########"
