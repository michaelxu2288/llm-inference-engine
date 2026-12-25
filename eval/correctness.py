#!/usr/bin/env python3
"""Compare greedy iLLM logits/tokens with Hugging Face and isolated runs.

Gate design (systems differential, calibrated for the FP8 MoE target model):

1. Per-prompt first-token logit NRMSE vs Hugging Face, captured from an
   ISOLATED (batch-of-1) run so both sides use comparable reduction shapes.
2. First-token top-1 agreement with Hugging Face, again from the isolated run.
3. Batch-consistency: the batched first token must equal the isolated first
   token, unless the isolated logit gap between the two candidates is inside
   the cross-implementation noise budget. FP8 grouped matmuls legally resolve
   near-ties differently per batch shape; a flip across a LARGE margin is what
   indicates a real batching/addressing bug (and those also explode the NRMSE).

Multi-token agreement (vs HF and isolated-vs-batched) is reported, and can be
promoted to a gate with the strict opt-in flags. A greedy near-tie anywhere in
a continuation makes the remainder incomparable, so exact multi-token equality
is a diagnostic, not a default pass condition.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import cast

import torch
from huggingface_hub import snapshot_download

REPO = Path(__file__).resolve().parents[1]


def _require_local_illm():
    """Refuse to check a tree other than the one this script sits in.

    A stale ``pip install -e`` from another checkout registers an import finder
    that can answer for this package from that tree, silently swapping
    the engine under evaluation.
    """
    try:
        import illm
    except ModuleNotFoundError:
        raise SystemExit(
            "FATAL: the illm package is not importable. Install it first:\n"
            "    pip install -e .\n"
            "from the repository root (see the README),\n"
            "then rerun this command."
        ) from None

    resolved = Path(illm.__file__).resolve()
    if not resolved.is_relative_to(REPO):
        raise SystemExit(
            f"FATAL: illm imports from {resolved.parent}, not {REPO / 'illm'}.\n"
            "A pip-installed copy is shadowing this checkout. Run:\n"
            "    python -m pip uninstall illm\n"
            "and rerun from the repository root."
        )


DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-FP8"
DEFAULT_MODEL_REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"


class CapturingGreedySampler:
    def __init__(self):
        self.logit_batches: list[torch.Tensor] = []

    def __call__(self, logits: torch.Tensor, temperatures: torch.Tensor) -> torch.Tensor:
        self.logit_batches.append(logits.float().cpu())
        return logits.argmax(dim=-1)


def resolve_model(model: str, revision: str, offline: bool) -> str:
    path = Path(model).expanduser()
    return (
        str(path.resolve())
        if path.is_dir()
        else snapshot_download(
            model, revision=revision, local_files_only=offline
        )
    )


def load_prompts(path: Path, limit: int | None) -> list[dict[str, str]]:
    prompts = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("id"), str) or not isinstance(row.get("prompt"), str):
                raise ValueError(f"{path}:{line_number}: expected string id and prompt")
            prompts.append({"id": row["id"], "prompt": row["prompt"]})
            if limit is not None and len(prompts) >= limit:
                break
    if not prompts:
        raise ValueError(f"no prompts found in {path}")
    return prompts


def prompts_fingerprint(prompts: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for row in prompts:
        digest.update(row["id"].encode())
        digest.update(b"\x00")
        digest.update(row["prompt"].encode())
        digest.update(b"\x00")
    return digest.hexdigest()


def compute_hf_reference(model_path: str, prompts: list[dict[str, str]], max_new_tokens: int):
    """Run the Hugging Face eager reference. Slow: loads the full model."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype="auto",
        device_map="cuda",
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    ).eval()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    logits, continuations = [], []
    with torch.inference_mode():
        for row in prompts:
            inputs = tokenizer(row["prompt"], return_tensors="pt")
            inputs = {key: value.cuda() for key, value in inputs.items()}
            output = model(**inputs, use_cache=False)
            logits.append(output.logits[0, -1].float().cpu())
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
            continuations.append(generated[0, inputs["input_ids"].shape[1]:].cpu().tolist())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return torch.stack(logits), continuations


def hf_reference(args, model_path: str, prompts: list[dict[str, str]]):
    """Load the HF reference from a fixture when possible, else compute it.

    The reference is deterministic given (model revision, prompts,
    max_new_tokens), so checking many versions should pay for the Hugging
    Face model load exactly once per model revision:

        python eval/correctness.py --model ... \
            --hf-reference eval_results/hf_reference.pt
    """
    fingerprint = prompts_fingerprint(prompts)
    fixture = args.hf_reference
    if fixture is not None and fixture.exists():
        payload = torch.load(fixture, weights_only=True)
        if (
            payload.get("model_revision") != args.model_revision
            or payload.get("prompts_sha256") != fingerprint
            or payload.get("max_new_tokens", -1) < args.max_new_tokens
        ):
            raise SystemExit(
                f"--hf-reference {fixture} was built for a different model revision, "
                "prompt set, or shorter continuation; delete it or point at the right fixture"
            )
        continuations = [c[: args.max_new_tokens] for c in payload["continuations"]]
        return payload["logits"].float(), continuations
    logits, continuations = compute_hf_reference(model_path, prompts, args.max_new_tokens)
    if fixture is not None:
        fixture.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_revision": args.model_revision,
                "prompts_sha256": fingerprint,
                "max_new_tokens": args.max_new_tokens,
                "logits": logits,
                "continuations": continuations,
            },
            fixture,
        )
    return logits, continuations


def normalized_rmse(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    error = torch.mean((candidate - reference) ** 2).sqrt().item()
    scale = torch.mean(reference ** 2).sqrt().item()
    return error / max(scale, 1e-12)


def relative_logit_gap(logits: torch.Tensor, preferred: int, alternative: int) -> float:
    """Gap between two candidate tokens, normalized like the NRMSE scale."""
    scale = torch.mean(logits ** 2).sqrt().item()
    gap = (logits[preferred] - logits[alternative]).item()
    return gap / max(scale, 1e-12)


def common_prefix_length(candidate: list[int], reference: list[int]) -> int:
    return next(
        (
            index
            for index, (candidate_token, reference_token) in enumerate(
                zip(candidate, reference)
            )
            if candidate_token != reference_token
        ),
        min(len(candidate), len(reference)),
    )


def evaluate(args) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for checkpoint correctness evaluation")
    from illm import LLM, SamplingParams
    from illm.config import parse_engine_options
    from transformers import AutoTokenizer

    prompts = load_prompts(args.prompts, args.max_prompts)
    model_path = resolve_model(args.model, args.model_revision, args.offline)
    reference_logits, reference_tokens = hf_reference(args, model_path, prompts)
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    encoded_lengths = [len(tokenizer.encode(row["prompt"])) for row in prompts]
    required_length = max(encoded_lengths) + args.max_new_tokens
    if required_length > args.max_model_len:
        raise ValueError(
            f"evaluation needs max_model_len >= {required_length}, got {args.max_model_len}"
        )

    llm = LLM(
        model_path,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=max(16384, args.max_model_len),
        batching_policy="fcfs",
        decode_iterations=1,
        **parse_engine_options(args.engine_option),
    )
    try:
        sampler = CapturingGreedySampler()
        model_runner = llm.model_runner
        if model_runner is None:
            raise RuntimeError("model runner is unavailable")
        model_runner.sampler = sampler
        # Isolated 1-token passes: first-token logits under batch-of-1, the
        # same reduction shape as the Hugging Face reference above.
        isolated_first = []
        isolated_logits = []
        for row in prompts:
            sampler.logit_batches.clear()
            out = llm.generate(
                [row["prompt"]],
                SamplingParams(temperature=0, max_tokens=1),
                use_tqdm=False,
            )[0]
            isolated_first.append(cast(list[int], out["token_ids"]))
            isolated_logits.append(sampler.logit_batches[0][0])
        illm_logits = torch.stack(isolated_logits)
        if illm_logits.shape != reference_logits.shape:
            raise RuntimeError(
                f"logit shape mismatch: iLLM={tuple(illm_logits.shape)}, "
                f"HF={tuple(reference_logits.shape)}"
            )

        batched_outputs = llm.generate(
            [row["prompt"] for row in prompts],
            SamplingParams(temperature=0, max_tokens=args.max_new_tokens),
            use_tqdm=False,
        )
        isolated_outputs = [
            llm.generate(
                [row["prompt"]],
                SamplingParams(temperature=0, max_tokens=args.max_new_tokens),
                use_tqdm=False,
            )[0]
            for row in prompts
        ]
    finally:
        llm.exit()

    rows = []
    for index, row in enumerate(prompts):
        candidate_logits = illm_logits[index]
        reference = reference_logits[index]
        nrmse = normalized_rmse(candidate_logits, reference)
        illm_top1 = int(candidate_logits.argmax())
        hf_top1 = int(reference.argmax())
        batched = cast(list[int], batched_outputs[index]["token_ids"])
        isolated = cast(list[int], isolated_outputs[index]["token_ids"])
        hf_tokens = reference_tokens[index]
        # Batch-consistency: an exact first-token match always passes; a flip
        # passes only when the isolated logits put the two candidates within
        # the cross-implementation noise budget.
        first_flip_gap = None
        if batched[:1] == isolated[:1]:
            batched_consistent = True
        else:
            first_flip_gap = relative_logit_gap(candidate_logits, isolated[0], batched[0])
            batched_consistent = 0 <= first_flip_gap <= args.batch_noise_budget
        rows.append({
            "id": row["id"],
            "prompt_tokens": encoded_lengths[index],
            "logit_nrmse": nrmse,
            "illm_top1": illm_top1,
            "hf_top1": hf_top1,
            "top1_match": illm_top1 == hf_top1 and isolated_first[index] == [hf_top1],
            "batched_first_consistent": batched_consistent,
            "batched_first_flip_gap": first_flip_gap,
            "batched_matches_hf": batched == hf_tokens,
            "isolated_matches_hf": isolated == hf_tokens,
            "hf_common_prefix_tokens": common_prefix_length(batched, hf_tokens),
            "hf_token_matches": sum(
                candidate == reference
                for candidate, reference in zip(batched, hf_tokens)
            ),
            "isolated_matches_batched": isolated == batched,
            "completion_tokens": len(batched),
            "hf_token_ids": hf_tokens,
            "illm_token_ids": batched,
            "isolated_token_ids": isolated,
        })

    report = {
        "model": model_path,
        "model_revision": args.model_revision,
        "prompt_file": str(args.prompts),
        "max_new_tokens": args.max_new_tokens,
        "max_logit_nrmse": args.max_logit_nrmse,
        "batch_noise_budget": args.batch_noise_budget,
        "require_exact_hf_continuation": args.require_exact_hf_continuation,
        "require_exact_batched_continuation": args.require_exact_batched_continuation,
        "requests": rows,
    }
    report["summary"] = {
        "count": len(rows),
        "max_logit_nrmse": max(row["logit_nrmse"] for row in rows),
        "top1_matches": sum(row["top1_match"] for row in rows),
        "batched_first_consistent": sum(row["batched_first_consistent"] for row in rows),
        "batched_hf_matches": sum(row["batched_matches_hf"] for row in rows),
        "hf_token_matches": sum(row["hf_token_matches"] for row in rows),
        "hf_token_total": sum(row["completion_tokens"] for row in rows),
        "isolated_batched_matches": sum(row["isolated_matches_batched"] for row in rows),
    }
    report["passed"] = (
        all(row["logit_nrmse"] <= args.max_logit_nrmse for row in rows)
        and all(row["top1_match"] for row in rows)
        and all(row["batched_first_consistent"] for row in rows)
        and (
            not args.require_exact_hf_continuation
            or all(row["batched_matches_hf"] for row in rows)
        )
        and (
            not args.require_exact_batched_continuation
            or all(row["isolated_matches_batched"] for row in rows)
        )
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"local model path or Hugging Face ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--model-revision",
        default=DEFAULT_MODEL_REVISION,
        help="immutable Hugging Face revision used when --model is an ID",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="resolve a model ID only from the local Hugging Face cache",
    )
    parser.add_argument(
        "--prompts", type=Path, default=REPO / "eval/data/prompts.jsonl",
    )
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-logit-nrmse", type=float, default=0.07)
    parser.add_argument(
        "--batch-noise-budget",
        type=float,
        default=0.15,
        help=(
            "maximum normalized isolated-logit gap across which a batched run "
            "may pick a different first token than the isolated run; flips "
            "across a larger gap indicate a real batching bug. The default is "
            "roughly twice the logit-NRMSE bound because this comparison "
            "crosses two FP8 reduction-shape changes (measured on the "
            "reference: cross-implementation NRMSE up to 0.067, legitimate "
            "batch flips at gap 0.074; addressing bugs produce gaps of whole "
            "units)"
        ),
    )
    parser.add_argument(
        "--hf-reference",
        type=Path,
        help=(
            "fixture file for the Hugging Face reference: loaded when it "
            "exists (skipping the HF model load entirely), created after the "
            "first computation otherwise"
        ),
    )
    parser.add_argument(
        "--require-exact-hf-continuation",
        action="store_true",
        help=(
            "also fail on any multi-token Hugging Face continuation mismatch; "
            "strict diagnostic, not comparable across FP8 reduction orders"
        ),
    )
    parser.add_argument(
        "--require-exact-batched-continuation",
        action="store_true",
        help=(
            "also fail when batched and isolated continuations differ at any "
            "token; strict diagnostic, sensitive to FP8 batch-shape near-ties"
        ),
    )
    parser.add_argument("--engine-option", action="append", default=[])
    parser.add_argument("--output", type=Path, default=REPO / "eval_results/correctness.json")
    return parser


def main() -> int:
    _require_local_illm()
    args = build_parser().parse_args()
    if args.max_prompts is not None and args.max_prompts <= 0:
        raise SystemExit("--max-prompts must be positive")
    if args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")
    if not math.isfinite(args.max_logit_nrmse) or args.max_logit_nrmse < 0:
        raise SystemExit("--max-logit-nrmse must be finite and nonnegative")
    if not math.isfinite(args.batch_noise_budget) or args.batch_noise_budget < 0:
        raise SystemExit("--batch-noise-budget must be finite and nonnegative")
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = report["summary"]
    print(
        f"Correctness: {'PASS' if report['passed'] else 'FAIL'}; "
        f"top-1 {summary['top1_matches']}/{summary['count']}, "
        f"batch-consistent {summary['batched_first_consistent']}/{summary['count']}, "
        f"batched-vs-HF {summary['batched_hf_matches']}/{summary['count']}, "
        f"HF token agreement {summary['hf_token_matches']}/"
        f"{summary['hf_token_total']}, "
        f"max logit NRMSE {summary['max_logit_nrmse']:.6f}"
    )
    print(f"Report: {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
