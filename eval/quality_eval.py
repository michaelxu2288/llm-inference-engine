#!/usr/bin/env python3
"""Run a bounded, deterministic model-quality sanity suite.

The input is a committed JSONL file.  No dataset or model artifacts are
downloaded by this program.  Multiple-choice examples are evaluated with
continuation log likelihood using iLLM's already-loaded model; GSM8K is
evaluated with deadline-aware greedy generation.

This is intentionally a small regression/sanity suite, not a drop-in
replacement for each dataset's official leaderboard harness.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import subprocess
from time import perf_counter
from typing import Any, Iterable, Sequence as TypingSequence

import torch
import torch.nn.functional as F
import torch.version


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


DEFAULT_DATA = REPO / "eval/data/quality.jsonl"
DEFAULT_OUTPUT = REPO / "eval_results/quality.json"
TASKS = ("mmlu", "arc_challenge", "hellaswag", "gsm8k")
MC_TASKS = TASKS[:3]
SOURCE_FIELDS = (
    "repository",
    "revision",
    "config",
    "split",
    "source_id",
    "source_index",
    "license",
    "raw_sha256",
)


class DatasetFormatError(ValueError):
    """The JSONL container is malformed enough that no denominator is known."""


@dataclass(slots=True)
class QualityExample:
    id: str
    task: str
    prompt: str | None
    choices: list[str] | None
    answer_index: int | None
    answer_text: str | None
    source: dict[str, Any]
    input_error: str | None = None


@dataclass(slots=True)
class Candidate:
    example_id: str
    choice_index: int
    input_token_ids: list[int]
    target_token_ids: list[int]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> list[float | None]:
    """Return a two-sided 95% Wilson score interval."""

    if total < 0 or successes < 0 or successes > total:
        raise ValueError("Wilson counts must satisfy 0 <= successes <= total")
    if total == 0:
        return [None, None]
    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
        / denominator
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def _row_error(row: dict[str, Any], task: str) -> str | None:
    errors: list[str] = []
    if row.get("schema") != "illm-quality-example-v1":
        errors.append("unsupported or missing row schema")
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        errors.append("prompt must be a nonempty string")
    elif row.get("prompt_sha256") != hashlib.sha256(prompt.encode("utf-8")).hexdigest():
        errors.append("prompt_sha256 does not match prompt")
    source = row.get("source")
    if not isinstance(source, dict):
        errors.append("source must be an object")
    else:
        missing = [name for name in SOURCE_FIELDS if name not in source]
        if missing:
            errors.append("source is missing " + ", ".join(missing))
        revision = source.get("revision")
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            errors.append("source revision must be a lowercase 40-character commit")
        raw_hash = source.get("raw_sha256")
        if not isinstance(raw_hash, str) or re.fullmatch(r"[0-9a-f]{64}", raw_hash) is None:
            errors.append("source raw_sha256 must be a lowercase SHA-256")

    evaluation = row.get("evaluation")
    expected_method = (
        "greedy_generation_numeric_exact_match"
        if task == "gsm8k"
        else "choice_conditional_log_likelihood"
    )
    if not isinstance(evaluation, dict) or evaluation.get("method") != expected_method:
        errors.append(f"evaluation.method must be {expected_method!r}")

    answer_text = row.get("answer_text")
    if not isinstance(answer_text, str) or not answer_text.strip():
        errors.append("answer_text must be a nonempty string")

    if task in MC_TASKS:
        choices = row.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) < 2
            or any(not isinstance(choice, str) or not choice for choice in choices)
        ):
            errors.append("choices must contain at least two nonempty strings")
        answer_index = row.get("answer_index")
        if not isinstance(answer_index, int) or isinstance(answer_index, bool):
            errors.append("answer_index must be an integer")
        elif isinstance(choices, list) and not 0 <= answer_index < len(choices):
            errors.append("answer_index is outside choices")
    else:
        if row.get("choices") != []:
            errors.append("GSM8K choices must be an empty list")
        if row.get("answer_index") is not None:
            errors.append("GSM8K answer_index must be null")
    return "; ".join(errors) or None


def load_quality_data(path: Path) -> list[QualityExample]:
    """Load the exact committed schema while retaining row-level errors.

    A syntactically invalid row, missing id/task, duplicate id, or unknown task
    is fatal because it cannot be assigned reliably to a task denominator.
    Other schema problems are reported as invalid examples and still count.
    """

    rows: list[QualityExample] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise DatasetFormatError(f"{path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise DatasetFormatError(f"{path}:{line_number}: expected an object")
            row_id = row.get("id")
            task = row.get("task")
            if not isinstance(row_id, str) or not row_id:
                raise DatasetFormatError(
                    f"{path}:{line_number}: id must be a nonempty string"
                )
            if row_id in seen:
                raise DatasetFormatError(f"{path}:{line_number}: duplicate id {row_id!r}")
            if task not in TASKS:
                raise DatasetFormatError(
                    f"{path}:{line_number}: task must be one of {', '.join(TASKS)}"
                )
            seen.add(row_id)
            rows.append(
                QualityExample(
                    id=row_id,
                    task=task,
                    prompt=row.get("prompt") if isinstance(row.get("prompt"), str) else None,
                    choices=(
                        list(row["choices"])
                        if isinstance(row.get("choices"), list)
                        else None
                    ),
                    answer_index=(
                        row.get("answer_index")
                        if isinstance(row.get("answer_index"), int)
                        and not isinstance(row.get("answer_index"), bool)
                        else None
                    ),
                    answer_text=(
                        row.get("answer_text")
                        if isinstance(row.get("answer_text"), str)
                        else None
                    ),
                    source=(dict(row["source"]) if isinstance(row.get("source"), dict) else {}),
                    input_error=_row_error(row, task),
                )
            )
    if not rows:
        raise DatasetFormatError(f"no examples found in {path}")
    return rows


def select_examples(
    examples: TypingSequence[QualityExample],
    requested: dict[str, int],
    seed: int,
    *,
    allow_fewer: bool = False,
) -> dict[str, list[QualityExample]]:
    """Select stable hash-ordered subsets independent of JSONL line order."""

    selected: dict[str, list[QualityExample]] = {}
    for task in TASKS:
        available = [example for example in examples if example.task == task]
        count = requested[task]
        if count > len(available) and not allow_fewer:
            raise DatasetFormatError(
                f"requested {count} {task} examples, but {len(available)} are available; "
                "use --allow-fewer to accept the smaller denominator"
            )
        ranked = sorted(
            available,
            key=lambda example: hashlib.sha256(
                f"{seed}\0{task}\0{example.id}".encode("utf-8")
            ).digest(),
        )
        selected[task] = ranked[: min(count, len(ranked))]
    return selected


def _encode(tokenizer: Any, text: str) -> list[int]:
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:  # small test doubles may expose only encode(text)
        tokens = tokenizer.encode(text)
    return [int(token) for token in tokens]


def make_candidate(
    tokenizer: Any, example: QualityExample, choice_index: int
) -> Candidate:
    """Tokenize one exact continuation with an unscored separator if needed."""

    assert example.prompt is not None and example.choices is not None
    choice = example.choices[choice_index]
    # Dataset choices are preserved verbatim.  A separating ASCII space is part
    # of the conditioning prefix only when neither side already has whitespace.
    prefix = example.prompt
    if not prefix[-1].isspace() and not choice[0].isspace():
        prefix += " "
    prefix_ids = _encode(tokenizer, prefix)
    full_ids = _encode(tokenizer, prefix + choice)
    if not prefix_ids:
        raise ValueError("conditioning prefix tokenized to zero tokens")
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError(
            "tokenizer boundary changed prompt tokens; provide an explicit "
            "whitespace separator in the committed prompt/choice"
        )
    targets = full_ids[len(prefix_ids) :]
    if not targets:
        raise ValueError("choice tokenized to zero continuation tokens")
    # Token at position i predicts i+1, so the final target is not an input.
    return Candidate(
        example_id=example.id,
        choice_index=choice_index,
        input_token_ids=full_ids[:-1],
        target_token_ids=targets,
    )


def _candidate_bundles(
    tokenizer: Any,
    examples: TypingSequence[QualityExample],
    max_model_len: int,
) -> tuple[list[list[Candidate]], dict[str, str]]:
    bundles: list[list[Candidate]] = []
    errors: dict[str, str] = {}
    for example in examples:
        if example.input_error:
            errors[example.id] = example.input_error
            continue
        assert example.choices is not None
        try:
            candidates = [
                make_candidate(tokenizer, example, index)
                for index in range(len(example.choices))
            ]
            longest = max(
                len(candidate.input_token_ids) + 1 for candidate in candidates
            )
            if longest > max_model_len:
                raise ValueError(
                    f"prompt + choice needs {longest} tokens, max_model_len is "
                    f"{max_model_len}"
                )
        except (AssertionError, ValueError) as error:
            errors[example.id] = str(error)
            continue
        bundles.append(candidates)
    return bundles, errors


@torch.inference_mode()
def _score_candidate_batch(
    llm: Any,
    candidates: TypingSequence[Candidate],
    logit_chunk_size: int,
    max_prefill_tokens: int | None = None,
) -> dict[tuple[str, int], dict[str, float | int]]:
    """Score continuations with chunked paged prefill and LM projection.

    iLLM normally projects only each prompt's final hidden state.  Quality
    scoring needs all positions that predict continuation tokens, so this
    function applies the already-loaded LM head to only those selected hidden
    states. Long candidates use several prefill calls and the same temporary
    block table, exactly as chunked serving does. It never allocates logits for
    prompt positions that are not scored.
    """

    from illm.engine.sequence import Sequence
    from illm.utils.context import use_context

    runner = llm.model_runner
    model = runner.model
    if not hasattr(model, "model") or not hasattr(model, "lm_head"):
        raise RuntimeError("quality likelihood scoring requires a Qwen causal LM body/head")

    seqs = [Sequence(candidate.input_token_ids) for candidate in candidates]
    candidate_by_sequence_id = {
        id(seq): candidate for seq, candidate in zip(seqs, candidates)
    }
    # This evaluator calls the model body directly instead of entering the
    # scheduler. Give each candidate disjoint temporary physical pages. The
    # pages may be reused by the next scoring batch because this function is
    # synchronous and no serving requests are active in the quality process.
    block_size = runner.block_size
    next_block = 0
    for seq in seqs:
        num_blocks = (len(seq) + block_size - 1) // block_size
        seq.block_table = list(range(next_block, next_block + num_blocks))
        next_block += num_blocks
    num_kv_blocks = runner.config.num_kv_blocks
    if num_kv_blocks is None or next_block > num_kv_blocks:
        raise RuntimeError(
            f"candidate batch needs {next_block} KV blocks, but only "
            f"{num_kv_blocks} are available"
        )
    targets: list[int] = []
    owners: list[tuple[str, int]] = []
    selected_hidden_parts: list[torch.Tensor] = []
    if max_prefill_tokens is None:
        max_prefill_tokens = sum(len(seq) for seq in seqs)
    if max_prefill_tokens <= 0:
        raise ValueError("max_prefill_tokens must be positive")

    while any(seq.num_computed_tokens < len(seq) for seq in seqs):
        active: list[Sequence] = []
        query_lengths: list[int] = []
        remaining_budget = max_prefill_tokens
        for seq in seqs:
            remaining = len(seq) - seq.num_computed_tokens
            if remaining <= 0:
                continue
            query_length = min(remaining, remaining_budget)
            active.append(seq)
            query_lengths.append(query_length)
            remaining_budget -= query_length
            if remaining_budget == 0:
                break

        input_ids, positions, context = runner.prepare_prefill(
            active, tuple(query_lengths)
        )
        selected_positions: list[int] = []
        packed_offset = 0
        for seq, query_length in zip(active, query_lengths):
            candidate = candidate_by_sequence_id[id(seq)]
            chunk_start = seq.num_computed_tokens
            chunk_end = chunk_start + query_length
            continuation_length = len(candidate.target_token_ids)
            first_scored_position = (
                len(candidate.input_token_ids) - continuation_length
            )
            scored_end = first_scored_position + continuation_length
            overlap_start = max(chunk_start, first_scored_position)
            overlap_end = min(chunk_end, scored_end)
            for local_position in range(overlap_start, overlap_end):
                selected_positions.append(
                    packed_offset + local_position - chunk_start
                )
                target_index = local_position - first_scored_position
                targets.append(candidate.target_token_ids[target_index])
                owners.append((candidate.example_id, candidate.choice_index))
            packed_offset += query_length

        with use_context(context):
            hidden_states = model.model(input_ids, positions)
        if selected_positions:
            position_tensor = torch.tensor(
                selected_positions,
                dtype=torch.int64,
                device=hidden_states.device,
            )
            selected_hidden_parts.append(
                hidden_states.index_select(0, position_tensor)
            )
        for seq, query_length in zip(active, query_lengths):
            seq.num_computed_tokens += query_length

    if not selected_hidden_parts:
        raise RuntimeError("candidate batch produced no continuation positions")
    selected_hidden = torch.cat(selected_hidden_parts, dim=0)
    token_logprobs: list[float] = []
    target_tensor = torch.tensor(
        targets, dtype=torch.int64, device=selected_hidden.device
    )
    weight = model.lm_head.weight
    for start in range(0, len(targets), logit_chunk_size):
        stop = min(start + logit_chunk_size, len(targets))
        logits = F.linear(selected_hidden[start:stop], weight).float()
        values = logits.log_softmax(dim=-1).gather(
            1, target_tensor[start:stop, None]
        )
        token_logprobs.extend(values.squeeze(1).cpu().tolist())
        del logits, values

    totals: dict[tuple[str, int], float] = defaultdict(float)
    counts: Counter[tuple[str, int]] = Counter()
    for owner, value in zip(owners, token_logprobs):
        totals[owner] += value
        counts[owner] += 1
    return {
        owner: {
            "sum_loglikelihood": totals[owner],
            "mean_loglikelihood": totals[owner] / counts[owner],
            "tokens": counts[owner],
        }
        for owner in totals
    }


def _batch_bundles(
    bundles: TypingSequence[TypingSequence[Candidate]],
    max_prefill_tokens: int,
    max_num_seqs: int,
) -> Iterable[list[Candidate]]:
    batch: list[Candidate] = []
    tokens = 0
    for bundle in bundles:
        bundle_tokens = sum(len(candidate.input_token_ids) for candidate in bundle)
        if bundle_tokens <= max_prefill_tokens and len(bundle) <= max_num_seqs:
            if batch and (
                tokens + bundle_tokens > max_prefill_tokens
                or len(batch) + len(bundle) > max_num_seqs
            ):
                yield batch
                batch, tokens = [], 0
            batch.extend(bundle)
            tokens += bundle_tokens
            continue

        # Very long MMLU few-shot prompts can make four duplicated choices
        # exceed the packed-token budget even though every candidate is legal.
        # Preserve exact likelihood scoring by splitting only that oversized
        # example across prefill calls and joining its four scores afterward.
        if batch:
            yield batch
            batch, tokens = [], 0
        for candidate in bundle:
            candidate_tokens = len(candidate.input_token_ids)
            if batch and (
                tokens + candidate_tokens > max_prefill_tokens
                or len(batch) >= max_num_seqs
            ):
                yield batch
                batch, tokens = [], 0
            batch.append(candidate)
            tokens += candidate_tokens
    if batch:
        yield batch


def score_mc_task(
    llm: Any,
    examples: TypingSequence[QualityExample],
    *,
    deadline: float,
    max_model_len: int,
    max_prefill_tokens: int,
    max_num_seqs: int,
    logit_chunk_size: int,
) -> list[dict[str, Any]]:
    if not examples:
        return []
    task = examples[0].task
    if task not in MC_TASKS or any(example.task != task for example in examples):
        raise ValueError("score_mc_task requires examples from one MC task")
    bundles, invalid = _candidate_bundles(llm.tokenizer, examples, max_model_len)
    by_id = {example.id: example for example in examples}
    scores: dict[tuple[str, int], dict[str, float | int]] = {}
    errors: dict[str, str] = dict(invalid)
    skipped: set[str] = set()
    batches = list(_batch_bundles(bundles, max_prefill_tokens, max_num_seqs))
    for batch_number, batch in enumerate(batches):
        if perf_counter() >= deadline:
            skipped.update(candidate.example_id for candidate in batch)
            for remaining in batches[batch_number + 1 :]:
                skipped.update(candidate.example_id for candidate in remaining)
            break
        try:
            scores.update(
                _score_candidate_batch(
                    llm,
                    batch,
                    logit_chunk_size,
                    max_prefill_tokens,
                )
            )
        except Exception as error:  # preserve the denominator and diagnostic
            message = f"likelihood scoring failed: {type(error).__name__}: {error}"
            for candidate in batch:
                errors[candidate.example_id] = message

    results: list[dict[str, Any]] = []
    normalized = task == "hellaswag"
    method = (
        "length_normalized_continuation_loglikelihood"
        if normalized
        else "continuation_loglikelihood"
    )
    for example in examples:
        base = {
            "id": example.id,
            "task": task,
            "source": example.source,
            "method": method,
        }
        if example.id in errors:
            status = "invalid" if example.id in invalid else "error"
            results.append({**base, "status": status, "error": errors[example.id]})
            continue
        if example.id in skipped:
            results.append({**base, "status": "skipped_budget"})
            continue
        assert example.choices is not None and example.answer_index is not None
        choice_scores = [scores.get((example.id, index)) for index in range(len(example.choices))]
        if any(score is None for score in choice_scores):
            results.append(
                {**base, "status": "error", "error": "one or more choice scores are missing"}
            )
            continue
        complete_scores = [score for score in choice_scores if score is not None]
        sums = [float(score["sum_loglikelihood"]) for score in complete_scores]
        means = [float(score["mean_loglikelihood"]) for score in complete_scores]
        counts = [int(score["tokens"]) for score in complete_scores]
        selection = means if normalized else sums
        predicted = max(range(len(selection)), key=selection.__getitem__)
        results.append(
            {
                **base,
                "status": "evaluated",
                "answer_index": example.answer_index,
                "predicted_index": predicted,
                "correct": predicted == example.answer_index,
                "choice_sum_loglikelihoods": sums,
                "choice_mean_loglikelihoods": means,
                "choice_token_counts": counts,
            }
        )
    return results


_NUMBER_RE = re.compile(
    r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.\d+)?"
    r"(?:[eE][-+]?\d+)?(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?"
)
_HASH_ANSWER_RE = re.compile(r"####[ \t]*([^\n\r]+)")
_COMPLETE_HASH_ANSWER_RE = re.compile(r"####[ \t]*([^\n\r]+)(?:\r?\n)")
_BOXED_RE = re.compile(r"\\boxed\s*\{([^{}]+)\}")


def normalize_numeric_answer(value: str | None) -> str | None:
    """Canonicalize a GSM8K numeric answer for exact comparison."""

    if value is None:
        return None
    match = _NUMBER_RE.search(value.replace("$", ""))
    if match is None:
        return None
    number = match.group(0).replace(",", "").replace(" ", "")
    try:
        if "/" in number:
            numerator, denominator = number.split("/", 1)
            decimal = Decimal(numerator) / Decimal(denominator)
        else:
            decimal = Decimal(number)
    except (InvalidOperation, ZeroDivisionError):
        return None
    if not decimal.is_finite():
        return None
    if decimal == 0:
        return "0"
    rendered = format(decimal.normalize(), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract first ####, boxed, final-answer, or last numeric answer in order."""

    for hashed in _HASH_ANSWER_RE.findall(text):
        answer = normalize_numeric_answer(hashed)
        if answer is not None:
            return answer
    boxed = _BOXED_RE.findall(text)
    if boxed:
        answer = normalize_numeric_answer(boxed[-1])
        if answer is not None:
            return answer
    final_lines = re.findall(
        r"(?i)(?:final\s+answer|answer\s+is)\s*[:=]?\s*([^\n\r]+)", text
    )
    if final_lines:
        answer = normalize_numeric_answer(final_lines[-1])
        if answer is not None:
            return answer
    numbers = _NUMBER_RE.findall(text.replace("$", ""))
    return normalize_numeric_answer(numbers[-1]) if numbers else None


def _gsm_prompt_tokens(tokenizer: Any, prompt: str, use_chat_template: bool) -> list[int]:
    if not use_chat_template:
        # The data builder has already rendered the instruction, fixed few-shot
        # demonstrations, test question, and final ``Answer:`` prefix.  The
        # default protocol must score those committed bytes exactly once.
        return _encode(tokenizer, prompt)
    instruction = (
        "Solve the grade-school math problem with concise reasoning. End with "
        "the final numeric answer after '####'."
    )
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": prompt},
    ]
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        tokens = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        tokens = tokenizer.apply_chat_template(messages, **kwargs)
    return [int(token) for token in tokens]


def score_gsm8k(
    llm: Any,
    examples: TypingSequence[QualityExample],
    *,
    deadline: float,
    max_model_len: int,
    max_new_tokens: int,
    use_chat_template: bool,
) -> list[dict[str, Any]]:
    """Greedily generate GSM8K answers while enforcing the wall deadline."""

    from illm.sampling_params import SamplingParams

    results: dict[str, dict[str, Any]] = {}
    pending: dict[int, tuple[QualityExample, list[int]]] = {}
    params = SamplingParams(temperature=0, max_tokens=max_new_tokens)
    for example in examples:
        base = {
            "id": example.id,
            "task": "gsm8k",
            "source": example.source,
            "method": "greedy_generation_numeric_exact_match",
        }
        if example.input_error:
            results[example.id] = {
                **base,
                "status": "invalid",
                "error": example.input_error,
            }
            continue
        if perf_counter() >= deadline:
            results[example.id] = {**base, "status": "skipped_budget"}
            continue
        assert example.prompt is not None
        try:
            prompt_tokens = _gsm_prompt_tokens(
                llm.tokenizer, example.prompt, use_chat_template
            )
        except Exception as error:
            results[example.id] = {
                **base,
                "status": "invalid",
                "error": f"prompt formatting failed: {type(error).__name__}: {error}",
            }
            continue
        if not prompt_tokens or len(prompt_tokens) + max_new_tokens > max_model_len:
            results[example.id] = {
                **base,
                "status": "invalid",
                "error": (
                    f"prompt ({len(prompt_tokens)}) + max_new_tokens "
                    f"({max_new_tokens}) exceeds max_model_len ({max_model_len})"
                ),
            }
            continue
        try:
            request_id = llm.add_request(prompt_tokens, params)
        except Exception as error:
            results[example.id] = {
                **base,
                "status": "error",
                "error": f"request admission failed: {type(error).__name__}: {error}",
            }
            continue
        pending[request_id] = (example, [])

    try:
        while pending and perf_counter() < deadline:
            outputs, _ = llm.step()
            for output in outputs:
                item = pending.get(output.seq_id)
                if item is None:
                    continue
                example, generated = item
                generated.extend(output.new_token_ids)
                try:
                    text = llm.tokenizer.decode(
                        generated, skip_special_tokens=True
                    )
                except TypeError:
                    text = llm.tokenizer.decode(generated)
                completed_answers = [
                    normalize_numeric_answer(value)
                    for value in _COMPLETE_HASH_ANSWER_RE.findall(text)
                ]
                completed_answers = [
                    value for value in completed_answers if value is not None
                ]
                if not output.finished and not completed_answers:
                    continue
                predicted = (
                    completed_answers[0]
                    if completed_answers
                    else extract_gsm8k_answer(text)
                )
                reference = normalize_numeric_answer(example.answer_text)
                base = {
                    "id": example.id,
                    "task": "gsm8k",
                    "source": example.source,
                    "method": "greedy_generation_numeric_exact_match",
                }
                if not output.finished:
                    llm.abort_seq(output.seq_id)
                if reference is None:
                    results[example.id] = {
                        **base,
                        "status": "invalid",
                        "error": "reference answer is not numeric",
                    }
                else:
                    results[example.id] = {
                        **base,
                        "status": "evaluated",
                        "reference_answer": reference,
                        "predicted_answer": predicted,
                        "correct": predicted == reference,
                        "completion": text,
                        "completion_tokens": len(generated),
                        "finish_reason": (
                            output.finish_reason
                            if output.finished
                            else "answer_delimiter"
                        ),
                    }
                pending.pop(output.seq_id)
    except Exception as error:
        message = f"generation failed: {type(error).__name__}: {error}"
        for request_id, (example, _) in list(pending.items()):
            llm.abort_seq(request_id)
            results[example.id] = {
                "id": example.id,
                "task": "gsm8k",
                "source": example.source,
                "method": "greedy_generation_numeric_exact_match",
                "status": "error",
                "error": message,
            }
            pending.pop(request_id)

    for request_id, (example, _) in list(pending.items()):
        llm.abort_seq(request_id)
        results[example.id] = {
            "id": example.id,
            "task": "gsm8k",
            "source": example.source,
            "method": "greedy_generation_numeric_exact_match",
            "status": "skipped_budget",
        }
    return [results[example.id] for example in examples]


def summarize_results(rows: TypingSequence[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["status"] for row in rows)
    total = len(rows)
    evaluated = counts["evaluated"]
    correct = sum(bool(row.get("correct")) for row in rows)
    full_accuracy = correct / total if total else None
    evaluated_accuracy = correct / evaluated if evaluated else None
    return {
        "selected": total,
        "evaluated": evaluated,
        "correct": correct,
        "incorrect": evaluated - correct,
        "invalid": counts["invalid"],
        "skipped_budget": counts["skipped_budget"],
        "error": counts["error"],
        # The primary metric intentionally uses every selected row as its
        # denominator. Invalid/error/timeout rows cannot inflate accuracy.
        "accuracy": full_accuracy,
        "accuracy_wilson_95": wilson_interval(correct, total),
        "evaluated_accuracy": evaluated_accuracy,
        "coverage": evaluated / total if total else None,
    }


def _extract_revision(model_path: Path, explicit_revision: str | None) -> str | None:
    if explicit_revision:
        return explicit_revision
    for part in reversed(model_path.parts):
        if re.fullmatch(r"[0-9a-fA-F]{40,64}", part):
            return part.lower()
    config_path = model_path / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            revision = config.get("_commit_hash")
            if isinstance(revision, str) and revision:
                return revision
        except (OSError, json.JSONDecodeError):
            pass
    return None


def model_metadata(model: str, explicit_revision: str | None) -> dict[str, Any]:
    path = Path(model).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(
            "--model must be a local directory; quality_eval never downloads weights"
        )
    metadata_files: dict[str, str] = {}
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ):
        candidate = path / name
        if candidate.is_file():
            metadata_files[name] = sha256_file(candidate)
    weight_files = sorted(
        (file.name, file.stat().st_size)
        for file in path.glob("*.safetensors")
        if file.is_file()
    )
    fingerprint_input = {
        "metadata_sha256": metadata_files,
        "weight_files": weight_files,
    }
    return {
        "path": str(path),
        "revision": _extract_revision(path, explicit_revision),
        "metadata_sha256": metadata_files,
        # This verifies configs/index plus every weight filename/size without
        # rereading a ~30 GiB checkpoint before every bounded quality run.
        "artifact_manifest_sha256": _canonical_hash(fingerprint_input),
        "artifact_manifest_scope": "metadata contents and weight filenames/sizes",
        "weight_file_count": len(weight_files),
        "weight_bytes": sum(size for _, size in weight_files),
    }


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _source_manifest(examples: TypingSequence[QualityExample]) -> list[dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    for example in examples:
        source = {
            name: example.source.get(name)
            for name in ("repository", "revision", "config", "split", "license")
        }
        values[_canonical_hash(source)] = source
    return sorted(
        values.values(),
        key=lambda source: (
            str(source.get("repository")),
            str(source.get("config")),
            str(source.get("split")),
        ),
    )


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    deadline = started + args.max_wall_seconds
    examples = load_quality_data(args.data)
    requested = {
        "mmlu": args.mmlu_samples if "mmlu" in args.tasks else 0,
        "arc_challenge": args.arc_samples if "arc_challenge" in args.tasks else 0,
        "hellaswag": args.hellaswag_samples if "hellaswag" in args.tasks else 0,
        "gsm8k": args.gsm8k_samples if "gsm8k" in args.tasks else 0,
    }
    selected = select_examples(
        examples, requested, args.seed, allow_fewer=args.allow_fewer
    )
    flattened = [example for task in TASKS for example in selected[task]]
    metadata = model_metadata(args.model, args.model_revision)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for quality evaluation")
    from illm import LLM
    from illm.config import parse_engine_options

    llm = None
    results: list[dict[str, Any]] = []
    task_runtime: dict[str, float] = {}
    try:
        llm = LLM(
            metadata["path"],
            max_model_len=args.max_model_len,
            max_num_batched_tokens=args.max_prefill_tokens,
            max_num_seqs=args.max_num_seqs,
            batching_policy="fcfs",
            decode_iterations=1,
            **parse_engine_options(args.engine_option),
        )
        for task in MC_TASKS:
            task_started = perf_counter()
            results.extend(
                score_mc_task(
                    llm,
                    selected[task],
                    deadline=deadline,
                    max_model_len=args.max_model_len,
                    max_prefill_tokens=args.max_prefill_tokens,
                    max_num_seqs=args.max_num_seqs,
                    logit_chunk_size=args.logit_chunk_size,
                )
            )
            task_runtime[task] = perf_counter() - task_started
        task_started = perf_counter()
        results.extend(
            score_gsm8k(
                llm,
                selected["gsm8k"],
                deadline=deadline,
                max_model_len=args.max_model_len,
                max_new_tokens=args.gsm_max_new_tokens,
                use_chat_template=args.gsm_chat_template,
            )
        )
        task_runtime["gsm8k"] = perf_counter() - task_started
    finally:
        if llm is not None:
            llm.exit()

    finished_at = datetime.now(timezone.utc)
    per_task: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        task_rows = [row for row in results if row["task"] == task]
        per_task[task] = {
            **summarize_results(task_rows),
            "runtime_seconds": task_runtime.get(task, 0.0),
        }
    overall = summarize_results(results)
    elapsed = perf_counter() - started
    complete = (
        len(results) == len(flattened)
        and all(row["status"] == "evaluated" for row in results)
        and elapsed <= args.max_wall_seconds
    )
    report = {
        "schema_version": 1,
        "suite": "bounded_quality_sanity",
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "runtime_seconds": elapsed,
        "max_wall_seconds": args.max_wall_seconds,
        "within_wall_budget": elapsed <= args.max_wall_seconds,
        "complete": complete,
        "model": metadata,
        "data": {
            "path": str(args.data.resolve()),
            "sha256": sha256_file(args.data),
            "rows": len(examples),
            "selected_rows": len(flattened),
            "selection_seed": args.seed,
            "requested_samples": requested,
            "allow_fewer": args.allow_fewer,
            "sources": _source_manifest(flattened),
        },
        "methods": {
            "mmlu": "summed continuation token log likelihood",
            "arc_challenge": "summed continuation token log likelihood",
            "hellaswag": "mean continuation token log likelihood (length normalized)",
            "gsm8k": (
                "greedy generation with Qwen chat template (thinking disabled), "
                "numeric exact match"
                if args.gsm_chat_template
                else "greedy plain-text generation, numeric exact match"
            ),
            "note": (
                "This bounded mixed-shot sanity suite is not directly comparable "
                "to official leaderboard harnesses."
            ),
        },
        "configuration": {
            "tasks": args.tasks,
            "max_model_len": args.max_model_len,
            "max_prefill_tokens": args.max_prefill_tokens,
            "max_num_seqs": args.max_num_seqs,
            "logit_chunk_size": args.logit_chunk_size,
            "gsm_max_new_tokens": args.gsm_max_new_tokens,
        },
        "environment": {
            "git_commit": _git_commit(),
            "torch": torch.__version__,
            "transformers": _package_version("transformers"),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "summary": {"overall": overall, "tasks": per_task},
        "requests": results,
    }
    return report


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="local checkpoint directory (network model resolution is disabled)",
    )
    parser.add_argument("--model-revision", help="explicit immutable model revision")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=TASKS,
        default=list(TASKS),
        help="tasks to run; sample counts for omitted tasks become zero",
    )
    parser.add_argument("--mmlu-samples", type=_nonnegative_int, default=64)
    parser.add_argument("--arc-samples", type=_nonnegative_int, default=64)
    parser.add_argument("--hellaswag-samples", type=_nonnegative_int, default=64)
    parser.add_argument("--gsm8k-samples", type=_nonnegative_int, default=32)
    parser.add_argument("--seed", type=int, default=498)
    parser.add_argument(
        "--allow-fewer",
        action="store_true",
        help="accept a smaller task denominator when the data file has fewer rows",
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=_positive_float,
        default=1080.0,
        help="hard scheduling deadline, including model startup",
    )
    parser.add_argument("--max-model-len", type=_positive_int, default=4096)
    parser.add_argument("--max-prefill-tokens", type=_positive_int, default=4096)
    parser.add_argument("--max-num-seqs", type=_positive_int, default=64)
    parser.add_argument("--engine-option", action="append", default=[])
    parser.add_argument("--logit-chunk-size", type=_positive_int, default=128)
    parser.add_argument("--gsm-max-new-tokens", type=_positive_int, default=256)
    parser.add_argument(
        "--gsm-chat-template",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "wrap the committed few-shot prompt in the checkpoint chat template; "
            "off preserves the dataset prompt exactly"
        ),
    )
    return parser


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    _require_local_illm()
    args = build_parser().parse_args()
    report = evaluate(args)
    write_report(args.output, report)
    overall = report["summary"]["overall"]
    accuracy = overall["accuracy"]
    rendered_accuracy = "n/a" if accuracy is None else f"{100.0 * accuracy:.2f}%"
    print(
        f"Quality: accuracy={rendered_accuracy}, "
        f"evaluated={overall['evaluated']}/{overall['selected']}, "
        f"runtime={report['runtime_seconds']:.1f}s/"
        f"{report['max_wall_seconds']:.1f}s"
    )
    for task in TASKS:
        summary = report["summary"]["tasks"][task]
        task_accuracy = summary["accuracy"]
        rendered = "n/a" if task_accuracy is None else f"{100.0 * task_accuracy:.2f}%"
        print(
            f"  {task}: {rendered} "
            f"({summary['correct']}/{summary['selected']}), "
            f"coverage={summary['evaluated']}/{summary['selected']}"
        )
    print(f"Report: {args.output}")
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
