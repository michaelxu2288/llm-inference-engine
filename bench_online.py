"""Replay timestamped request traces against an OpenAI-compatible server.

The Azure 2023 trace supplies arrival times and token counts but withholds text.
For Azure replay, a separate prompt-dataset JSONL supplies real text. The client
tokenizes those prompts, deterministically combines their token sequences, and
sends exactly the number of prompt tokens recorded by Azure. A normalized JSONL
trace may instead carry its own text.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterable, Protocol


AZURE_TRACE_URL = (
    "https://raw.githubusercontent.com/Azure/AzurePublicDataset/"
    "790921015d50dd6aae7f7e47f39ba0e235ad6b08/data/"
    "AzureLLMInferenceTrace_conv.csv"
)
DEFAULT_PROMPT_DATASET = (
    Path(__file__).resolve().parent / "traces" / "benchmark_prompts.jsonl"
)


class BenchmarkError(RuntimeError):
    """A trace, server, or response violates the benchmark contract."""


@dataclass
class TraceRequest:
    request_id: str
    timestamp: float
    max_tokens: int
    prompt: str | list[int] | None = None
    messages: list[dict[str, str]] | None = None
    prompt_tokens: int | None = None
    ignore_eos: bool = False
    source: dict[str, Any] = field(default_factory=dict)

    @property
    def endpoint(self) -> str:
        return "chat/completions" if self.messages is not None else "completions"

    def payload(self, model: str, temperature: float) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.ignore_eos:
            payload["ignore_eos"] = True
        if self.messages is not None:
            payload["messages"] = self.messages
        else:
            payload["prompt"] = self.prompt
        return payload


@dataclass(frozen=True)
class TraceWindow:
    start_timestamp: float
    duration_s: float
    trace_start_timestamp: float
    trace_end_timestamp: float
    explicit_duration: bool


@dataclass(frozen=True)
class PromptRecord:
    """One meaningful prompt loaded from the external prompt corpus."""

    prompt_id: str
    prompt: str
    source: dict[str, Any]
    token_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ReplayPattern:
    requests: tuple[TraceRequest, ...]
    offsets_s: tuple[float, ...]
    period_s: float
    source_requests_per_second: float
    time_scale: float


@dataclass(frozen=True)
class ReplayEvent:
    request: TraceRequest
    scheduled_offset_s: float
    phase: str
    cycle_index: int
    replay_index: int

    @property
    def request_id(self) -> str:
        return f"{self.request.request_id}#replay-{self.replay_index}"


@dataclass
class RequestResult:
    request_id: str
    trace_request_id: str
    phase: str
    cycle_index: int
    replay_index: int
    source_timestamp: float
    scheduled_offset_s: float
    dispatch_offset_s: float
    dispatch_lag_ms: float
    scheduler_lag_ms: float
    semaphore_wait_ms: float
    max_tokens: int
    prompt_tokens: int | None
    ignore_eos: bool = False
    prompt_token_source: str | None = None
    source: dict[str, Any] = field(default_factory=dict)
    success: bool = False
    status_code: int | None = None
    error_type: str | None = None
    error: str | None = None
    completion_offset_s: float | None = None
    e2e_ms: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    finish_reason: str | None = None
    output_chars: int = 0
    content_chunks: int = 0
    completion_tokens: int | None = None
    completion_token_source: str | None = None
    done_received: bool = False
    output_text: str = ""

    def public_dict(self, save_text: bool) -> dict[str, Any]:
        data = asdict(self)
        if not save_text:
            data.pop("output_text")
        return data


class _UnboundedSemaphore:
    """Stand-in for asyncio.Semaphore when no concurrency cap is configured.

    replay_trace acquires and releases explicitly, so an unlimited run needs an
    object with the same two methods rather than a null context manager.
    """

    async def acquire(self) -> bool:
        return True

    def release(self) -> None:
        pass


class _Semaphore(Protocol):
    async def acquire(self) -> bool: ...

    def release(self) -> None: ...


class InFlightCounter:
    def __init__(self):
        self.current = 0
        self.peak = 0

    def enter(self):
        self.current += 1
        self.peak = max(self.peak, self.current)

    def leave(self):
        self.current -= 1


def parse_timestamp(value: Any) -> float:
    """Parse epoch seconds or an ISO-8601 timestamp into epoch seconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            timestamp = float(value)
        except OverflowError as exc:
            raise ValueError(f"timestamp is outside the supported range: {value!r}") from exc
    elif isinstance(value, str):
        text = value.strip()
        try:
            timestamp = float(text)
        except ValueError:
            # Azure uses seven fractional digits; datetime accepts six.
            match = re.match(r"^(.*\.)(\d{7,})(Z|[+-]\d\d:\d\d)?$", text)
            if match:
                text = f"{match.group(1)}{match.group(2)[:6]}{match.group(3) or ''}"
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            timestamp = parsed.timestamp()
    else:
        raise ValueError(f"unsupported timestamp value: {value!r}")
    if not math.isfinite(timestamp):
        raise ValueError(f"timestamp must be finite: {value!r}")
    return timestamp


def load_prompt_dataset(path: Path) -> list[PromptRecord]:
    """Load the real-text corpus used to materialize Azure prompt lengths."""
    records: list[PromptRecord] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BenchmarkError(f"{location}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise BenchmarkError(f"{location}: each line must be a JSON object")
            prompt = raw.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise BenchmarkError(f"{location}: prompt must be a nonempty string")
            prompt_id = str(raw.get("id", raw.get("request_id", f"prompt-{line_number}")))
            if prompt_id in seen_ids:
                raise BenchmarkError(f"{location}: duplicate prompt id {prompt_id!r}")
            seen_ids.add(prompt_id)
            source = raw.get("source", {})
            if not isinstance(source, dict):
                source = {"value": source}
            records.append(PromptRecord(prompt_id, prompt, source))
    if not records:
        raise BenchmarkError(f"prompt dataset contains no prompts: {path}")
    return records


def _prompt_order(records: list[PromptRecord], prompt_seed: int) -> list[PromptRecord]:
    """Return a stable, cross-process permutation without global RNG state."""
    return sorted(
        records,
        key=lambda record: hashlib.sha256(
            f"{prompt_seed}\0{record.prompt_id}".encode("utf-8")
        ).digest(),
    )


def _select_trace_window(
    records: list[Any],
    timestamp_of,
    trace_start_timestamp: float,
    trace_end_timestamp: float,
    start_s: float,
    duration_s: float | None,
    label: str,
) -> tuple[list[Any], TraceWindow]:
    """Select a half-open source-clock interval and retain its idle edges."""
    window_start = trace_start_timestamp + start_s
    if not math.isfinite(window_start):
        raise BenchmarkError("trace-start is outside the supported timestamp range")
    explicit_duration = duration_s is not None
    if duration_s is not None:
        window_end = window_start + duration_s
        if not math.isfinite(window_end):
            raise BenchmarkError("the selected trace interval end is outside the supported range")
        selected = [record for record in records if window_start <= timestamp_of(record) < window_end]
        effective_duration = duration_s
    else:
        selected = [record for record in records if timestamp_of(record) >= window_start]
        if selected:
            first = timestamp_of(selected[0])
            last = timestamp_of(selected[-1])
            mean_gap = (last - first) / (len(selected) - 1) if len(selected) > 1 else 0.0
            if mean_gap <= 0:
                mean_gap = 1.0
            effective_duration = last - window_start + mean_gap
            if not math.isfinite(effective_duration):
                raise BenchmarkError("the inferred trace interval duration is not finite")
        else:
            effective_duration = 0.0
    if not selected:
        raise BenchmarkError(f"the selected {label} trace interval contains no eligible requests")
    return selected, TraceWindow(
        start_timestamp=window_start,
        duration_s=effective_duration,
        trace_start_timestamp=trace_start_timestamp,
        trace_end_timestamp=trace_end_timestamp,
        explicit_duration=explicit_duration,
    )


def load_azure_trace(
    path: Path,
    max_model_len: int,
    trace_start_s: float,
    trace_duration_s: float | None,
) -> tuple[list[TraceRequest], Counter, TraceWindow]:
    """Load Azure timing and exact token lengths; prompt IDs are attached later."""
    candidates: list[tuple[int, float, int, int]] = []
    timestamps: list[float] = []
    skipped: Counter = Counter()
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"TIMESTAMP", "ContextTokens", "GeneratedTokens"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise BenchmarkError(
                f"{path} must contain CSV columns {sorted(required)}; got {reader.fieldnames}"
            )
        for row_number, row in enumerate(reader, start=2):
            try:
                timestamp = parse_timestamp(row["TIMESTAMP"])
                context_tokens = int(row["ContextTokens"])
                generated_tokens = int(row["GeneratedTokens"])
            except (TypeError, ValueError) as exc:
                raise BenchmarkError(f"invalid Azure trace row {row_number}: {exc}") from exc
            timestamps.append(timestamp)
            if context_tokens < 1 or generated_tokens < 1:
                skipped["nonpositive_token_count"] += 1
                continue
            candidates.append((row_number, timestamp, context_tokens, generated_tokens))

    if not timestamps:
        raise BenchmarkError("the Azure trace contains no requests")
    candidates.sort(key=lambda row: row[1])
    selected, window = _select_trace_window(
        candidates,
        lambda row: row[1],
        min(timestamps),
        max(timestamps),
        trace_start_s,
        trace_duration_s,
        "Azure",
    )

    requests = []
    for row_number, timestamp, context_tokens, generated_tokens in selected:
        if context_tokens + generated_tokens > max_model_len:
            skipped["exceeds_max_model_len"] += 1
            continue
        requests.append(TraceRequest(
            request_id=f"azure-{row_number}",
            timestamp=timestamp,
            max_tokens=generated_tokens,
            ignore_eos=True,
            source={
                "format": "azure-conversation-2023",
                "csv_row": row_number,
                "azure_context_tokens": context_tokens,
                "azure_generated_tokens": generated_tokens,
            },
        ))
    if not requests:
        raise BenchmarkError(
            "the selected Azure trace interval has no requests that fit max-model-len"
        )
    return requests, skipped, window


def _validate_messages(value: Any, location: str) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise BenchmarkError(f"{location}: messages must be a nonempty list")
    messages = []
    for index, message in enumerate(value):
        if not isinstance(message, dict):
            raise BenchmarkError(f"{location}: messages[{index}] must be an object")
        role, content = message.get("role"), message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise BenchmarkError(f"{location}: every message needs string role and content")
        messages.append({"role": role, "content": content})
    return messages


def _json_integer(value: Any, field_name: str, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BenchmarkError(f"{location}: {field_name} must be an integer")
    return value


def load_jsonl_trace(
    path: Path,
    trace_start_s: float,
    trace_duration_s: float | None,
    default_max_tokens: int,
    max_model_len: int,
    fixed_output_tokens: int | None = None,
) -> tuple[list[TraceRequest], Counter, TraceWindow]:
    """Load prompt-bearing JSONL in the documented normalized schema."""
    records: list[tuple[int, TraceRequest]] = []
    skipped: Counter = Counter()
    seen_ids: set[str] = set()
    timestamps: list[float] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                raw = json.loads(line)
                timestamp = parse_timestamp(raw["timestamp"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise BenchmarkError(f"{location}: invalid record: {exc}") from exc
            if not isinstance(raw, dict):
                raise BenchmarkError(f"{location}: each line must be a JSON object")
            timestamps.append(timestamp)

            request_id = str(raw.get("request_id", f"jsonl-{line_number}"))
            if request_id in seen_ids:
                raise BenchmarkError(f"{location}: duplicate request_id {request_id!r}")
            seen_ids.add(request_id)

            prompt = raw.get("prompt")
            messages = raw.get("messages")
            if (prompt is None) == (messages is None):
                raise BenchmarkError(f"{location}: provide exactly one of prompt or messages")
            if prompt is not None:
                valid_text = isinstance(prompt, str) and bool(prompt)
                valid_token_ids = (
                    isinstance(prompt, list)
                    and bool(prompt)
                    and all(
                        isinstance(token_id, int)
                        and not isinstance(token_id, bool)
                        and token_id >= 0
                        for token_id in prompt
                    )
                )
                if not (valid_text or valid_token_ids):
                    raise BenchmarkError(
                        f"{location}: prompt must be nonempty text or a nonempty "
                        "list of nonnegative token IDs"
                    )
            if messages is not None:
                messages = _validate_messages(messages, location)

            max_tokens = _json_integer(
                raw.get("max_tokens", default_max_tokens), "max_tokens", location,
            )
            ignore_eos = raw.get("ignore_eos", False)
            if not isinstance(ignore_eos, bool):
                raise BenchmarkError(f"{location}: ignore_eos must be a boolean")
            prompt_tokens = raw.get("prompt_tokens")
            if prompt_tokens is not None:
                prompt_tokens = _json_integer(prompt_tokens, "prompt_tokens", location)
            if isinstance(prompt, list):
                if prompt_tokens is not None and prompt_tokens != len(prompt):
                    raise BenchmarkError(
                        f"{location}: prompt_tokens does not match the token-ID "
                        "prompt length"
                    )
                prompt_tokens = len(prompt)
            if max_tokens < 1:
                raise BenchmarkError(f"{location}: max_tokens must be >= 1")
            if fixed_output_tokens is not None:
                max_tokens = fixed_output_tokens
            if prompt_tokens is not None:
                if prompt_tokens < 1:
                    raise BenchmarkError(f"{location}: prompt_tokens must be >= 1")
                if prompt_tokens + max_tokens > max_model_len:
                    skipped["exceeds_max_model_len"] += 1
                    continue

            source = raw.get("source", {})
            if not isinstance(source, dict):
                source = {"value": source}
            records.append((line_number, TraceRequest(
                request_id=request_id,
                timestamp=timestamp,
                prompt=prompt,
                messages=messages,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                ignore_eos=ignore_eos or fixed_output_tokens is not None,
                source=source,
            )))

    if not timestamps:
        raise BenchmarkError("the JSONL trace contains no requests")
    records.sort(key=lambda item: (item[1].timestamp, item[0]))
    selected, window = _select_trace_window(
        records,
        lambda item: item[1].timestamp,
        min(timestamps),
        max(timestamps),
        trace_start_s,
        trace_duration_s,
        "JSONL",
    )
    return [record for _, record in selected], skipped, window


def make_replay_pattern(
    requests: list[TraceRequest], window: TraceWindow, request_rate: float,
) -> ReplayPattern:
    """Uniformly scale a source interval into an exact periodic offered rate."""
    if not requests:
        raise BenchmarkError("cannot build a replay pattern from an empty request list")
    if request_rate <= 0 or not math.isfinite(request_rate):
        raise BenchmarkError("request-rate must be finite and greater than zero")
    if window.duration_s <= 0 or not math.isfinite(window.duration_s):
        raise BenchmarkError("the selected trace interval must have positive duration")

    source_rate = len(requests) / window.duration_s
    time_scale = source_rate / request_rate
    period = len(requests) / request_rate
    if (
        period <= 0 or not math.isfinite(period)
        or time_scale <= 0 or not math.isfinite(time_scale)
    ):
        raise BenchmarkError("request-rate and trace duration produce an invalid replay period")
    offsets = tuple(
        (request.timestamp - window.start_timestamp) * time_scale for request in requests
    )
    if any(not math.isfinite(offset) or offset < 0 or offset >= period for offset in offsets):
        raise BenchmarkError("selected requests fall outside the replay pattern interval")
    return ReplayPattern(
        requests=tuple(requests),
        offsets_s=offsets,
        period_s=period,
        source_requests_per_second=source_rate,
        time_scale=time_scale,
    )


def make_replay_events(
    pattern: ReplayPattern,
    warmup_time_s: float,
    measure_time_s: float,
    wind_down_time_s: float,
) -> list[ReplayEvent]:
    """Repeat a pattern across warmup, measurement, and wind-down intervals."""
    if warmup_time_s < 0 or not math.isfinite(warmup_time_s):
        raise BenchmarkError("warmup time must be finite and nonnegative")
    if measure_time_s <= 0 or not math.isfinite(measure_time_s):
        raise BenchmarkError("measurement time must be finite and greater than zero")
    if wind_down_time_s < 0 or not math.isfinite(wind_down_time_s):
        raise BenchmarkError("wind-down time must be finite and nonnegative")
    measure_start = warmup_time_s
    measure_end = measure_start + measure_time_s
    run_end = measure_end + wind_down_time_s
    if not math.isfinite(run_end):
        raise BenchmarkError("benchmark phase durations must have a finite sum")
    events: list[ReplayEvent] = []
    replay_index = 0
    cycle_index = 0
    while cycle_index * pattern.period_s < run_end:
        cycle_start = cycle_index * pattern.period_s
        for request, base_offset in zip(pattern.requests, pattern.offsets_s):
            scheduled_offset = cycle_start + base_offset
            if scheduled_offset >= run_end:
                break
            if scheduled_offset < measure_start:
                phase = "warmup"
            elif scheduled_offset < measure_end:
                phase = "measure"
            else:
                phase = "winddown"
            events.append(ReplayEvent(
                request=request,
                scheduled_offset_s=scheduled_offset,
                phase=phase,
                cycle_index=cycle_index,
                replay_index=replay_index,
            ))
            replay_index += 1
        cycle_index += 1
    if not any(event.phase == "measure" for event in events):
        raise BenchmarkError(
            "no requests are scheduled during measurement; increase --measure-time "
            "or --request-rate"
        )
    return events


def materialize_azure_replays(
    events: list[ReplayEvent],
    tokenizer,
    records: list[PromptRecord],
    prompt_seed: int,
    max_model_len: int,
) -> list[ReplayEvent]:
    """Attach exact-length token-ID prompts made from real corpus prompts.

    The replay index rotates a stable seeded corpus order. When any record fits
    whole in ``ContextTokens``, one such record is preserved at the end of the
    request. Distinct records supply older context on its left; if the last
    filler does not fit whole, only its far-left prefix is removed. A target
    shorter than every corpus record instead uses a clearly labeled prefix of
    one record. Sending token IDs directly makes the local target exact without
    relying on a text decode/retokenize round trip.
    """
    counted = [
        replace(record, token_ids=tuple(tokenizer.encode(record.prompt)))
        for record in records
    ]
    ordered = [
        record for record in _prompt_order(counted, prompt_seed)
        if record.token_ids
    ]
    if not ordered:
        raise BenchmarkError("prompt dataset has no nonempty tokenized prompts")
    total_corpus_tokens = sum(len(record.token_ids or ()) for record in ordered)
    materialized = []
    for event in events:
        request = event.request
        source = dict(request.source)
        target_tokens = request.source.get("azure_context_tokens")
        target_output_tokens = request.source.get("azure_generated_tokens")
        if not isinstance(target_tokens, int) or target_tokens < 1:
            raise BenchmarkError("an Azure replay request is missing its context-token target")
        if not isinstance(target_output_tokens, int) or target_output_tokens < 1:
            raise BenchmarkError("an Azure replay request is missing its generated-token target")
        if request.max_tokens != target_output_tokens or not request.ignore_eos:
            raise BenchmarkError("an Azure replay request lost its exact output-length contract")
        if target_tokens + target_output_tokens > max_model_len:
            raise BenchmarkError(
                f"Azure request needs {target_tokens + target_output_tokens} tokens, "
                f"exceeding max-model-len {max_model_len}"
            )
        if target_tokens > total_corpus_tokens:
            raise BenchmarkError(
                f"distinct prompt corpus records contain only {total_corpus_tokens} tokens; "
                f"cannot materialize an exact {target_tokens}-token Azure prompt"
            )

        start = event.replay_index % len(ordered)
        rotation = ordered[start:] + ordered[:start]
        primary_index = next(
            (
                index for index, record in enumerate(rotation)
                if record.token_ids is not None and len(record.token_ids) <= target_tokens
            ),
            None,
        )
        contributor_used_tokens: list[int]
        contributor_was_truncated: list[bool]
        if primary_index is None:
            # Every real prompt is longer than the Azure target. This is the
            # only case in which the primary prompt itself is truncated.
            primary = rotation[0]
            primary_tokens = primary.token_ids or ()
            prompt_token_ids = list(primary_tokens[:target_tokens])
            contributors = [primary]
            contributor_used_tokens = [target_tokens]
            contributor_was_truncated = [True]
            materialization = "seeded-truncated-real-prompt-prefix"
            complete_primary_prompt = False
            far_left_filler_truncated = False
        else:
            primary = rotation[primary_index]
            primary_tokens = primary.token_ids or ()
            prompt_chunks = [list(primary_tokens)]
            contributors = [primary]
            contributor_used_tokens = [len(primary_tokens)]
            contributor_was_truncated = [False]
            remaining = target_tokens - len(primary_tokens)
            filler_order = rotation[primary_index + 1:] + rotation[:primary_index]
            far_left_filler_truncated = False
            for filler in filler_order:
                if remaining == 0:
                    break
                filler_tokens = filler.token_ids or ()
                used = min(len(filler_tokens), remaining)
                was_truncated = used < len(filler_tokens)
                # The suffix is adjacent to the newer context. Prepending each
                # successive record means only the final, far-left filler can
                # be partial; the primary prompt at the end always stays whole.
                prompt_chunks.insert(0, list(filler_tokens[-used:]))
                contributors.insert(0, filler)
                contributor_used_tokens.insert(0, used)
                contributor_was_truncated.insert(0, was_truncated)
                far_left_filler_truncated = was_truncated
                remaining -= used
            prompt_token_ids = [token for chunk in prompt_chunks for token in chunk]
            materialization = (
                "seeded-complete-real-prompt"
                if len(contributors) == 1
                else "seeded-complete-real-prompt-with-left-context"
            )
            complete_primary_prompt = True
        if len(prompt_token_ids) != target_tokens:
            raise BenchmarkError(
                f"could not materialize exact Azure prompt length {target_tokens} "
                "from distinct corpus records"
            )

        source.update({
            # ``prompt_record_id`` is retained as a compatibility alias for the
            # primary (newest) complete prompt, which is last in the token IDs.
            "prompt_record_id": primary.prompt_id,
            "primary_prompt_record_id": primary.prompt_id,
            "prompt_record_ids": [record.prompt_id for record in contributors],
            "prompt_record_sources": [record.source for record in contributors],
            "prompt_record_used_tokens": contributor_used_tokens,
            "prompt_record_was_truncated": contributor_was_truncated,
            "prompt_seed": prompt_seed,
            "prompt_materialization": materialization,
            "complete_primary_prompt": complete_primary_prompt,
            "primary_prompt_position": "end",
            "far_left_filler_truncated": far_left_filler_truncated,
            "materialized_prompt_tokens": len(prompt_token_ids),
            "prompt_length_error_tokens": 0,
        })
        materialized.append(replace(
            event,
            request=replace(
                request,
                prompt=prompt_token_ids,
                prompt_tokens=len(prompt_token_ids),
                source=source,
            ),
        ))
    return materialized


async def iter_sse_data(lines: AsyncIterable[str]):
    """Yield SSE data payloads, correctly joining multi-line data fields."""
    data_lines: list[str] = []
    async for line in lines:
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)
    if data_lines:
        yield "\n".join(data_lines)


def _error_body(body: bytes) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    return text[:1000] if text else "empty response body"


async def _exchange_response(
    client,
    url: str,
    payload: dict[str, Any],
    is_chat: bool,
    arrival_time: float,
    result: RequestResult,
    output_parts: list[str],
    content_times: list[float],
):
    """Perform and validate one HTTP exchange inside the request deadline."""
    loop = asyncio.get_running_loop()
    finish_seen = False
    is_azure = result.source.get("format") == "azure-conversation-2023"
    azure_prompt_tokens = result.source.get("azure_context_tokens")
    azure_completion_tokens = result.source.get("azure_generated_tokens")
    async with client.stream("POST", url, json=payload) as response:
        result.status_code = response.status_code
        if response.status_code != 200:
            result.error_type = f"http_{response.status_code}"
            result.error = _error_body(await response.aread())
            result.e2e_ms = (loop.time() - arrival_time) * 1000
            return

        try:
            async for data in iter_sse_data(response.aiter_lines()):
                now = loop.time()
                if data == "[DONE]":
                    result.done_received = True
                    break
                event = json.loads(data)
                if not isinstance(event, dict):
                    raise BenchmarkError("SSE event must be a JSON object")
                usage_payload = event.get("usage")
                if usage_payload is not None:
                    if not isinstance(usage_payload, dict):
                        raise BenchmarkError("SSE usage must be an object or null")
                    prompt_tokens = usage_payload.get("prompt_tokens")
                    completion_tokens = usage_payload.get("completion_tokens")
                    if (
                        isinstance(prompt_tokens, bool)
                        or not isinstance(prompt_tokens, int)
                        or prompt_tokens < 0
                        or isinstance(completion_tokens, bool)
                        or not isinstance(completion_tokens, int)
                        or completion_tokens < 0
                    ):
                        raise BenchmarkError(
                            "SSE usage needs nonnegative integer prompt_tokens and completion_tokens"
                        )
                    total_tokens = usage_payload.get("total_tokens")
                    if total_tokens is not None and (
                        isinstance(total_tokens, bool)
                        or not isinstance(total_tokens, int)
                        or total_tokens < 0
                        or total_tokens != prompt_tokens + completion_tokens
                    ):
                        raise BenchmarkError("SSE usage total_tokens is invalid or inconsistent")
                    if (
                        result.completion_tokens is not None
                        and result.completion_tokens != completion_tokens
                    ):
                        raise BenchmarkError("SSE stream reported conflicting usage counts")
                    if (
                        result.prompt_token_source == "server_usage"
                        and result.prompt_tokens != prompt_tokens
                    ):
                        raise BenchmarkError("SSE stream reported conflicting usage counts")
                    result.prompt_tokens = prompt_tokens
                    result.prompt_token_source = "server_usage"
                    result.completion_tokens = completion_tokens
                    result.completion_token_source = "server_usage"
                choices = event.get("choices")
                if not isinstance(choices, list):
                    raise BenchmarkError("SSE event choices must be a list")
                if not choices:
                    if usage_payload is None:
                        raise BenchmarkError("SSE event has neither choices nor usage")
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise BenchmarkError("SSE choices[0] must be an object")
                if is_chat:
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        raise BenchmarkError("chat SSE delta must be an object")
                    content = delta.get("content", "")
                    if content is None:
                        content = ""
                else:
                    content = choice.get("text")
                if not isinstance(content, str):
                    raise BenchmarkError("SSE content must be a string")
                if content:
                    if not content_times:
                        result.ttft_ms = (now - arrival_time) * 1000
                    content_times.append(now)
                    output_parts.append(content)
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None:
                    if not isinstance(finish_reason, str):
                        raise BenchmarkError("SSE finish_reason must be a string or null")
                    finish_seen = True
                    result.finish_reason = finish_reason
                    if result.ttft_ms is None:
                        result.ttft_ms = (now - arrival_time) * 1000
        except (json.JSONDecodeError, BenchmarkError) as exc:
            result.error_type = "protocol_error"
            result.error = str(exc)

        result.e2e_ms = (loop.time() - arrival_time) * 1000
        if result.error_type is None:
            if not finish_seen:
                result.error_type = "incomplete_stream"
                result.error = "response ended without a finish reason"
            elif not result.done_received:
                result.error_type = "incomplete_stream"
                result.error = "response ended before data: [DONE]"
            elif result.completion_tokens is None:
                result.error_type = "incomplete_stream"
                result.error = "response ended without server token usage"
            elif is_azure and result.prompt_tokens != azure_prompt_tokens:
                result.error_type = "output_contract"
                result.error = (
                    f"server counted {result.prompt_tokens} prompt tokens; "
                    f"Azure ContextTokens requires {azure_prompt_tokens}"
                )
            elif is_azure and result.finish_reason != "length":
                result.error_type = "output_contract"
                result.error = (
                    f"Azure request finished with {result.finish_reason!r}, not 'length'"
                )
            elif is_azure and result.completion_tokens != azure_completion_tokens:
                result.error_type = "output_contract"
                result.error = (
                    f"server returned {result.completion_tokens} completion tokens; "
                    f"Azure GeneratedTokens requires {azure_completion_tokens}"
                )
            elif result.ignore_eos and result.finish_reason != "length":
                result.error_type = "output_contract"
                result.error = (
                    f"fixed-output request finished with {result.finish_reason!r}, not 'length'"
                )
            elif result.ignore_eos and result.completion_tokens != result.max_tokens:
                result.error_type = "output_contract"
                result.error = (
                    f"fixed-output request returned {result.completion_tokens} tokens; "
                    f"expected {result.max_tokens}"
                )
            else:
                result.success = True


async def issue_request(
    client,
    base_url: str,
    model: str,
    event: ReplayEvent,
    origin: float,
    semaphore: _Semaphore,
    in_flight: InFlightCounter,
    temperature: float,
    timeout_s: float | None = None,
) -> RequestResult:
    loop = asyncio.get_running_loop()
    request = event.request
    target = origin + event.scheduled_offset_s
    wake_time = loop.time()
    scheduler_lag_ms = max(wake_time - target, 0.0) * 1000
    wait_start = loop.time()
    await semaphore.acquire()
    dispatch_time = loop.time()
    in_flight.enter()

    result = RequestResult(
        request_id=event.request_id,
        trace_request_id=request.request_id,
        phase=event.phase,
        cycle_index=event.cycle_index,
        replay_index=event.replay_index,
        source_timestamp=request.timestamp,
        scheduled_offset_s=event.scheduled_offset_s,
        dispatch_offset_s=dispatch_time - origin,
        dispatch_lag_ms=max(dispatch_time - target, 0.0) * 1000,
        scheduler_lag_ms=scheduler_lag_ms,
        semaphore_wait_ms=(dispatch_time - wait_start) * 1000,
        max_tokens=request.max_tokens,
        prompt_tokens=request.prompt_tokens,
        ignore_eos=request.ignore_eos,
        source=request.source,
    )
    url = f"{base_url}/{request.endpoint}"
    output_parts: list[str] = []
    content_times: list[float] = []

    try:
        exchange = _exchange_response(
            client=client,
            url=url,
            payload=request.payload(model, temperature),
            is_chat=request.messages is not None,
            arrival_time=target,
            result=result,
            output_parts=output_parts,
            content_times=content_times,
        )
        if timeout_s is None:
            await exchange
        else:
            # wait_for supplies a hard end-to-end request deadline on Python
            # 3.10+, unlike httpx's per-operation/read-inactivity timeout.
            await asyncio.wait_for(exchange, timeout=timeout_s)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # httpx timeout/transport exception types are intentionally not imported
        # at module import time, so the script remains inspectable without extras.
        name = type(exc).__name__
        result.success = False
        result.error_type = "timeout" if "Timeout" in name else "transport_error"
        result.error = f"{name}: {exc}"[:1000]
        result.e2e_ms = (loop.time() - target) * 1000
    finally:
        result.output_text = "".join(output_parts)
        result.output_chars = len(result.output_text)
        result.content_chunks = len(content_times)
        result.completion_offset_s = loop.time() - origin
        in_flight.leave()
        semaphore.release()
    return result


async def preflight(client, base_url: str) -> str:
    if not base_url.endswith("/v1"):
        raise BenchmarkError("--base-url must end in /v1 (for example http://localhost:8000/v1)")
    server_root = base_url[:-3]
    try:
        health = await client.get(f"{server_root}/health")
    except Exception as exc:
        raise BenchmarkError(f"server health check failed: {type(exc).__name__}: {exc}") from exc
    if health.status_code != 200:
        raise BenchmarkError(f"server health check failed ({health.status_code}): {health.text[:500]}")
    try:
        models = await client.get(f"{base_url}/models")
    except Exception as exc:
        raise BenchmarkError(f"model discovery failed: {type(exc).__name__}: {exc}") from exc
    if models.status_code != 200:
        raise BenchmarkError(f"model discovery failed ({models.status_code}): {models.text[:500]}")
    try:
        served_model = models.json()["data"][0]["id"]
        if not isinstance(served_model, str) or not served_model:
            raise TypeError("data[0].id must be a nonempty string")
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"invalid /v1/models response: {exc}") from exc
    return served_model


async def replay_trace(
    client,
    base_url: str,
    model: str,
    events: list[ReplayEvent],
    run_duration_s: float,
    max_concurrency: int | None,
    temperature: float,
    timeout_s: float | None = None,
) -> tuple[list[RequestResult], float, int]:
    if not events:
        raise BenchmarkError("cannot replay an empty event list")
    loop = asyncio.get_running_loop()
    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else _UnboundedSemaphore()
    in_flight = InFlightCounter()
    origin = loop.time() + 0.05
    tasks = []

    for event in events:
        delay = origin + event.scheduled_offset_s - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(issue_request(
            client=client,
            base_url=base_url,
            model=model,
            event=event,
            origin=origin,
            semaphore=semaphore,
            in_flight=in_flight,
            temperature=temperature,
            timeout_s=timeout_s,
        )))

    delay = origin + run_duration_s - loop.time()
    if delay > 0:
        await asyncio.sleep(delay)
    results = await asyncio.gather(*tasks)
    duration = loop.time() - origin
    return results, duration, in_flight.peak


def add_completion_metrics(results: list[RequestResult], tokenizer=None):
    """Compute TPOT from exact server usage after the timed replay."""
    for result in results:
        if not result.success:
            continue
        if (
            result.completion_tokens is not None
            and
            result.completion_tokens > 1
            and result.e2e_ms is not None
            and result.ttft_ms is not None
        ):
            result.tpot_ms = (
                (result.e2e_ms - result.ttft_ms)
                / (result.completion_tokens - 1)
            )


def percentile(sorted_values: list[float], percentile_value: float) -> float:
    if not sorted_values:
        raise ValueError("percentile of empty input")
    position = (len(sorted_values) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def metric_summary(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    values = sorted(values)
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "min": values[0],
        "max": values[-1],
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_summary(
    args,
    model: str,
    served_model: str,
    window: TraceWindow,
    pattern: ReplayPattern,
    events: list[ReplayEvent],
    results: list[RequestResult],
    duration: float,
    peak_in_flight: int,
    skipped: Counter,
) -> dict[str, Any]:
    measured = [result for result in results if result.phase == "measure"]
    successes = [result for result in measured if result.success]
    completion_values = [
        result.completion_tokens for result in successes if result.completion_tokens is not None
    ]
    prompt_values = [result.prompt_tokens for result in successes if result.prompt_tokens is not None]
    errors = Counter(result.error_type or "unknown" for result in measured if not result.success)
    finish_reasons = Counter(result.finish_reason or "none" for result in successes)
    token_sources = Counter(
        result.completion_token_source or "unavailable" for result in successes
    )
    measure_end = args.warmup_time + args.measure_time
    arrival_run_s = measure_end + args.wind_down_time
    azure_matches = [
        result for result in measured
        if isinstance(result.source.get("azure_context_tokens"), int)
        and isinstance(result.source.get("materialized_prompt_tokens"), int)
    ]
    prompt_errors = [
        result.source["materialized_prompt_tokens"] - result.source["azure_context_tokens"]
        for result in azure_matches
    ]
    absolute_prompt_errors = [abs(error) for error in prompt_errors]
    relative_prompt_errors = [
        abs(error) / result.source["azure_context_tokens"]
        for error, result in zip(prompt_errors, azure_matches)
    ]
    azure_server_observed = [
        result for result in azure_matches
        if result.prompt_token_source == "server_usage"
        and isinstance(result.prompt_tokens, int)
    ]
    server_prompt_errors = [
        result.prompt_tokens - result.source["azure_context_tokens"]
        for result in azure_server_observed
        if result.prompt_tokens is not None
    ]
    server_absolute_prompt_errors = [abs(error) for error in server_prompt_errors]
    local_prompt_lengths_exact = all(error == 0 for error in prompt_errors)
    server_prompt_lengths_exact = (
        len(azure_server_observed) == len(azure_matches)
        and all(error == 0 for error in server_prompt_errors)
    )
    primary_prompt_ids: set[str] = set()
    contributor_prompt_ids: set[str] = set()
    contributor_counts: list[int] = []
    for result in azure_matches:
        prompt_record_id = result.source.get("prompt_record_id")
        if isinstance(prompt_record_id, str):
            primary_prompt_ids.add(prompt_record_id)
        prompt_record_ids = result.source.get("prompt_record_ids")
        if isinstance(prompt_record_ids, list):
            record_ids = [value for value in prompt_record_ids if isinstance(value, str)]
        else:
            record_ids = [prompt_record_id] if isinstance(prompt_record_id, str) else []
        contributor_prompt_ids.update(record_ids)
        contributor_counts.append(len(record_ids))
    azure_completion_targets = [
        result.source["azure_generated_tokens"] for result in azure_matches
        if isinstance(result.source.get("azure_generated_tokens"), int)
    ]

    def phase_counts(phase: str) -> dict[str, int]:
        phase_results = [result for result in results if result.phase == phase]
        succeeded = sum(result.success for result in phase_results)
        return {
            "attempted": len(phase_results),
            "succeeded": succeeded,
            "failed": len(phase_results) - succeeded,
        }

    measured_counts: dict[str, Any] = phase_counts("measure")
    measured_counts.update({
        "completed_after_measurement": sum(
            result.completion_offset_s is not None
            and result.completion_offset_s >= measure_end
            for result in measured
        ),
        "errors": dict(errors),
        "finish_reasons": dict(finish_reasons),
    })
    cycles_used = max((event.cycle_index for event in events), default=-1) + 1
    return {
        "schema": "illm-online-benchmark-v3",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "trace": str(args.trace),
            "trace_sha256": file_sha256(args.trace),
            "trace_format": args.trace_format,
            "base_url": args.base_url,
            "model": model,
            "served_model": served_model,
            "tokenizer_argument": args.tokenizer,
            "effective_tokenizer": args.tokenizer or served_model,
            "prompt_dataset": (
                str(args.prompt_dataset) if args.trace_format == "azure" else None
            ),
            "prompt_dataset_sha256": (
                file_sha256(args.prompt_dataset) if args.trace_format == "azure" else None
            ),
            "prompt_seed": args.prompt_seed,
            "trace_start_s": args.trace_start,
            "trace_duration_s": args.trace_duration,
            "request_rate": args.request_rate,
            "warmup_time_s": args.warmup_time,
            "measure_time_s": args.measure_time,
            "wind_down_time_s": args.wind_down_time,
            "stream": True,
            "stream_include_usage": True,
            "exact_prompt_enforced": args.trace_format == "azure",
            "exact_output_enforced": (
                args.trace_format == "azure"
                or args.fixed_output_tokens is not None
                or all(request.ignore_eos for request in pattern.requests)
            ),
            "output_length_source": (
                "azure_generated_tokens"
                if args.trace_format == "azure"
                else (
                    "fixed_output_tokens"
                    if args.fixed_output_tokens is not None
                    else (
                        "per_request_max_tokens_ignore_eos"
                        if all(request.ignore_eos for request in pattern.requests)
                        else "request_budget_with_eos"
                    )
                )
            ),
            "temperature": args.temperature,
            "max_concurrency": args.max_concurrency,
            "max_model_len": args.max_model_len,
            "fixed_output_tokens": args.fixed_output_tokens,
            "default_max_tokens": args.default_max_tokens,
            "timeout_s": args.timeout,
            "save_text": args.save_text,
        },
        "trace_window": {
            "start_timestamp": window.start_timestamp,
            "duration_s": window.duration_s,
            "explicit_duration": window.explicit_duration,
            "trace_start_timestamp": window.trace_start_timestamp,
            "trace_end_timestamp": window.trace_end_timestamp,
            "eligible_requests": len(pattern.requests),
            "source_requests_per_second": pattern.source_requests_per_second,
            "time_scale": pattern.time_scale,
            "scaled_period_s": pattern.period_s,
            "cycles_used": cycles_used,
            "filtered_trace_rows": dict(skipped),
        },
        "phases": {
            "warmup_s": args.warmup_time,
            "measurement_s": args.measure_time,
            "wind_down_s": args.wind_down_time,
            "drain_s": max(duration - arrival_run_s, 0.0),
            "wall_s": duration,
        },
        "requests": {
            "warmup": phase_counts("warmup"),
            "measured": measured_counts,
            "winddown": phase_counts("winddown"),
        },
        "load": {
            "target_arrivals_per_second": args.request_rate,
            "scheduled_measurement_arrivals_per_second": (
                len(measured) / args.measure_time
            ),
            "successful_measurement_arrivals_per_second": (
                len(successes) / args.measure_time
            ),
            "peak_in_flight": peak_in_flight,
        },
        "latency_ms": {
            "ttft": metric_summary([
                result.ttft_ms for result in successes if result.ttft_ms is not None
            ]),
            "tpot": metric_summary([
                result.tpot_ms for result in successes if result.tpot_ms is not None
            ]),
            "e2e": metric_summary([
                result.e2e_ms for result in successes if result.e2e_ms is not None
            ]),
        },
        "tokens": {
            "prompt_tokens": sum(prompt_values),
            "prompt_count_coverage": len(prompt_values),
            "prompt_tokens_per_measurement_second": (
                sum(prompt_values) / args.measure_time if prompt_values else None
            ),
            "completion_tokens": sum(completion_values),
            "completion_count_coverage": len(completion_values),
            "completion_token_sources": dict(token_sources),
            "completion_tokens_per_measurement_second": (
                sum(completion_values) / args.measure_time if completion_values else None
            ),
            "requested_max_tokens": sum(result.max_tokens for result in measured),
        },
        "azure_prompt_matching": ({
            "count": len(azure_matches),
            "materialization": "exact-token-ids",
            # Compatibility field: exact means both local construction and a
            # matching server usage count for every measured Azure request.
            "all_prompt_lengths_exact": (
                local_prompt_lengths_exact and server_prompt_lengths_exact
            ),
            "all_locally_materialized_prompt_lengths_exact": local_prompt_lengths_exact,
            "all_server_observed_prompt_lengths_exact": server_prompt_lengths_exact,
            "server_observed_prompt_count_coverage": len(azure_server_observed),
            "target_prompt_tokens": metric_summary([
                result.source["azure_context_tokens"] for result in azure_matches
            ]),
            "locally_materialized_prompt_tokens": metric_summary([
                result.source["materialized_prompt_tokens"] for result in azure_matches
            ]),
            "server_observed_prompt_tokens": metric_summary([
                float(result.prompt_tokens) for result in azure_server_observed
                if result.prompt_tokens is not None
            ]),
            # Retained for readers of v3 summaries; this is the locally
            # materialized count, as in earlier v3 output.
            "actual_prompt_tokens": metric_summary([
                result.source["materialized_prompt_tokens"] for result in azure_matches
            ]),
            "signed_error_tokens": metric_summary(prompt_errors),
            "absolute_error_tokens": metric_summary(absolute_prompt_errors),
            "server_signed_error_tokens": metric_summary(server_prompt_errors),
            "server_absolute_error_tokens": metric_summary(server_absolute_prompt_errors),
            "mean_absolute_relative_error": (
                statistics.fmean(relative_prompt_errors) if relative_prompt_errors else None
            ),
            "unique_prompts": len(primary_prompt_ids),
            "unique_prompt_rate": (
                len(primary_prompt_ids) / len(azure_matches) if azure_matches else None
            ),
            "unique_contributor_prompts": len(contributor_prompt_ids),
            "source_prompts_per_request": metric_summary([
                float(count) for count in contributor_counts
            ]),
            "target_completion_tokens": metric_summary(azure_completion_targets),
            "all_completion_lengths_exact": all(
                result.completion_tokens == result.source.get("azure_generated_tokens")
                for result in azure_matches
            ),
        } if azure_matches else None),
    }


def print_summary(summary: dict[str, Any]):
    requests = summary["requests"]["measured"]
    load = summary["load"]
    phases = summary["phases"]
    print(
        f"Measured: {requests['succeeded']}/{requests['attempted']} succeeded; "
        f"peak in-flight {load['peak_in_flight']}"
    )
    print(
        f"Requests scheduled during measurement: "
        f"target {load['target_arrivals_per_second']:.2f} req/s, "
        f"scheduled {load['scheduled_measurement_arrivals_per_second']:.2f}, "
        f"successful {load['successful_measurement_arrivals_per_second']:.2f}"
    )
    print(
        f"Phases: {phases['warmup_s']:.2f}s warmup, "
        f"{phases['measurement_s']:.2f}s measure, "
        f"{phases['wind_down_s']:.2f}s wind-down, "
        f"{phases['drain_s']:.2f}s drain"
    )
    for label, key in (
        ("TTFT", "ttft"),
        ("TPOT", "tpot"),
        ("E2E", "e2e"),
    ):
        metric = summary["latency_ms"][key]
        if metric:
            print(
                f"{label} (n={metric['count']}): mean {metric['mean']:.2f} ms, "
                f"p50 {metric['p50']:.2f}, "
                f"p95 {metric['p95']:.2f}, p99 {metric['p99']:.2f}"
            )
    tokens = summary["tokens"]
    if tokens["prompt_tokens_per_measurement_second"] is not None:
        print(
            f"Input: {tokens['prompt_tokens']} tokens, "
            f"{tokens['prompt_tokens_per_measurement_second']:.2f} tokens/measurement-s"
        )
    if tokens["completion_tokens_per_measurement_second"] is not None:
        sources = ", ".join(f"{key}={value}" for key, value in tokens["completion_token_sources"].items())
        print(
            f"Output: {tokens['completion_tokens']} tokens, "
            f"{tokens['completion_tokens_per_measurement_second']:.2f} "
            f"tokens/measurement-s ({sources})"
        )
    prompt_matching = summary.get("azure_prompt_matching")
    if prompt_matching:
        print(
            "Azure prompt match: "
            f"mean absolute error "
            f"{prompt_matching['absolute_error_tokens']['mean']:.2f} tokens; "
            f"{prompt_matching['unique_prompts']}/{prompt_matching['count']} unique "
            f"({prompt_matching['unique_prompt_rate']:.1%})"
        )
    if requests.get("errors"):
        print(f"Errors: {requests['errors']}")


def write_outputs(
    output_path: Path,
    summary_path: Path,
    results: list[RequestResult],
    summary: dict[str, Any],
    save_text: bool,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result.public_dict(save_text), ensure_ascii=False) + "\n")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay an open-loop trace at a target request rate and report "
            "scheduled-arrival TTFT, TPOT, and E2E latency"
        ),
    )
    parser.add_argument(
        "--trace", type=Path, required=True,
        help="Azure CSV or prompt-bearing JSONL trace",
    )
    parser.add_argument(
        "--trace-format", choices=("auto", "azure", "jsonl"), default="auto",
        help="trace parser; auto infers CSV or line-delimited JSON from the suffix",
    )
    parser.add_argument(
        "--base-url", default="http://localhost:8000/v1",
        help="OpenAI-compatible API prefix ending in /v1",
    )
    parser.add_argument("--model", help="request model value; defaults to GET /v1/models")
    parser.add_argument(
        "--tokenizer",
        help="tokenizer path/ID; defaults to the served model",
    )
    parser.add_argument(
        "--prompt-dataset", type=Path, default=DEFAULT_PROMPT_DATASET,
        help="real-prompt JSONL corpus for Azure replay (defaults to bundled UltraChat prompts)",
    )
    parser.add_argument(
        "--prompt-seed", type=int, default=0,
        help="deterministic Azure prompt-corpus assignment seed",
    )
    parser.add_argument(
        "--trace-start", type=float, default=0.0,
        help="source-clock offset from the trace's first timestamp, in seconds",
    )
    parser.add_argument(
        "--trace-duration", type=float,
        help="source-clock interval length; this is not the benchmark run time",
    )
    parser.add_argument(
        "--request-rate", type=float, required=True,
        help="target average arrivals per second; uniformly scales trace timing",
    )
    parser.add_argument(
        "--warmup-time", type=float, default=10.0,
        help="unmeasured trace-traffic warmup seconds",
    )
    parser.add_argument(
        "--measure-time", type=float, default=60.0,
        help="seconds during which scheduled arrivals are measured",
    )
    parser.add_argument(
        "--wind-down-time", type=float,
        help="unmeasured trace traffic after measurement; defaults to warmup time",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=4096,
        help="local prompt-plus-output token limit when prompt length is known",
    )
    parser.add_argument(
        "--fixed-output-tokens", type=int,
        help=(
            "JSONL-only uniform output count; overrides row budgets and disables "
            "EOS stopping (Azure always uses each row's GeneratedTokens)"
        ),
    )
    parser.add_argument(
        "--default-max-tokens", type=int, default=128,
        help="output budget for JSONL rows that omit max_tokens",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=256,
        help="maximum dispatched, unfinished HTTP requests; 0 means unlimited",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature")
    parser.add_argument(
        "--timeout", type=float, default=300.0,
        help="hard deadline for each dispatched HTTP request, in seconds",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("online_benchmark_results.jsonl"),
        help="per-request JSONL output path",
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("online_benchmark_summary.json"),
        help="aggregate JSON summary path",
    )
    parser.add_argument("--save-text", action="store_true", help="include generated text in result JSONL")
    parser.epilog = f"Azure trace: {AZURE_TRACE_URL}"
    return parser


def validate_args(args):
    if not args.trace.is_file():
        raise BenchmarkError(f"trace file does not exist: {args.trace}")
    trace_path = args.trace.resolve()
    output_path = args.output.resolve()
    summary_path = args.summary.resolve()
    if output_path == summary_path:
        raise BenchmarkError("--output and --summary must be different files")
    if trace_path in (output_path, summary_path):
        raise BenchmarkError("result paths must not overwrite --trace")
    trace_format = infer_trace_format(args)
    if trace_format == "azure":
        if args.prompt_dataset is None:
            raise BenchmarkError("Azure replay requires --prompt-dataset")
        if not args.prompt_dataset.is_file():
            raise BenchmarkError(f"prompt dataset does not exist: {args.prompt_dataset}")
        if args.prompt_dataset.resolve() in (output_path, summary_path):
            raise BenchmarkError("result paths must not overwrite --prompt-dataset")
        if args.fixed_output_tokens is not None:
            raise BenchmarkError(
                "--fixed-output-tokens cannot be used with Azure; "
                "each row uses its GeneratedTokens value"
            )
    if args.max_model_len < 2:
        raise BenchmarkError("max-model-len must be at least 2")
    if (
        args.fixed_output_tokens is not None
        and args.fixed_output_tokens >= args.max_model_len
    ):
        raise BenchmarkError("fixed-output-tokens must be smaller than max-model-len")
    for name in ("fixed_output_tokens", "default_max_tokens"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise BenchmarkError(f"{name.replace('_', '-')} must be >= 1")
    if args.max_concurrency is not None and args.max_concurrency < 0:
        raise BenchmarkError("max-concurrency must be >= 0 (0 means unlimited)")
    if not 0 <= args.temperature <= 2 or not math.isfinite(args.temperature):
        raise BenchmarkError("temperature must be finite and between 0 and 2")
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        raise BenchmarkError("timeout must be finite and greater than zero")
    for name in ("trace_start", "warmup_time"):
        value = getattr(args, name)
        if value < 0 or not math.isfinite(value):
            raise BenchmarkError(f"{name.replace('_', '-')} must be finite and nonnegative")
    for name in ("trace_duration", "request_rate", "measure_time"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            raise BenchmarkError(f"{name.replace('_', '-')} must be finite and greater than zero")
    if args.wind_down_time is None:
        args.wind_down_time = args.warmup_time
    elif args.wind_down_time < 0 or not math.isfinite(args.wind_down_time):
        raise BenchmarkError("wind-down-time must be finite and nonnegative")
    if not math.isfinite(args.warmup_time + args.measure_time + args.wind_down_time):
        raise BenchmarkError("benchmark phase durations must have a finite sum")


def infer_trace_format(args) -> str:
    if args.trace_format != "auto":
        return args.trace_format
    if args.trace.suffix.lower() == ".csv":
        return "azure"
    if args.trace.suffix.lower() in (".jsonl", ".json"):
        return "jsonl"
    raise BenchmarkError("cannot infer trace format; pass --trace-format azure or jsonl")


async def async_main(args) -> int:
    try:
        import httpx
    except ImportError as exc:
        raise BenchmarkError("install benchmark dependencies with: pip install -e '.[benchmark]'") from exc

    headers = {"User-Agent": "illm-online-benchmark/2"}
    limits = httpx.Limits(
        max_connections=args.max_concurrency or None,
        max_keepalive_connections=args.max_concurrency or None,
    )
    timeout = httpx.Timeout(args.timeout, connect=min(args.timeout, 10.0))
    async with httpx.AsyncClient(headers=headers, limits=limits, timeout=timeout) as client:
        base_url = args.base_url.rstrip("/")
        args.base_url = base_url
        served_model = await preflight(client, base_url)
        model = args.model or served_model
        trace_format = infer_trace_format(args)
        args.trace_format = trace_format

        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise BenchmarkError(
                "tokenizer loading requires the project's transformers dependency"
            ) from exc
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer or served_model, use_fast=True,
            )
        except Exception as exc:
            raise BenchmarkError(
                f"tokenizer load failed for {args.tokenizer or served_model!r}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        if trace_format == "azure":
            prompt_records = load_prompt_dataset(args.prompt_dataset)
            requests, skipped, window = load_azure_trace(
                args.trace,
                args.max_model_len,
                args.trace_start,
                args.trace_duration,
            )
        else:
            prompt_records = []
            requests, skipped, window = load_jsonl_trace(
                args.trace,
                args.trace_start,
                args.trace_duration,
                args.default_max_tokens,
                args.max_model_len,
                args.fixed_output_tokens,
            )

        pattern = make_replay_pattern(requests, window, args.request_rate)
        events = make_replay_events(
            pattern,
            args.warmup_time,
            args.measure_time,
            args.wind_down_time,
        )
        if trace_format == "azure":
            events = materialize_azure_replays(
                events, tokenizer, prompt_records, args.prompt_seed, args.max_model_len,
            )
        run_duration = args.warmup_time + args.measure_time + args.wind_down_time
        print(
            f"Loaded {len(requests)} {trace_format} pattern requests from "
            f"{window.duration_s:.2f}s of source time; scaled period "
            f"{pattern.period_s:.2f}s at {args.request_rate:.2f} req/s"
        )
        if skipped:
            print(f"Filtered trace rows: {dict(skipped)}")

        results, duration, peak = await replay_trace(
            client,
            base_url,
            model,
            events,
            run_duration,
            args.max_concurrency,
            args.temperature,
            args.timeout,
        )

        # Exact token usage comes from the server's final SSE usage frame.
        add_completion_metrics(results)

        summary = make_summary(
            args, model, served_model, window, pattern, events,
            results, duration, peak, skipped,
        )
        write_outputs(args.output, args.summary, results, summary, args.save_text)
        print_summary(summary)
        print(f"Per-request results: {args.output}")
        print(f"Summary: {args.summary}")
        return 0 if summary["requests"]["measured"]["failed"] == 0 else 2


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
        return asyncio.run(async_main(args))
    except (BenchmarkError, OSError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
