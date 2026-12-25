import asyncio
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from typing import TypeVar

import httpx

from bench_online import (
    BenchmarkError,
    InFlightCounter,
    PromptRecord,
    ReplayEvent,
    RequestResult,
    TraceRequest,
    TraceWindow,
    add_completion_metrics,
    build_parser,
    issue_request,
    load_azure_trace,
    load_jsonl_trace,
    load_prompt_dataset,
    make_replay_events,
    make_replay_pattern,
    make_summary,
    materialize_azure_replays,
    parse_timestamp,
    preflight,
    replay_trace,
    validate_args,
)


T = TypeVar("T")


def required(value: T | None) -> T:
    if value is None:
        raise AssertionError("expected a non-None value")
    return value


class WhitespaceTokenizer:
    """Tiny reversible tokenizer for trace-loader tests."""

    def encode(self, text, add_special_tokens=True):
        return [sum(map(ord, word)) for word in text.split()]

    def decode(self, token_ids, **kwargs):
        return " ".join(str(token) for token in token_ids)


def replay_event(
    request: TraceRequest,
    scheduled_offset_s: float = 0,
    phase: str = "measure",
    replay_index: int = 0,
    cycle_index: int = 0,
) -> ReplayEvent:
    return ReplayEvent(
        request=request,
        scheduled_offset_s=scheduled_offset_s,
        phase=phase,
        cycle_index=cycle_index,
        replay_index=replay_index,
    )


def stream_body(events, prompt_tokens=1, completion_tokens=1, done=True):
    usage_event = {
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    body = "".join(
        f"data: {json.dumps(event)}\n\n" for event in [*events, usage_event]
    )
    return body + ("data: [DONE]\n\n" if done else "")


class TraceLoadingTests(unittest.TestCase):
    def test_parse_azure_seven_digit_fraction(self):
        first = parse_timestamp("2023-11-16 18:15:46.6805900")
        second = parse_timestamp("2023-11-16 18:15:47.1805900")
        self.assertAlmostEqual(second - first, 0.5, places=5)
        with self.assertRaises(ValueError):
            parse_timestamp(10 ** 10000)

    def test_load_prompt_dataset_requires_real_prompt_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(
                '{"id":"a","prompt":"Explain photosynthesis.","source":{"dataset":"mmlu"}}\n',
                encoding="utf-8",
            )
            records = load_prompt_dataset(path)
            self.assertEqual(records[0].prompt_id, "a")
            self.assertEqual(records[0].source, {"dataset": "mmlu"})
            path.write_text('{"id":"a","text":"missing prompt field"}\n', encoding="utf-8")
            with self.assertRaises(BenchmarkError):
                load_prompt_dataset(path)

    def test_load_azure_preserves_exact_lengths_and_filters_unservable_rows(self):
        csv_text = "\n".join((
            "TIMESTAMP,ContextTokens,GeneratedTokens",
            "2023-11-16 18:15:48.0000000,5,2",
            "2023-11-16 18:15:46.0000000,6,3",
            "2023-11-16 18:15:47.0000000,10,10",
        ))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            path.write_text(csv_text + "\n", encoding="utf-8")
            requests, skipped, window = load_azure_trace(
                path=path,
                max_model_len=12,
                trace_start_s=0,
                trace_duration_s=None,
            )
        self.assertEqual(
            [request.source["azure_context_tokens"] for request in requests],
            [6, 5],
        )
        self.assertEqual([request.max_tokens for request in requests], [3, 2])
        self.assertEqual(skipped, Counter({"exceeds_max_model_len": 1}))
        self.assertTrue(all(request.prompt_tokens is None for request in requests))
        self.assertTrue(all(request.ignore_eos for request in requests))
        self.assertEqual(window.start_timestamp, requests[0].timestamp)
        self.assertFalse(window.explicit_duration)

    def test_azure_materialization_builds_exact_token_id_prompt(self):
        tokenizer = WhitespaceTokenizer()
        records = [
            PromptRecord("short", "a real short question", {"dataset": "arc"}),
            PromptRecord("long", "an intact and somewhat longer real evaluation question", {}),
        ]
        request = TraceRequest(
            "azure-2", 0, 2, ignore_eos=True, source={
                "format": "azure-conversation-2023",
                "azure_context_tokens": 9,
                "azure_generated_tokens": 2,
            },
        )
        materialized = materialize_azure_replays(
            [replay_event(request)], tokenizer, records, prompt_seed=3, max_model_len=16,
        )[0].request
        materialized_prompt = required(materialized.prompt)
        materialized_prompt_tokens = required(materialized.prompt_tokens)
        self.assertIsInstance(materialized_prompt, list)
        self.assertEqual(len(materialized_prompt), 9)
        self.assertTrue(all(isinstance(token, int) for token in materialized_prompt))
        self.assertEqual(materialized_prompt_tokens, 9)
        self.assertEqual(materialized.source["azure_context_tokens"], 9)
        self.assertEqual(materialized.max_tokens, 2)
        self.assertTrue(materialized.ignore_eos)
        self.assertEqual(materialized.source["materialized_prompt_tokens"], 9)
        self.assertEqual(materialized.source["prompt_length_error_tokens"], 0)
        self.assertEqual(
            materialized.source["prompt_materialization"],
            "seeded-complete-real-prompt-with-left-context",
        )
        contributor_ids = materialized.source["prompt_record_ids"]
        self.assertEqual(len(contributor_ids), len(set(contributor_ids)))
        primary_id = materialized.source["primary_prompt_record_id"]
        primary = next(record for record in records if record.prompt_id == primary_id)
        primary_tokens = tokenizer.encode(primary.prompt)
        self.assertEqual(materialized_prompt[-len(primary_tokens):], primary_tokens)
        self.assertEqual(contributor_ids[-1], primary_id)
        self.assertTrue(materialized.source["complete_primary_prompt"])
        self.assertEqual(materialized.source["primary_prompt_position"], "end")
        self.assertTrue(materialized.source["far_left_filler_truncated"])
        self.assertTrue(materialized.source["prompt_record_was_truncated"][0])
        self.assertFalse(materialized.source["prompt_record_was_truncated"][-1])

    def test_azure_materialization_labels_unavoidable_primary_truncation(self):
        tokenizer = WhitespaceTokenizer()
        records = [
            PromptRecord("three", "one two three", {}),
            PromptRecord("four", "one two three four", {}),
        ]
        request = TraceRequest(
            "azure-short", 0, 1, ignore_eos=True, source={
                "format": "azure-conversation-2023",
                "azure_context_tokens": 2,
                "azure_generated_tokens": 1,
            },
        )
        materialized = materialize_azure_replays(
            [replay_event(request)], tokenizer, records, prompt_seed=0, max_model_len=8,
        )[0].request
        self.assertEqual(len(required(materialized.prompt)), 2)
        self.assertEqual(
            materialized.source["prompt_materialization"],
            "seeded-truncated-real-prompt-prefix",
        )
        self.assertFalse(materialized.source["complete_primary_prompt"])
        self.assertFalse(materialized.source["far_left_filler_truncated"])
        self.assertEqual(materialized.source["prompt_record_was_truncated"], [True])

    def test_azure_materialization_is_seed_reproducible_and_rotates_start(self):
        tokenizer = WhitespaceTokenizer()
        records = [
            PromptRecord(f"p{i}", " ".join(["tok"] * (i + 1)), {}) for i in range(6)
        ]
        events = [
            replay_event(TraceRequest(
                f"azure-{i}", 0, 2, ignore_eos=True, source={
                    "format": "azure-conversation-2023",
                    "azure_context_tokens": 3,
                    "azure_generated_tokens": 2,
                },
            ), replay_index=i)
            for i in range(6)
        ]
        first = materialize_azure_replays(
            events, tokenizer, records, prompt_seed=11, max_model_len=64,
        )
        again = materialize_azure_replays(
            events, tokenizer, records, prompt_seed=11, max_model_len=64,
        )
        chosen = [event.request.source["prompt_record_ids"] for event in first]
        self.assertEqual(chosen, [event.request.source["prompt_record_ids"] for event in again])
        primary_ids = [event.request.source["primary_prompt_record_id"] for event in first]
        self.assertEqual(len(set(primary_ids)), 3)
        other = materialize_azure_replays(
            events, tokenizer, records, prompt_seed=12, max_model_len=64,
        )
        self.assertNotEqual(
            chosen, [event.request.source["prompt_record_ids"] for event in other],
        )

    def test_azure_materialization_requires_enough_distinct_real_prompt_tokens(self):
        request = TraceRequest(
            "azure-2", 0, 2, ignore_eos=True, source={
                "format": "azure-conversation-2023",
                "azure_context_tokens": 10,
                "azure_generated_tokens": 2,
            },
        )
        with self.assertRaisesRegex(BenchmarkError, "distinct prompt corpus"):
            materialize_azure_replays(
                [replay_event(request)],
                WhitespaceTokenizer(),
                [PromptRecord("tiny", "only three tokens", {})],
                prompt_seed=0,
                max_model_len=16,
            )

    def test_load_prompt_bearing_jsonl(self):
        rows = [
            {"request_id": "later", "timestamp": 2, "prompt": "hello", "max_tokens": 4},
            {
                "request_id": "earlier",
                "timestamp": 1,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
                "prompt_tokens": 2,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            requests, skipped, window = load_jsonl_trace(path, 0, None, 8, 32)
        self.assertFalse(skipped)
        self.assertEqual([request.request_id for request in requests], ["earlier", "later"])
        self.assertEqual(requests[0].endpoint, "chat/completions")
        self.assertEqual(requests[1].endpoint, "completions")
        self.assertEqual(window.start_timestamp, 1)

    def test_load_jsonl_accepts_exact_token_id_prompts(self):
        rows = [
            {
                "request_id": "tokens",
                "timestamp": 0,
                "prompt": [17, 23, 17, 99],
                "prompt_tokens": 4,
                "max_tokens": 2,
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            requests, skipped, _ = load_jsonl_trace(path, 0, None, 8, 32)
        self.assertFalse(skipped)
        self.assertEqual(requests[0].prompt, [17, 23, 17, 99])
        self.assertEqual(requests[0].prompt_tokens, 4)

    def test_jsonl_token_id_prompt_rejects_bad_ids_and_wrong_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            for row in (
                {"timestamp": 0, "prompt": [1, -2], "max_tokens": 1},
                {
                    "timestamp": 0,
                    "prompt": [1, 2],
                    "prompt_tokens": 3,
                    "max_tokens": 1,
                },
            ):
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                with self.assertRaises(BenchmarkError):
                    load_jsonl_trace(path, 0, None, 8, 32)

    def test_jsonl_can_enforce_each_rows_own_output_budget(self):
        row = {
            "timestamp": 0,
            "prompt": [1, 2],
            "max_tokens": 7,
            "ignore_eos": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            requests, _, _ = load_jsonl_trace(path, 0, None, 8, 32)
            self.assertTrue(requests[0].ignore_eos)
            self.assertEqual(requests[0].max_tokens, 7)

            row["ignore_eos"] = "yes"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(BenchmarkError, "ignore_eos"):
                load_jsonl_trace(path, 0, None, 8, 32)

    def test_jsonl_trace_interval_is_half_open_and_uses_source_clock(self):
        rows = [
            {"request_id": "at-end", "timestamp": 103, "prompt": "x", "max_tokens": 1},
            {
                "request_id": "filtered-origin",
                "timestamp": 100,
                "prompt": "x",
                "prompt_tokens": 32,
                "max_tokens": 1,
            },
            {"request_id": "inside-1", "timestamp": 101, "prompt": "x", "max_tokens": 1},
            {"request_id": "inside-2", "timestamp": 102, "prompt": "x", "max_tokens": 1},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            requests, skipped, window = load_jsonl_trace(
                path=path,
                trace_start_s=1,
                trace_duration_s=2,
                default_max_tokens=8,
                max_model_len=16,
            )

        self.assertEqual([request.request_id for request in requests], ["inside-1", "inside-2"])
        self.assertEqual(skipped["exceeds_max_model_len"], 1)
        self.assertEqual(window.start_timestamp, 101)
        self.assertEqual(window.duration_s, 2)
        self.assertEqual(window.trace_start_timestamp, 100)
        self.assertEqual(window.trace_end_timestamp, 103)
        self.assertTrue(window.explicit_duration)

    def test_jsonl_rejects_boolean_or_fractional_token_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            for bad_value in (True, 1.5):
                path.write_text(json.dumps({
                    "timestamp": 0,
                    "prompt": "x",
                    "max_tokens": bad_value,
                }) + "\n", encoding="utf-8")
                with self.assertRaises(BenchmarkError):
                    load_jsonl_trace(path, 0, None, 8, 32)

    def test_replay_pattern_scales_to_requested_rate_without_changing_shape(self):
        requests = [
            TraceRequest(str(index), timestamp, 1, prompt="x")
            for index, timestamp in enumerate((10.0, 12.0, 16.0))
        ]
        window = TraceWindow(
            start_timestamp=10,
            duration_s=8,
            trace_start_timestamp=10,
            trace_end_timestamp=18,
            explicit_duration=True,
        )

        pattern = make_replay_pattern(requests, window, request_rate=1.5)

        self.assertEqual(pattern.offsets_s, (0.0, 0.5, 1.5))
        self.assertEqual(pattern.period_s, 2.0)
        self.assertEqual(pattern.source_requests_per_second, 0.375)
        self.assertEqual(pattern.time_scale, 0.25)
        self.assertEqual(
            pattern.offsets_s[2] - pattern.offsets_s[1],
            2 * (pattern.offsets_s[1] - pattern.offsets_s[0]),
        )

    def test_replay_events_repeat_and_use_half_open_phase_boundaries(self):
        requests = tuple(
            TraceRequest(str(index), timestamp, 1, prompt="x")
            for index, timestamp in enumerate((0.0, 1.0))
        )
        window = TraceWindow(0, 2, 0, 1, True)
        pattern = make_replay_pattern(list(requests), window, request_rate=1)

        events = make_replay_events(pattern, 1, 2, 1)

        self.assertEqual([event.scheduled_offset_s for event in events], [0, 1, 2, 3])
        self.assertEqual([event.phase for event in events], [
            "warmup", "measure", "measure", "winddown",
        ])
        self.assertEqual([event.cycle_index for event in events], [0, 0, 1, 1])
        self.assertEqual([event.replay_index for event in events], [0, 1, 2, 3])
        self.assertEqual(len({event.request_id for event in events}), len(events))

    def test_server_usage_populates_tpot_without_retokenization(self):
        def result(output_text, e2e_ms, ttft_ms):
            return RequestResult(
                request_id="r#replay-0",
                trace_request_id="r",
                phase="measure",
                cycle_index=0,
                replay_index=0,
                source_timestamp=0,
                scheduled_offset_s=0,
                dispatch_offset_s=0,
                dispatch_lag_ms=0,
                scheduler_lag_ms=0,
                semaphore_wait_ms=0,
                max_tokens=8,
                prompt_tokens=1,
                success=True,
                e2e_ms=e2e_ms,
                ttft_ms=ttft_ms,
                output_text=output_text,
                completion_tokens=len(output_text.split()),
                completion_token_source="server_usage",
            )

        multi = result("one two three", 14, 4)
        single = result("one", 8, 3)
        add_completion_metrics([multi, single])

        self.assertEqual(multi.completion_tokens, 3)
        self.assertEqual(multi.tpot_ms, 5)
        self.assertEqual(multi.completion_token_source, "server_usage")
        self.assertEqual(single.completion_tokens, 1)
        self.assertIsNone(single.tpot_ms)

    def test_cli_requires_rate_sets_phase_defaults_and_rejects_invalid_ranges(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            trace.write_text('{"timestamp":0,"prompt":"x"}\n', encoding="utf-8")

            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["--trace", str(trace)])

            args = parser.parse_args(["--trace", str(trace), "--request-rate", "2"])
            validate_args(args)
            self.assertEqual(args.trace_start, 0)
            self.assertIsNone(args.trace_duration)
            self.assertEqual(args.warmup_time, 10)
            self.assertEqual(args.measure_time, 60)
            self.assertEqual(args.wind_down_time, args.warmup_time)

            for extra in (
                ["--output", str(trace)],
                ["--output", str(Path(directory) / "same"),
                 "--summary", str(Path(directory) / "same")],
                ["--request-rate", "0"],
                ["--trace-start", "-1"],
                ["--trace-duration", "0"],
                ["--warmup-time", "-1"],
                ["--measure-time", "0"],
                ["--wind-down-time", "-1"],
            ):
                args = parser.parse_args([
                    "--trace", str(trace), "--request-rate", "2", *extra,
                ])
                with self.assertRaises(BenchmarkError):
                    validate_args(args)

        destinations = {action.dest for action in parser._actions}
        self.assertTrue({
            "request_rate", "trace_start", "trace_duration",
            "warmup_time", "measure_time", "wind_down_time",
            "prompt_dataset", "prompt_seed", "fixed_output_tokens",
        }.issubset(destinations))
        self.assertTrue({
            "speedup", "max_gap", "offset", "num_requests", "warmup_requests",
            "stream", "retokenize_stream", "ttft_slo_ms", "latency_slo_ms",
        }.isdisjoint(destinations))
        fixed_output_help = next(
            action.help for action in parser._actions
            if action.dest == "fixed_output_tokens"
        )
        self.assertIn("JSONL-only", required(fixed_output_help))

    def test_azure_cli_requires_prompt_corpus_and_rejects_output_override(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.csv"
            trace.write_text(
                "TIMESTAMP,ContextTokens,GeneratedTokens\n0,8,4\n",
                encoding="utf-8",
            )
            prompts = Path(directory) / "prompts.jsonl"
            prompts.write_text('{"id":"real","prompt":"a meaningful question"}\n')
            base = ["--trace", str(trace), "--request-rate", "1"]

            default_args = parser.parse_args(base)
            self.assertEqual(default_args.prompt_dataset.name, "benchmark_prompts.jsonl")
            with self.assertRaisesRegex(BenchmarkError, "prompt dataset does not exist"):
                validate_args(parser.parse_args([
                    *base,
                    "--prompt-dataset", str(Path(directory) / "missing.jsonl"),
                    "--fixed-output-tokens", "4",
                ]))
            # Azure always enforces each row's ContextTokens/GeneratedTokens.
            exact = parser.parse_args([*base, "--prompt-dataset", str(prompts)])
            validate_args(exact)
            self.assertIsNone(exact.fixed_output_tokens)
            for flag in ("--output", "--summary"):
                with self.assertRaisesRegex(BenchmarkError, "prompt-dataset"):
                    validate_args(parser.parse_args([
                        *base, "--prompt-dataset", str(prompts), flag, str(prompts),
                    ]))
            # 0 disables the client-side concurrency cap; negative is still rejected.
            unlimited = parser.parse_args([
                *base, "--prompt-dataset", str(prompts), "--max-concurrency", "0",
            ])
            validate_args(unlimited)
            self.assertEqual(unlimited.max_concurrency, 0)
            with self.assertRaisesRegex(BenchmarkError, "max-concurrency"):
                validate_args(parser.parse_args([
                    *base, "--prompt-dataset", str(prompts), "--max-concurrency", "-1",
                ]))

            args = parser.parse_args([
                *base,
                "--prompt-dataset", str(prompts),
                "--fixed-output-tokens", "4",
            ])
            with self.assertRaisesRegex(BenchmarkError, "cannot be used with Azure"):
                validate_args(args)

    def test_summary_uses_only_successful_measurement_arrivals(self):
        parser = build_parser()
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            trace.write_text('{"timestamp":0,"prompt":"x"}\n', encoding="utf-8")
            args = parser.parse_args([
                "--trace", str(trace),
                "--trace-format", "jsonl",
                "--request-rate", "1",
                "--trace-duration", "1",
                "--warmup-time", "1",
                "--measure-time", "2",
                "--wind-down-time", "1",
            ])
            validate_args(args)
            request = TraceRequest("one", 0, 1, prompt="x", prompt_tokens=1)
            window = TraceWindow(0, 1, 0, 0, True)
            pattern = make_replay_pattern([request], window, request_rate=1)
            events = make_replay_events(pattern, 1, 2, 1)

            def successful_result(event, e2e, ttft, tpot, completion_offset):
                return RequestResult(
                    request_id=event.request_id,
                    trace_request_id=event.request.request_id,
                    phase=event.phase,
                    cycle_index=event.cycle_index,
                    replay_index=event.replay_index,
                    source_timestamp=event.request.timestamp,
                    scheduled_offset_s=event.scheduled_offset_s,
                    dispatch_offset_s=event.scheduled_offset_s,
                    dispatch_lag_ms=0,
                    scheduler_lag_ms=0,
                    semaphore_wait_ms=0,
                    max_tokens=1,
                    prompt_tokens=2,
                    prompt_token_source="server_usage",
                    success=True,
                    completion_offset_s=completion_offset,
                    e2e_ms=e2e,
                    ttft_ms=ttft,
                    tpot_ms=tpot,
                    finish_reason="length",
                    completion_tokens=3,
                    completion_token_source="server_usage",
                    source={
                        "azure_context_tokens": 2,
                        "azure_generated_tokens": 3,
                        "materialized_prompt_tokens": 2,
                        "prompt_record_id": f"prompt-{event.replay_index}",
                        "prompt_record_ids": [f"prompt-{event.replay_index}"],
                    },
                )

            results = [
                successful_result(events[0], 1000, 500, 100, 0.5),
                successful_result(events[1], 12, 7, 2, 3.1),
                RequestResult(
                    request_id=events[2].request_id,
                    trace_request_id="one",
                    phase="measure",
                    cycle_index=events[2].cycle_index,
                    replay_index=events[2].replay_index,
                    source_timestamp=0,
                    scheduled_offset_s=2,
                    dispatch_offset_s=2,
                    dispatch_lag_ms=0,
                    scheduler_lag_ms=0,
                    semaphore_wait_ms=0,
                    max_tokens=1,
                    prompt_tokens=1,
                    completion_offset_s=2.5,
                    e2e_ms=500,
                    success=False,
                    error_type="timeout",
                ),
                successful_result(events[3], 2000, 1000, 200, 3.5),
            ]
            summary = make_summary(
                args, "request-model", "served-model", window, pattern,
                events, results, 4.5, 2, Counter(),
            )
            results[1].prompt_token_source = None
            missing_server_usage_summary = make_summary(
                args, "request-model", "served-model", window, pattern,
                events, results, 4.5, 2, Counter(),
            )

        self.assertEqual(summary["schema"], "illm-online-benchmark-v3")
        self.assertEqual(summary["config"]["request_rate"], 1)
        self.assertEqual(summary["config"]["warmup_time_s"], 1)
        self.assertEqual(summary["config"]["measure_time_s"], 2)
        self.assertEqual(summary["config"]["wind_down_time_s"], 1)
        self.assertIsNone(summary["config"]["tokenizer_argument"])
        self.assertEqual(summary["config"]["effective_tokenizer"], "served-model")
        self.assertEqual(summary["config"]["model"], "request-model")
        self.assertEqual(summary["config"]["served_model"], "served-model")
        self.assertEqual(
            summary["config"]["trace_sha256"],
            "29691d7089106a5732d37ea1c164db02ca764fe21cd661e4c2c4c7293ac0df3c",
        )
        self.assertEqual(summary["requests"]["warmup"]["attempted"], 1)
        self.assertEqual(summary["requests"]["measured"]["attempted"], 2)
        self.assertEqual(summary["requests"]["measured"]["succeeded"], 1)
        self.assertEqual(summary["requests"]["measured"]["failed"], 1)
        self.assertEqual(summary["requests"]["measured"]["completed_after_measurement"], 1)
        self.assertEqual(summary["requests"]["measured"]["errors"], {"timeout": 1})
        self.assertEqual(summary["requests"]["winddown"]["attempted"], 1)
        self.assertEqual(summary["latency_ms"]["ttft"]["mean"], 7)
        self.assertEqual(summary["latency_ms"]["tpot"]["mean"], 2)
        self.assertEqual(summary["latency_ms"]["e2e"]["mean"], 12)
        self.assertEqual(summary["load"]["target_arrivals_per_second"], 1)
        self.assertEqual(
            summary["load"]["scheduled_measurement_arrivals_per_second"], 1,
        )
        self.assertEqual(
            summary["load"]["successful_measurement_arrivals_per_second"], 0.5,
        )
        self.assertEqual(summary["tokens"]["completion_tokens"], 3)
        self.assertEqual(summary["tokens"]["prompt_tokens_per_measurement_second"], 1)
        self.assertEqual(
            summary["tokens"]["completion_tokens_per_measurement_second"], 1.5,
        )
        self.assertEqual(summary["azure_prompt_matching"]["count"], 1)
        self.assertEqual(summary["azure_prompt_matching"]["unique_prompt_rate"], 1)
        self.assertEqual(summary["azure_prompt_matching"]["absolute_error_tokens"]["mean"], 0)
        self.assertTrue(summary["azure_prompt_matching"]["all_prompt_lengths_exact"])
        self.assertTrue(
            summary["azure_prompt_matching"]
            ["all_locally_materialized_prompt_lengths_exact"]
        )
        self.assertTrue(
            summary["azure_prompt_matching"]["all_server_observed_prompt_lengths_exact"]
        )
        self.assertEqual(
            summary["azure_prompt_matching"]["server_observed_prompt_count_coverage"], 1,
        )
        self.assertEqual(
            summary["azure_prompt_matching"]["server_observed_prompt_tokens"]["mean"], 2,
        )
        self.assertTrue(summary["azure_prompt_matching"]["all_completion_lengths_exact"])
        missing_matching = missing_server_usage_summary["azure_prompt_matching"]
        self.assertTrue(missing_matching["all_locally_materialized_prompt_lengths_exact"])
        self.assertFalse(missing_matching["all_server_observed_prompt_lengths_exact"])
        self.assertFalse(missing_matching["all_prompt_lengths_exact"])
        self.assertEqual(missing_matching["server_observed_prompt_count_coverage"], 0)
        self.assertIsNone(missing_matching["server_observed_prompt_tokens"])
        self.assertNotIn("goodput", summary)


class RequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_azure_request_sends_token_ids_and_validates_exact_trace_usage(self):
        event = {"choices": [{"text": "answer", "finish_reason": "length"}]}

        async def handler(request):
            payload = json.loads(request.content)
            self.assertTrue(payload["ignore_eos"])
            self.assertEqual(payload["max_tokens"], 4)
            self.assertEqual(payload["prompt"], [11, 12, 13])
            return httpx.Response(200, text=stream_body(
                [event], prompt_tokens=3, completion_tokens=4,
            ))

        request = TraceRequest(
            "azure", 0, 4, prompt=[11, 12, 13], prompt_tokens=3,
            ignore_eos=True, source={
                "format": "azure-conversation-2023",
                "azure_context_tokens": 3,
                "azure_generated_tokens": 4,
            },
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test", replay_event(request), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0,
            )
        self.assertTrue(result.success)
        self.assertEqual(result.completion_tokens, 4)
        self.assertEqual(result.completion_token_source, "server_usage")
        self.assertEqual(result.prompt_token_source, "server_usage")

    async def test_azure_request_rejects_short_or_early_stopped_response(self):
        event = {"choices": [{"text": "answer", "finish_reason": "stop"}]}

        async def handler(request):
            return httpx.Response(200, text=stream_body(
                [event], prompt_tokens=1, completion_tokens=2,
            ))

        request = TraceRequest(
            "azure-bad", 0, 4, prompt=[1], prompt_tokens=1,
            ignore_eos=True, source={
                "format": "azure-conversation-2023",
                "azure_context_tokens": 1,
                "azure_generated_tokens": 4,
            },
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test", replay_event(request), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0,
            )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "output_contract")
        self.assertIn("not 'length'", required(result.error))

    async def test_chat_stream_ignores_role_frame_and_requires_done(self):
        events = [
            {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "hello"}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
        ]
        body = stream_body(events)

        async def handler(request):
            payload = json.loads(request.content)
            self.assertTrue(payload["stream"])
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client=client,
                base_url="http://test/v1",
                model="test",
                event=replay_event(TraceRequest(
                    "chat", 0, 4, messages=[{"role": "user", "content": "hi"}],
                )),
                origin=loop.time(),
                semaphore=asyncio.Semaphore(1),
                in_flight=InFlightCounter(),
                temperature=0,
            )
        self.assertTrue(result.success)
        self.assertTrue(result.done_received)
        self.assertEqual(result.output_text, "hello")
        self.assertEqual(result.content_chunks, 1)
        self.assertIsNotNone(result.ttft_ms)
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.trace_request_id, "chat")
        self.assertEqual(result.request_id, "chat#replay-0")

    async def test_stream_without_done_is_failure(self):
        event = {"choices": [{"text": "", "finish_reason": "stop"}]}

        async def handler(request):
            return httpx.Response(200, text=stream_body([event], done=False))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test",
                replay_event(TraceRequest("incomplete", 0, 1, prompt="x")), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0,
            )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "incomplete_stream")

    async def test_malformed_choice_is_protocol_error(self):
        body = 'data: {"choices":[null]}\n\ndata: [DONE]\n\n'

        async def handler(request):
            return httpx.Response(200, text=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test",
                replay_event(TraceRequest("malformed", 0, 1, prompt="x")), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0,
            )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "protocol_error")

    async def test_malformed_content_is_protocol_error(self):
        event = {"choices": [{"text": 0, "finish_reason": "stop"}]}
        body = f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n"

        async def handler(request):
            return httpx.Response(200, text=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test",
                replay_event(TraceRequest("bad-content", 0, 1, prompt="x")), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0,
            )
        self.assertEqual(result.error_type, "protocol_error")

    async def test_non_200_response_is_recorded(self):
        async def handler(request):
            return httpx.Response(400, json={"error": {"message": "too long"}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test",
                replay_event(TraceRequest("bad", 0, 1, prompt="x")), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0,
            )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "http_400")
        self.assertIn("too long", required(result.error))

    async def test_preflight_wraps_transport_failure(self):
        async def handler(request):
            raise httpx.ConnectError("unreachable", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaisesRegex(BenchmarkError, "health check failed"):
                await preflight(client, "http://test/v1")

    async def test_response_cleanup_failure_clears_success(self):
        class Response:
            status_code = 200

            async def aiter_lines(self):
                event = {"choices": [{"text": "ok", "finish_reason": "length"}]}
                for line in stream_body([event]).splitlines():
                    yield line

        class Stream:
            async def __aenter__(self):
                return Response()

            async def __aexit__(self, *args):
                raise RuntimeError("cleanup failed")

        class Client:
            def stream(self, *args, **kwargs):
                return Stream()

        loop = asyncio.get_running_loop()
        result = await issue_request(
            Client(), "http://test/v1", "test",
            replay_event(TraceRequest("cleanup", 0, 1, prompt="x")), loop.time(),
            asyncio.Semaphore(1), InFlightCounter(), 0,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "transport_error")
        self.assertIn("cleanup failed", required(result.error))

    async def test_total_request_deadline_is_recorded_as_timeout(self):
        async def handler(request):
            await asyncio.sleep(0.05)
            event = {"choices": [{"text": "ok", "finish_reason": "length"}]}
            body = stream_body([event])
            return httpx.Response(200, text=body)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = asyncio.get_running_loop()
            result = await issue_request(
                client, "http://test/v1", "test",
                replay_event(TraceRequest("timeout", 0, 1, prompt="x")), loop.time(),
                asyncio.Semaphore(1), InFlightCounter(), 0, timeout_s=0.005,
            )
        self.assertFalse(result.success)
        self.assertEqual(result.error_type, "timeout")
        self.assertGreaterEqual(required(result.e2e_ms), 4)

    async def test_open_loop_tied_arrivals_report_semaphore_wait(self):
        async def handler(request):
            await asyncio.sleep(0.02)
            event = {"choices": [{"text": "ok", "finish_reason": "length"}]}
            body = stream_body([event])
            return httpx.Response(200, text=body)

        events = [
            replay_event(
                TraceRequest(str(index), 0, 1, prompt="x"), replay_index=index,
            )
            for index in range(3)
        ]
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results, _, peak = await replay_trace(
                client, "http://test/v1", "test", events, 0, 2, 0,
            )
        self.assertEqual(peak, 2)
        self.assertTrue(all(result.success for result in results))
        self.assertGreater(results[2].semaphore_wait_ms, 10)
        first_ttft = required(results[0].ttft_ms)
        third_ttft = required(results[2].ttft_ms)
        first_e2e = required(results[0].e2e_ms)
        third_e2e = required(results[2].e2e_ms)
        self.assertGreater(third_ttft, first_ttft + 10)
        self.assertGreater(third_e2e, first_e2e + 10)

    async def test_measurement_request_finishing_during_drain_is_retained(self):
        async def handler(request):
            await asyncio.sleep(0.03)
            event = {"choices": [{"text": "ok", "finish_reason": "length"}]}
            body = stream_body([event])
            return httpx.Response(200, text=body)

        event = replay_event(
            TraceRequest("near-end", 0, 1, prompt="x"),
            scheduled_offset_s=0.01,
            phase="measure",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results, duration, _ = await replay_trace(
                client, "http://test/v1", "test", [event], 0.02, 1, 0,
            )

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].success)
        self.assertEqual(results[0].phase, "measure")
        completion_offset_s = required(results[0].completion_offset_s)
        self.assertGreater(completion_offset_s, 0.02)
        self.assertGreater(duration, 0.02)

    async def test_replay_rejects_empty_events(self):
        with self.assertRaises(BenchmarkError):
            await replay_trace(None, "http://test/v1", "test", [], 1, 1, 0)


if __name__ == "__main__":
    unittest.main()
