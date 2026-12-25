import json
import tempfile
import unittest
from pathlib import Path

from bench_results.aggregate_pareto import aggregate, summarize_run
from bench_results.run_pareto_sweep import build_parser


class ParetoSweepCliTests(unittest.TestCase):

    def test_defaults_match_the_calibrated_protocol(self):
        args = build_parser().parse_args([])

        self.assertEqual(args.rates, [0.10, 0.16, 0.24])
        self.assertEqual(args.repeats, 1)
        self.assertEqual(args.trace_start, 400)
        self.assertEqual(args.trace_duration, 180)
        self.assertIsNone(args.fixed_output_tokens)
        self.assertEqual(args.warmup_time, 120)
        self.assertEqual(args.measure_time, 180)
        self.assertEqual(args.wind_down_time, 0)
        self.assertEqual(args.max_concurrency, 0)
        self.assertEqual(args.max_model_len, 5120)
        self.assertEqual(args.max_num_batched_tokens, 5120)

    def test_scheduler_controls_are_exposed_by_the_cli(self):
        parser = build_parser()
        args = parser.parse_args([
            "--batching-policy",
            "sjf",
            "--decode-iterations",
            "4",
        ])

        self.assertEqual(args.batching_policy, "sjf")
        self.assertEqual(args.decode_iterations, 4)
        policy_action = next(
            action for action in parser._actions
            if action.dest == "batching_policy"
        )
        self.assertEqual(policy_action.choices, ("fcfs", "sjf"))

    def test_aggregation_retains_optional_p99_latency_for_diagnostics(self):
        summary = {
            "schema": "illm-online-benchmark-v3",
            "config": {
                "request_rate": 1.0,
                "warmup_time_s": 5.0,
                "measure_time_s": 20.0,
            },
            "latency_ms": {
                "ttft": {"p50": 10.0, "p95": 20.0, "p99": 30.0},
                "tpot": {"p50": 1.0, "p95": 2.0, "p99": 3.0},
                "e2e": {"p95": 40.0},
            },
            "requests": {"measured": {"completed_after_measurement": 0}},
            "load": {"peak_in_flight": 1},
            "phases": {"drain_s": 0.0},
        }
        result = {
            "phase": "measure",
            "success": True,
            "completion_offset_s": 10.0,
            "prompt_tokens": 8,
            "completion_tokens": 4,
            "dispatch_lag_ms": 0.5,
        }

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            summary_path = directory / "summary_r1_rep1.json"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            (directory / "results_r1_rep1.jsonl").write_text(
                json.dumps(result) + "\n", encoding="utf-8"
            )
            rows = aggregate([summarize_run(summary_path)])

        self.assertEqual(rows[0]["ttft_p99_ms_median"], 30.0)
        self.assertEqual(rows[0]["tpot_p99_ms_median"], 3.0)
        self.assertEqual(rows[0]["pareto_request_rps_ttft_p99_ms"], 1)


if __name__ == "__main__":
    unittest.main()
