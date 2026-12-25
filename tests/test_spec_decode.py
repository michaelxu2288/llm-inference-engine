"""Benchmark accounting tests; no model or CUDA required."""

from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from eval.spec_decode import (COUNTERS, DATA, SCHEMA, compare_runs, digest,
                              load_prompts, run_request, summarize)


class FakeEngine:
    def __init__(self, steps):
        self.steps = list(steps)
        self.config = SimpleNamespace(eos={99})
        self.finished = True
        self.stats = dict.fromkeys(COUNTERS, 0)
        self.time = 0.0
        self.aborted = False

    def is_finished(self):
        return self.finished

    def add_request(self, prompt, params):
        self.finished = False
        return 7

    def step(self):
        delta, seconds, done, reason, counters = self.steps.pop(0)
        self.time += seconds
        self.finished = done
        for key, count in zip(COUNTERS, counters):
            self.stats[key] += count
        return [SimpleNamespace(seq_id=7, new_token_ids=delta,
                                finished=done, finish_reason=reason)], -999

    def get_speculation_stats(self):
        return dict(self.stats)

    def abort_seq(self, request_id):
        self.aborted = True
        self.finished = True


def measure(steps, limit=5, speculative=False):
    engine = FakeEngine(steps)
    result = run_request(engine, [1, 2], SimpleNamespace(max_tokens=limit),
                         speculative=speculative, synchronize=lambda: None,
                         clock=lambda: engine.time)
    return result


def result_row(identity, tokens, seconds, stats=None):
    return {"id": identity, "repeat": 0, "suite": "mtbench", "category": "writing",
            "prompt_token_ids": [1, 2], "token_ids": list(range(tokens + 1)),
            "decode_tokens": tokens, "decode_seconds": seconds,
            "finish_reason": "length", "speculation": stats}


def run_file(rows, mode="baseline"):
    return {"schema": SCHEMA, "complete": True,
            "metadata": {"mode": mode, "comparison_key": {"target": "same"}},
            "results": rows}


class SpecDecodeTests(unittest.TestCase):
    def test_chunked_prefill_and_multi_token_commit(self):
        result = measure([
            ([], 3, False, None, (0, 0, 0)),
            ([10], 5, False, None, (0, 0, 0)),
            ([11, 12, 13], 2, False, None, (4, 2, 1)),
            ([14], 1, True, "length", (2, 0, 1)),
        ], speculative=True)
        self.assertEqual(result["prefill_seconds"], 8)
        self.assertEqual(result["decode_seconds"], 3)
        self.assertEqual(result["decode_tokens"], 4)
        self.assertEqual(result["speculation"][COUNTERS[0]], 6)
        self.assertEqual(result["speculation"][COUNTERS[1]], 2)

    def test_first_token_eos_has_no_decode_work(self):
        result = measure([([99], 4, True, "stop", (0, 0, 0))])
        self.assertEqual((result["decode_tokens"], result["decode_seconds"]), (0, 0))

    def test_one_token_limit(self):
        result = measure([([10], 4, True, "length", (0, 0, 0))], limit=1)
        self.assertEqual(result["output_tokens"], 1)

    def test_no_tokens_after_eos(self):
        with self.assertRaisesRegex(ValueError, "after EOS"):
            measure([([10], 1, False, None, (0, 0, 0)),
                     ([99, 12], 1, True, "stop", (2, 1, 1))])

    def test_output_limit_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "output limit"):
            measure([([10], 1, False, None, (0, 0, 0)),
                     ([11, 12, 13, 14, 15], 1, True, "length", (5, 4, 1))])

    def test_prefill_cannot_hide_speculative_tokens(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            measure([([10, 11], 1, False, None, (0, 0, 0))])
        with self.assertRaisesRegex(ValueError, "after prefill"):
            measure([([10], 1, False, None, (2, 0, 0))], speculative=True)

    def test_missing_instrumentation_fails(self):
        engine = FakeEngine([])
        engine.get_speculation_stats = None
        with self.assertRaisesRegex(ValueError, "get_speculation_stats"):
            run_request(engine, [1], SimpleNamespace(max_tokens=2),
                        speculative=True, synchronize=lambda: None)

    def test_counter_invariants(self):
        for stats in ((1, 2, 1), (2, 0, 0), (-1, 0, 1)):
            with self.subTest(stats=stats), self.assertRaises(ValueError):
                measure([([10], 1, False, None, (0, 0, 0)),
                         ([11], 1, True, "length", stats)], limit=2, speculative=True)

    def test_error_aborts_request(self):
        engine = FakeEngine([([10, 11], 1, False, None, (0, 0, 0))])
        with self.assertRaises(ValueError):
            run_request(engine, [1], SimpleNamespace(max_tokens=4),
                        speculative=False, synchronize=lambda: None,
                        clock=lambda: engine.time)
        self.assertTrue(engine.aborted)

    def test_counters_exclude_previous_requests(self):
        engine = FakeEngine([([10], 1, False, None, (0, 0, 0)),
                             ([11, 12], 2, True, "length", (4, 1, 1))])
        engine.stats = dict(zip(COUNTERS, (100, 50, 20)))
        row = run_request(engine, [1], SimpleNamespace(max_tokens=3),
                          speculative=True, synchronize=lambda: None, clock=lambda: engine.time)
        self.assertEqual(row["speculation"], dict(zip(COUNTERS, (4, 1, 1))))

    def test_baseline_rejects_active_speculation(self):
        with self.assertRaisesRegex(ValueError, "disable speculative"):
            measure([([10], 1, False, None, (0, 0, 0)),
                     ([11, 12], 2, True, "length", (4, 1, 1))], limit=3)

    def test_synchronization_at_boundaries_only(self):
        engine = FakeEngine([([10], 5, False, None, (0, 0, 0)),
                             ([11], 2, False, None, (0, 0, 0)),
                             ([12], 3, True, "length", (0, 0, 0))])
        synchronizations = []

        def synchronize():
            synchronizations.append(engine.time)
            engine.time += 1  # Simulate waiting for outstanding device work.

        row = run_request(engine, [1], SimpleNamespace(max_tokens=3), speculative=False,
                          synchronize=synchronize, clock=lambda: engine.time)
        self.assertEqual(len(synchronizations), 3)
        self.assertEqual((row["prefill_seconds"], row["decode_seconds"]), (6, 6))

    def test_summary_uses_ratios_of_sums(self):
        rows = [result_row("a", 10, 1, dict(zip(COUNTERS, (12, 8, 2)))),
                result_row("b", 10, 9, dict(zip(COUNTERS, (8, 2, 8))))]
        summary = summarize(rows)["overall"]
        self.assertEqual(summary["decode_tps"], 2)
        self.assertEqual(summary["acceptance_rate"], 0.5)
        self.assertEqual(summary["committed_tokens_per_verification"], 2)
        self.assertIsNone(summarize([result_row("a", 1, 1)])["overall"]["acceptance_rate"])

    def test_comparison_finds_first_divergence_and_length_mismatch(self):
        base = run_file([result_row("a", 4, 4), result_row("b", 4, 4)])
        candidate = deepcopy(base)
        candidate["results"][0]["token_ids"][2] = 88
        candidate["results"][1]["token_ids"].pop()
        report = compare_runs(base, candidate)
        self.assertEqual(report["exact_matches"], 0)
        self.assertEqual([r["first_difference_index"] for r in report["mismatches"]], [2, 4])

    def test_comparison_rejects_unmatched_conditions(self):
        base = run_file([result_row("a", 2, 1)])
        for mutation in ("settings", "prompt", "incomplete", "duplicate", "missing"):
            candidate = deepcopy(base)
            if mutation == "settings":
                candidate["metadata"]["comparison_key"]["target"] = "different"
            elif mutation == "prompt":
                candidate["results"][0]["prompt_token_ids"] = [5]
            elif mutation == "incomplete":
                candidate["complete"] = False
            elif mutation == "duplicate":
                candidate["results"] *= 2
            else:
                candidate["results"] = []
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare_runs(base, candidate)

    def test_exact_comparison_and_speedup(self):
        base = run_file([result_row("a", 4, 4)])
        candidate = deepcopy(base)
        candidate["results"][0]["decode_seconds"] = 2
        report = compare_runs(base, candidate)
        self.assertEqual(report["exact_matches"], 1)
        self.assertEqual(report["summary"]["overall"]["decode_tps_speedup"], 2)

    def test_bundled_data_and_manifest(self):
        manifest = json.loads(DATA.with_name("spec_decode.manifest.json").read_text())
        self.assertEqual(digest(DATA.read_bytes()), manifest["dataset_sha256"])
        full, smoke, long = (load_prompts(DATA, suite) for suite in ("mtbench-full", "smoke", "long"))
        self.assertEqual((len(full), len(smoke), len(long)), (80, 8, 8))
        self.assertEqual(len({row["category"] for row in smoke}), 8)
        self.assertEqual([row["id"] for row in smoke], manifest["smoke_ids"])
        self.assertTrue(all(row["source"]["turn"] == 1 for row in full))

    def test_report_subset_is_balanced_and_preserves_full_workload(self):
        report = load_prompts(DATA, "mtbench")
        full = load_prompts(DATA, "mtbench-full")
        smoke = load_prompts(DATA, "smoke")
        self.assertEqual(len(report), 16)
        for category in {row["category"] for row in full}:
            expected = [row for row in full if row["category"] == category][:2]
            self.assertEqual([row for row in report if row["category"] == category], expected)
        self.assertTrue({row["id"] for row in smoke} <= {row["id"] for row in report})
        self.assertEqual(len(load_prompts(DATA, "all")), 88)


if __name__ == "__main__":
    unittest.main()
