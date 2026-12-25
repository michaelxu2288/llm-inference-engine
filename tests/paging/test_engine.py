"""CPU-only tests for engine/scheduler integration."""

from types import SimpleNamespace
from typing import Any, cast
import unittest

from illm.config import Config
from illm.engine.llm_engine import LLMEngine
from illm.engine.scheduler import ScheduledBatch, Scheduler
from illm.engine.sequence import Sequence
from illm.sampling_params import SamplingParams


class FakeRunner:
    """Return one deterministic token only for rows that should be sampled."""

    def __init__(self) -> None:
        self.calls: list[tuple[bool, list[int], tuple[int, ...], list[int]]] = []
        self.next_token = 100

    def run(self, batch: ScheduledBatch) -> list[int]:
        if not batch.is_prefill:
            assert all(seq.num_scheduled_tokens == 1 for seq in batch.seqs)
        sampled = batch.sampled_seqs
        self.calls.append(
            (
                batch.is_prefill,
                [seq.seq_id for seq in batch.seqs],
                batch.query_lengths,
                [seq.seq_id for seq in sampled],
            )
        )
        result = list(range(self.next_token, self.next_token + len(sampled)))
        self.next_token += len(sampled)
        return result


def make_engine(
    *,
    max_num_seqs: int = 2,
    max_num_batched_tokens: int = 3,
    max_model_len: int = 32,
    block_size: int = 2,
    num_kv_blocks: int = 32,
    enable_prefix_caching: bool = True,
    decode_iterations: int = 1,
) -> Any:
    """Construct an LLMEngine around real CPU state and a fake model runner."""

    config = cast(
        Config,
        SimpleNamespace(
            batching_policy="fcfs",
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            max_model_len=max_model_len,
            block_size=block_size,
            num_kv_blocks=num_kv_blocks,
            enable_prefix_caching=enable_prefix_caching,
            decode_iterations=decode_iterations,
            eos=set(),
        ),
    )
    engine = cast(Any, object.__new__(LLMEngine))
    engine.config = config
    engine.scheduler = Scheduler(config)
    engine.seqs = {}
    engine.model_runner = FakeRunner()
    engine.exited = False
    return engine


def sequence(tokens: list[int], *, max_tokens: int) -> Sequence:
    return Sequence(
        tokens,
        SamplingParams(max_tokens=max_tokens, ignore_eos=True),
    )


class LLMEngineChunkedPrefillTests(unittest.TestCase):
    def test_step_reports_chunk_work_and_emits_no_intermediate_token(self) -> None:
        engine = make_engine(max_num_seqs=2, max_num_batched_tokens=3)
        short = sequence([1], max_tokens=2)
        long = sequence([2, 3, 4, 5, 6, 7, 8], max_tokens=5)
        engine.add_seq(short)
        engine.add_seq(long)

        outputs, work = engine.step()
        self.assertEqual(work, 3)
        self.assertEqual([output.seq_id for output in outputs], [short.seq_id, long.seq_id])
        self.assertEqual([output.new_token_ids for output in outputs], [[100], []])
        self.assertEqual(long.num_computed_tokens, 2)
        self.assertEqual(long.num_completion_tokens, 0)

        outputs, work = engine.step()
        self.assertEqual(work, 3)
        self.assertEqual([output.seq_id for output in outputs], [long.seq_id])
        self.assertEqual(outputs[0].new_token_ids, [])
        self.assertEqual(long.num_computed_tokens, 5)

        outputs, work = engine.step()
        self.assertEqual(work, 2)
        self.assertEqual(outputs[0].new_token_ids, [101])
        self.assertEqual(long.num_computed_tokens, long.num_prompt_tokens)
        self.assertEqual(
            engine.model_runner.calls,
            [
                (True, [short.seq_id, long.seq_id], (1, 2), [short.seq_id]),
                (True, [long.seq_id], (3,), []),
                (True, [long.seq_id], (2,), [long.seq_id]),
            ],
        )

    def test_prefix_hit_counts_only_the_uncached_prompt_suffix_as_work(self) -> None:
        engine = make_engine(
            max_num_seqs=1,
            max_num_batched_tokens=16,
            block_size=2,
            num_kv_blocks=4,
        )
        original = sequence([1, 2, 3, 4, 5], max_tokens=1)
        engine.add_seq(original)
        first_outputs, first_work = engine.step()
        self.assertEqual(first_work, 5)
        self.assertTrue(first_outputs[0].finished)
        self.assertNotIn(original.seq_id, engine.seqs)

        reused = sequence([1, 2, 3, 4, 99], max_tokens=1)
        engine.add_seq(reused)
        outputs, work = engine.step()

        self.assertEqual(work, 1)
        self.assertEqual(reused.num_cached_tokens, 4)
        self.assertEqual(engine.scheduler.block_manager.num_prefix_cache_hits, 2)
        self.assertEqual(outputs[0].new_token_ids, [101])
        self.assertTrue(outputs[0].finished)


class LLMEngineDecodeTests(unittest.TestCase):
    def test_retained_cohort_drops_finished_rows_without_midstep_backfill(self) -> None:
        engine = make_engine(
            max_num_seqs=2,
            max_num_batched_tokens=8,
            num_kv_blocks=20,
            enable_prefix_caching=False,
            decode_iterations=3,
        )
        short = sequence([1], max_tokens=2)
        long = sequence([2], max_tokens=5)
        next_cohort = sequence([3], max_tokens=5)
        for seq in (short, long, next_cohort):
            engine.add_seq(seq)

        first, first_work = engine.step()
        self.assertEqual(first_work, 2)
        self.assertEqual([output.new_token_ids for output in first], [[100], [101]])
        second, second_work = engine.step()
        self.assertEqual(second_work, 1)
        self.assertEqual(second[0].new_token_ids, [102])

        decode_outputs, decode_work = engine.step()

        # short and long form the original cohort. short leaves after iteration
        # one, while long runs alone for iterations two and three. The third
        # resident request is deliberately not inserted into the open row.
        self.assertEqual(decode_work, -4)
        self.assertEqual(
            [output.new_token_ids for output in decode_outputs],
            [[103], [104, 105, 106]],
        )
        self.assertTrue(decode_outputs[0].finished)
        self.assertFalse(decode_outputs[1].finished)
        decode_calls = engine.model_runner.calls[-3:]
        self.assertEqual(
            decode_calls,
            [
                (False, [short.seq_id, long.seq_id], (1, 1), [short.seq_id, long.seq_id]),
                (False, [long.seq_id], (1,), [long.seq_id]),
                (False, [long.seq_id], (1,), [long.seq_id]),
            ],
        )
        self.assertEqual(next_cohort.num_completion_tokens, 1)

    def test_more_requests_can_reside_than_fit_one_model_batch(self) -> None:
        engine = make_engine(
            max_num_seqs=2,
            max_num_batched_tokens=8,
            num_kv_blocks=15,
            enable_prefix_caching=False,
            decode_iterations=1,
        )
        seqs = [sequence([index + 1], max_tokens=5) for index in range(5)]
        for seq in seqs:
            engine.add_seq(seq)

        for expected_work in (2, 2, 1):
            _, work = engine.step()
            self.assertEqual(work, expected_work)

        self.assertEqual(len(engine.scheduler.running), 5)
        self.assertEqual(engine.scheduler.block_manager.num_active_blocks, 5)
        outputs, work = engine.step()
        self.assertEqual(work, -2)
        self.assertEqual([output.seq_id for output in outputs], [seqs[0].seq_id, seqs[1].seq_id])


class LLMEngineCleanupTests(unittest.TestCase):
    def test_abort_releases_pages_and_duplicate_abort_is_a_noop(self) -> None:
        engine = make_engine(
            max_num_seqs=1,
            max_num_batched_tokens=2,
            num_kv_blocks=5,
            enable_prefix_caching=False,
        )
        seq = sequence([1, 2, 3, 4, 5], max_tokens=3)
        engine.add_seq(seq)
        outputs, work = engine.step()
        self.assertEqual(work, 2)
        self.assertEqual(outputs[0].new_token_ids, [])
        self.assertEqual(engine.scheduler.block_manager.num_active_blocks, 1)

        engine.abort_seq(seq.seq_id)
        engine.abort_seq(seq.seq_id)

        self.assertTrue(seq.is_finished)
        self.assertEqual(seq.finish_reason, "abort")
        self.assertEqual(seq.block_table, [])
        self.assertNotIn(seq.seq_id, engine.seqs)
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 5)
        self.assertTrue(engine.is_finished())

    def test_add_sequence_validation_is_transactional_for_page_capacity(self) -> None:
        engine = make_engine(
            max_model_len=64,
            block_size=2,
            num_kv_blocks=4,
        )
        too_large = sequence([1, 2, 3, 4, 5, 6], max_tokens=4)

        with self.assertRaisesRegex(ValueError, "needs 5 KV blocks"):
            engine.add_seq(too_large)

        self.assertEqual(engine.seqs, {})
        self.assertEqual(list(engine.scheduler.waiting), [])
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 4)


if __name__ == "__main__":
    unittest.main()
