"""CPU-only contract tests for the scheduler."""

from types import SimpleNamespace
from typing import cast
import unittest
from unittest.mock import patch

from illm.config import Config
from illm.engine.scheduler import ScheduledBatch, Scheduler as SelectionScheduler
from illm.engine.llm_engine import LLMEngine
from illm.engine.sequence import Sequence, SequenceStatus
from illm.sampling_params import SamplingParams


class Scheduler(SelectionScheduler):
    """Integration fixture: selection followed by the real engine allocation helper."""

    def schedule(self):
        batch = super().schedule()
        if batch.seqs:
            return LLMEngine._allocate_batch(SimpleNamespace(scheduler=self), batch)
        return batch


def scheduler_config(
    *,
    batching_policy: str = "fcfs",
    max_num_seqs: int = 2,
    max_num_batched_tokens: int = 8,
    block_size: int = 2,
    num_kv_blocks: int = 32,
    enable_prefix_caching: bool = True,
    eos: set[int] | None = None,
) -> Config:
    """Build the small Config surface consumed by Scheduler without a model."""

    return cast(
        Config,
        SimpleNamespace(
            batching_policy=batching_policy,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            block_size=block_size,
            num_kv_blocks=num_kv_blocks,
            enable_prefix_caching=enable_prefix_caching,
            eos=set() if eos is None else set(eos),
        ),
    )


def sequence(
    tokens: list[int],
    *,
    max_tokens: int = 4,
    ignore_eos: bool = True,
) -> Sequence:
    return Sequence(
        tokens,
        SamplingParams(max_tokens=max_tokens, ignore_eos=ignore_eos),
    )


class ScheduledBatchTests(unittest.TestCase):
    def test_rejects_metadata_that_cannot_describe_one_model_call(self) -> None:
        seq = sequence([1, 2, 3])

        with self.assertRaisesRegex(ValueError, "one entry per sequence"):
            ScheduledBatch([seq], True, ())
        with self.assertRaisesRegex(ValueError, "positive"):
            ScheduledBatch([seq], True, (0,))
        with self.assertRaisesRegex(ValueError, "exactly one token"):
            ScheduledBatch([seq], False, (2,))

        empty = ScheduledBatch([], False, ())
        self.assertEqual(empty.sampled_seqs, [])

    def test_prefill_samples_only_requests_whose_prompt_chunk_finishes(self) -> None:
        finishing = sequence([1, 2, 3])
        partial = sequence([4, 5, 6, 7, 8])
        finishing.num_computed_tokens = 1
        partial.num_computed_tokens = 1

        batch = ScheduledBatch([finishing, partial], True, (2, 2))

        self.assertEqual(batch.sampled_seqs, [finishing])
        self.assertEqual(ScheduledBatch([finishing], False, (1,)).sampled_seqs, [finishing])


class SchedulerChunkedPrefillTests(unittest.TestCase):
    def test_chunk_progress_is_committed_without_intermediate_sampling(self) -> None:
        scheduler = Scheduler(
            scheduler_config(max_num_seqs=1, max_num_batched_tokens=3)
        )
        seq = sequence([10, 11, 12, 13, 14], max_tokens=3)
        scheduler.add(seq)

        first = scheduler.schedule()
        self.assertTrue(first.is_prefill)
        self.assertEqual(first.seqs, [seq])
        self.assertEqual(first.query_lengths, (3,))
        self.assertEqual(first.sampled_seqs, [])
        self.assertEqual(seq.num_scheduled_tokens, 3)
        scheduler.postprocess(first, [])

        self.assertEqual(seq.num_computed_tokens, 3)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(seq.num_scheduled_tokens, 0)
        self.assertEqual(seq.status, SequenceStatus.RUNNING)

        final = scheduler.schedule()
        self.assertTrue(final.is_prefill)
        self.assertEqual(final.query_lengths, (2,))
        self.assertEqual(final.sampled_seqs, [seq])
        scheduler.postprocess(final, [90])

        self.assertEqual(seq.num_computed_tokens, seq.num_prompt_tokens)
        self.assertEqual(seq.completion_token_ids, [90])
        self.assertEqual(final.sampled_seqs, [seq])
        decode = scheduler.schedule()
        self.assertFalse(decode.is_prefill)
        self.assertEqual(decode.seqs, [seq])
        self.assertEqual(decode.query_lengths, (1,))

    def test_token_budget_is_shared_across_different_chunk_lengths(self) -> None:
        scheduler = Scheduler(
            scheduler_config(max_num_seqs=3, max_num_batched_tokens=5)
        )
        short = sequence([1, 2])
        long = sequence([3, 4, 5, 6, 7, 8])
        last = sequence([9, 10, 11])
        for seq in (short, long, last):
            scheduler.add(seq)

        batch = scheduler.schedule()

        self.assertEqual(batch.seqs, [short, long])
        self.assertEqual(batch.query_lengths, (2, 3))
        self.assertEqual(sum(batch.query_lengths), 5)
        self.assertEqual(batch.sampled_seqs, [short])
        self.assertEqual(list(scheduler.waiting), [last])

        scheduler.postprocess(batch, [77])
        next_batch = scheduler.schedule()
        # A partially computed prompt has priority over new admission. It uses
        # the remaining prompt budget before the waiting request is considered.
        self.assertEqual(next_batch.seqs, [long, last])
        self.assertEqual(next_batch.query_lengths, (3, 2))
        self.assertEqual(next_batch.sampled_seqs, [long])

    def test_wrong_sample_count_is_rejected_before_progress_changes(self) -> None:
        scheduler = Scheduler(scheduler_config())
        seq = sequence([1, 2, 3])
        scheduler.add(seq)
        batch = scheduler.schedule()
        table_before = list(seq.block_table)

        with self.assertRaises(ValueError):
            scheduler.postprocess(batch, [])

        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.num_scheduled_tokens, 3)
        self.assertEqual(seq.block_table, table_before)


class SchedulerPrefixCacheTests(unittest.TestCase):
    def test_cached_full_blocks_reduce_the_next_prefill_to_one_token(self) -> None:
        scheduler = Scheduler(
            scheduler_config(
                max_num_seqs=1,
                max_num_batched_tokens=16,
                block_size=2,
                num_kv_blocks=4,
            )
        )
        original = sequence([1, 2, 3, 4, 5], max_tokens=1)
        scheduler.add(original)
        original_batch = scheduler.schedule()
        cached_ids = list(original.block_table[:2])
        scheduler.postprocess(original_batch, [50])

        self.assertTrue(original.is_finished)
        self.assertEqual(scheduler.block_manager.num_cached_blocks, 2)
        # Finished sequences release ownership and clear their own table; the
        # manager still retains the two immutable prefix pages.
        self.assertEqual(original.block_table, [])

        reused = sequence([1, 2, 3, 4, 99], max_tokens=2)
        scheduler.add(reused)
        hit_batch = scheduler.schedule()

        self.assertEqual(reused.num_cached_tokens, 4)
        self.assertEqual(reused.num_computed_tokens, 4)
        self.assertEqual(hit_batch.query_lengths, (1,))
        self.assertEqual(hit_batch.sampled_seqs, [reused])
        self.assertEqual(reused.block_table[:2], cached_ids)
        self.assertEqual(scheduler.block_manager.num_prefix_cache_hits, 2)

    def test_a_partial_prompt_chunk_publishes_only_completed_full_blocks(self) -> None:
        scheduler = Scheduler(
            scheduler_config(
                max_num_seqs=1,
                max_num_batched_tokens=3,
                block_size=2,
            )
        )
        seq = sequence([1, 2, 3, 4, 5, 6, 7], max_tokens=2)
        scheduler.add(seq)
        first = scheduler.schedule()
        scheduler.postprocess(first, [])

        # Three tokens have been computed, so only logical positions 0--1 form
        # a complete cacheable block. Position 2 remains private/incomplete.
        self.assertEqual(seq.num_computed_tokens, 3)
        self.assertEqual(scheduler.block_manager.num_cached_blocks, 1)


class SchedulerDecodePagingTests(unittest.TestCase):
    def _admit_every_request(
        self,
        scheduler: Scheduler,
        seqs: list[Sequence],
    ) -> None:
        for seq in seqs:
            scheduler.add(seq)
        while scheduler.waiting:
            batch = scheduler.schedule()
            self.assertTrue(batch.is_prefill)
            scheduler.postprocess(batch, [100 + seq.seq_id for seq in batch.sampled_seqs])

    def test_fcfs_rotates_decode_cohorts_when_residency_exceeds_batch_cap(self) -> None:
        scheduler = Scheduler(
            scheduler_config(
                max_num_seqs=2,
                max_num_batched_tokens=8,
                num_kv_blocks=30,
                enable_prefix_caching=False,
            )
        )
        seqs = [sequence([index + 1], max_tokens=12) for index in range(5)]
        self._admit_every_request(scheduler, seqs)

        self.assertEqual(len(scheduler.running), 5)
        self.assertEqual(scheduler.block_manager.num_active_blocks, 5)

        seen: set[int] = set()
        for decision in range(len(seqs)):
            batch = scheduler.schedule()
            if decision == 0:
                self.assertEqual(batch.seqs, seqs[:2])
            self.assertFalse(batch.is_prefill)
            self.assertLessEqual(len(batch.seqs), scheduler.max_num_seqs)
            self.assertTrue(all(length == 1 for length in batch.query_lengths))
            seen.update(seq.seq_id for seq in batch.seqs)
            scheduler.postprocess(batch, [200 + decision] * len(batch.seqs))

        # The interface requires bounded FCFS fairness, not one particular
        # cursor or deque-rotation implementation.
        self.assertEqual(seen, {seq.seq_id for seq in seqs})

    def test_decode_postprocess_does_not_revisit_prompt_cache_publication(self) -> None:
        scheduler = Scheduler(
            scheduler_config(
                max_num_seqs=1,
                max_num_batched_tokens=8,
                num_kv_blocks=8,
            )
        )
        seq = sequence([1, 2, 3], max_tokens=3)
        scheduler.add(seq)

        with patch.object(
            scheduler.block_manager,
            "cache_blocks",
            wraps=scheduler.block_manager.cache_blocks,
        ) as cache_blocks, patch.object(
            scheduler.block_manager,
            "record_computed_tokens",
            wraps=scheduler.block_manager.record_computed_tokens,
        ) as record_computed_tokens:
            prefill = scheduler.schedule()
            scheduler.postprocess(prefill, [90])
            cache_blocks.assert_called_once_with(seq)
            record_computed_tokens.assert_called_once_with(seq, 0, 3)
            self.assertEqual(scheduler.block_manager.num_valid_tokens, 3)

            cache_blocks.reset_mock()
            record_computed_tokens.reset_mock()
            decode = scheduler.schedule()
            self.assertFalse(decode.is_prefill)
            scheduler.postprocess(decode, [91])
            cache_blocks.assert_not_called()
            record_computed_tokens.assert_called_once_with(seq, 3, 1)
            self.assertEqual(scheduler.block_manager.num_valid_tokens, 4)

    def test_abort_releases_partial_request_pages_and_is_idempotent(self) -> None:
        scheduler = Scheduler(
            scheduler_config(
                max_num_seqs=1,
                max_num_batched_tokens=2,
                num_kv_blocks=5,
                enable_prefix_caching=False,
            )
        )
        running = sequence([1, 2, 3, 4, 5], max_tokens=3)
        scheduler.add(running)
        batch = scheduler.schedule()

        self.assertEqual(len(running.block_table), 1)
        self.assertEqual(running.num_scheduled_tokens, 2)
        scheduler.abort(running)
        scheduler.abort(running)

        self.assertEqual(running.status, SequenceStatus.FINISHED)
        self.assertEqual(running.finish_reason, "abort")
        self.assertEqual(running.block_table, [])
        self.assertEqual(running.num_scheduled_tokens, 0)
        self.assertEqual(scheduler.block_manager.num_free_blocks, 5)
        self.assertTrue(scheduler.is_finished())
        # Aborting a waiting request never allocated pages in the first place.
        waiting = sequence([8, 9])
        scheduler.add(waiting)
        scheduler.abort(waiting)
        self.assertEqual(scheduler.block_manager.num_free_blocks, 5)


if __name__ == "__main__":
    unittest.main()
