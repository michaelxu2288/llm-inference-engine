"""Queue-policy regressions expressed through the scheduler API."""

import unittest

from illm.engine.scheduler import Scheduler
from illm.engine.sequence import Sequence, SequenceStatus
from illm.sampling_params import SamplingParams
from tests.runtime.helpers import scheduler_config


def sequence(length: int, max_tokens: int = 8) -> Sequence:
    return Sequence(
        [1] * length,
        SamplingParams(max_tokens=max_tokens, ignore_eos=True),
    )


def make_decode_resident(scheduler: Scheduler, seq: Sequence) -> None:
    """Allocate a request and place it immediately after completed prefill."""

    scheduler.block_manager.reuse_prefix(seq)
    scheduler.block_manager.allocate(seq, seq.num_prompt_tokens)
    seq.num_computed_tokens = seq.num_prompt_tokens
    seq.status = SequenceStatus.RUNNING
    scheduler.running.append(seq)


class SchedulerPublicTests(unittest.TestCase):

    def test_fcfs_and_sjf_prefill_order_is_deterministic(self):
        expected = {
            "fcfs": [8, 2],
            "sjf": [2, 5],
        }
        for policy, lengths in expected.items():
            with self.subTest(policy=policy):
                scheduler = Scheduler(
                    scheduler_config(
                        batching_policy=policy,
                        max_num_seqs=2,
                    )
                )
                for prompt_length in (8, 2, 5):
                    scheduler.add(sequence(prompt_length))

                batch = scheduler.schedule()

                self.assertTrue(batch.is_prefill)
                self.assertEqual(
                    [seq.num_prompt_tokens for seq in batch.seqs],
                    lengths,
                )
                self.assertEqual(batch.query_lengths, tuple(lengths))
                self.assertTrue(
                    all(
                        seq.status == SequenceStatus.RUNNING
                        for seq in batch.seqs
                    )
                )

    def test_sjf_breaks_equal_length_ties_by_sequence_id(self):
        scheduler = Scheduler(
            scheduler_config(batching_policy="sjf", max_num_seqs=2)
        )
        earlier = sequence(4)
        later = sequence(4)
        scheduler.add(later)
        scheduler.add(earlier)

        batch = scheduler.schedule()

        self.assertTrue(batch.is_prefill)
        self.assertEqual(batch.seqs, [earlier, later])

        scheduler = Scheduler(
            scheduler_config(batching_policy="sjf", max_num_seqs=2)
        )
        earlier = sequence(4)
        later = sequence(4)
        for seq in (later, earlier):
            make_decode_resident(scheduler, seq)

        batch = scheduler.schedule()

        self.assertFalse(batch.is_prefill)
        self.assertEqual(batch.seqs, [earlier, later])
        self.assertEqual(batch.query_lengths, (1, 1))

    def test_fcfs_and_sjf_decode_order_is_deterministic(self):
        expected = {
            "fcfs": [8, 2, 5],
            "sjf": [2, 5, 8],
        }
        for policy, lengths in expected.items():
            with self.subTest(policy=policy):
                scheduler = Scheduler(
                    scheduler_config(
                        batching_policy=policy,
                        max_num_seqs=3,
                    )
                )
                seqs = [sequence(length) for length in (8, 2, 5)]
                for seq in seqs:
                    make_decode_resident(scheduler, seq)

                batch = scheduler.schedule()

                self.assertFalse(batch.is_prefill)
                self.assertEqual(
                    [seq.num_prompt_tokens for seq in batch.seqs],
                    lengths,
                )
                self.assertEqual(list(scheduler.running), seqs)

    def test_prefill_selection_does_not_reserve_future_pages(self):
        scheduler = Scheduler(scheduler_config(max_num_seqs=2))
        running = sequence(4)
        make_decode_resident(scheduler, running)
        waiting = sequence(3)
        scheduler.add(waiting)

        batch = scheduler.schedule()

        self.assertTrue(batch.is_prefill)
        self.assertEqual(batch.seqs, [waiting])

        # Generation limits do not reserve pages. Selection of the new prefill
        # leaves physical allocation to the engine's pre-forward helper.
        scheduler = Scheduler(
            scheduler_config(
                max_num_seqs=1,
                block_size=2,
                num_kv_blocks=6,
            )
        )
        running, waiting = sequence(4), sequence(3)
        make_decode_resident(scheduler, running)
        scheduler.add(waiting)

        batch = scheduler.schedule()

        self.assertTrue(batch.is_prefill)
        self.assertEqual(batch.seqs, [waiting])
        self.assertEqual(waiting.block_table, [])
        self.assertEqual(scheduler.block_manager.num_active_blocks, 2)


if __name__ == "__main__":
    unittest.main()
