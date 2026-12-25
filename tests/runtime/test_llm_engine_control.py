"""Engine lifecycle regressions for the page manager."""

import unittest
from typing import Any, cast

from illm.engine.llm_engine import LLMEngine
from illm.engine.scheduler import ScheduledBatch, Scheduler
from illm.engine.sequence import Sequence, SequenceStatus
from illm.sampling_params import SamplingParams
from tests.runtime.helpers import scheduler_config


class FakeRunner:
    """Return deterministic tokens while recording each model call."""

    def __init__(self):
        self.calls: list[tuple[bool, list[int]]] = []
        self.next_token = 100

    def run(self, batch: ScheduledBatch) -> list[int]:
        sampled = batch.sampled_seqs
        self.calls.append(
            (batch.is_prefill, [seq.seq_id for seq in batch.seqs])
        )
        token_ids = list(
            range(self.next_token, self.next_token + len(sampled))
        )
        self.next_token += len(sampled)
        return token_ids


def make_engine(*, decode_iterations: int = 1) -> Any:
    """Build a CPU-only engine around the real scheduler and a fake runner."""

    config = scheduler_config(
        max_num_seqs=2,
        max_num_batched_tokens=8,
        block_size=2,
        num_kv_blocks=4,
        enable_prefix_caching=False,
    )
    config.max_model_len = 8
    config.decode_iterations = decode_iterations
    engine = cast(Any, object.__new__(LLMEngine))
    engine.config = config
    engine.scheduler = Scheduler(config)
    engine.seqs = {}
    engine.model_runner = FakeRunner()
    engine.exited = False
    return engine


class LLMEngineControlPublicTests(unittest.TestCase):
    def test_retained_decode_cohort_finishes_reuses_and_releases_pages(self):
        engine = make_engine(decode_iterations=3)
        short = Sequence([1], SamplingParams(max_tokens=2, ignore_eos=True))
        long = Sequence([2], SamplingParams(max_tokens=5, ignore_eos=True))
        replacement = Sequence(
            [3],
            SamplingParams(max_tokens=2, ignore_eos=True),
        )
        for seq in (short, long):
            engine.add_seq(seq)

        prefill_outputs, prefill_work = engine.step()
        self.assertEqual(prefill_work, 2)
        self.assertEqual(
            [output.new_token_ids for output in prefill_outputs],
            [[100], [101]],
        )
        released_page = short.block_table[0]
        self.assertEqual(list(engine.scheduler.waiting), [])

        decode_outputs, decode_work = engine.step()
        self.assertEqual(decode_work, -4)
        self.assertEqual(
            [output.new_token_ids for output in decode_outputs],
            [[102], [103, 104, 105]],
        )
        self.assertTrue(decode_outputs[0].finished)
        self.assertFalse(decode_outputs[1].finished)
        self.assertEqual(
            engine.model_runner.calls,
            [
                (True, [short.seq_id, long.seq_id]),
                (False, [short.seq_id, long.seq_id]),
                (False, [long.seq_id]),
                (False, [long.seq_id]),
            ],
        )
        self.assertNotIn(short.seq_id, engine.seqs)
        self.assertEqual(short.block_table, [])
        self.assertEqual(list(engine.scheduler.waiting), [])
        self.assertIn(released_page, long.block_table)

        engine.add_seq(replacement)
        replacement_outputs, replacement_work = engine.step()
        self.assertEqual(replacement_work, 1)
        self.assertEqual(
            [output.new_token_ids for output in replacement_outputs],
            [[106]],
        )
        self.assertTrue(set(replacement.block_table).isdisjoint(long.block_table))
        self.assertEqual(replacement.status, SequenceStatus.RUNNING)

        engine.abort_seq(replacement.seq_id)
        engine.abort_seq(replacement.seq_id)
        self.assertNotIn(replacement.seq_id, engine.seqs)
        self.assertEqual(replacement.status, SequenceStatus.FINISHED)
        self.assertEqual(replacement.finish_reason, "abort")
        self.assertEqual(replacement.block_table, [])
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 2)

        engine.abort_seq(long.seq_id)
        self.assertTrue(engine.is_finished())
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 4)

    def test_add_is_transactional_and_waiting_abort_is_idempotent(self):
        engine = make_engine()
        invalid = Sequence([1, 2], SamplingParams(max_tokens=7))
        with self.assertRaises(ValueError):
            engine.add_seq(invalid)
        self.assertFalse(engine.seqs)
        self.assertFalse(engine.scheduler.waiting)

        seq = Sequence([3], SamplingParams(max_tokens=2))
        engine.add_seq(seq)
        with self.assertRaises(ValueError):
            engine.add_seq(seq)
        self.assertEqual(list(engine.scheduler.waiting), [seq])

        engine.abort_seq(seq.seq_id)
        engine.abort_seq(seq.seq_id)
        self.assertNotIn(seq.seq_id, engine.seqs)
        self.assertEqual(seq.status, SequenceStatus.FINISHED)
        self.assertEqual(seq.finish_reason, "abort")
        self.assertEqual(seq.block_table, [])
        self.assertTrue(engine.is_finished())


if __name__ == "__main__":
    unittest.main()
