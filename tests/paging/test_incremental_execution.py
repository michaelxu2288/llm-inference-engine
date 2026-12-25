"""Exercise real scheduling/allocation/replay with a physical-row model oracle."""

import random
import unittest

from tests.paging.test_engine import make_engine, sequence


def next_token(history):
    return (sum((i + 1) * token for i, token in enumerate(history)) % 1009) + 10


class RowCheckingRunner:
    """Cache exact causal histories, so stale, missing or shared writes fail."""

    def __init__(self, engine):
        self.engine = engine
        self.rows = {}
        self.calls = []

    def run(self, batch):
        manager = self.engine.scheduler.block_manager
        destinations = set()
        for seq, count in zip(batch.seqs, batch.query_lengths):
            start, end = seq.num_computed_tokens, seq.num_computed_tokens + count
            assert seq.num_scheduled_tokens == count
            assert len(seq.block_table) == (end + manager.block_size - 1) // manager.block_size
            assert len(set(seq.block_table)) == len(seq.block_table)
            for position in range(end):
                page = seq.block_table[position // manager.block_size]
                assert 0 <= page < manager.num_blocks
                address = (page, position % manager.block_size)
                expected = tuple(seq.token_ids[:position + 1])
                if position >= start:
                    assert address not in destinations, "two requests write the same row"
                    destinations.add(address)
                    self.rows[address] = expected
                assert self.rows.get(address) == expected, "missing or stale causal history"
        self.calls.append((batch.is_prefill, [(s.seq_id, s.num_computed_tokens, q)
                                            for s, q in zip(batch.seqs, batch.query_lengths)]))
        return [next_token(seq.token_ids) for seq in batch.sampled_seqs]


def checked_engine(**kwargs):
    engine = make_engine(**kwargs)
    engine.model_runner = RowCheckingRunner(engine)
    return engine


def drain(test, engine, seqs, emitted=None, limit=500):
    emitted = emitted if emitted is not None else {s.seq_id: [] for s in seqs}
    finished = []
    for _ in range(limit):
        if engine.is_finished():
            break
        outputs, work = engine.step()
        test.assertNotEqual(work, 0)
        for out in outputs:
            emitted[out.seq_id].extend(out.new_token_ids)
            if out.finished:
                finished.append(out.seq_id)
    test.assertTrue(engine.is_finished(), "allocation/replay failed to make bounded progress")
    for seq in seqs:
        expected = list(seq.prompt_token_ids)
        for _ in range(seq.max_tokens):
            expected.append(next_token(expected))
        test.assertEqual(seq.token_ids, expected)
        test.assertEqual(emitted[seq.seq_id], expected[seq.num_prompt_tokens:])
        test.assertEqual(finished.count(seq.seq_id), 1)
    test.assertEqual(engine.scheduler.block_manager.num_active_blocks, 0)
    test.assertEqual(engine.seqs, {})


class IncrementalExecutionTests(unittest.TestCase):
    def test_retained_decode_allocates_at_each_boundary_and_replays_once(self):
        engine = checked_engine(num_kv_blocks=4, block_size=2,
                                max_num_batched_tokens=32, decode_iterations=4,
                                enable_prefix_caching=False)
        seqs = [sequence([i, i + 1], max_tokens=6) for i in (1, 10)]
        for seq in seqs:
            engine.add_seq(seq)
        emitted = {s.seq_id: [] for s in seqs}
        for _ in range(2):
            outputs, _ = engine.step()
            for out in outputs:
                emitted[out.seq_id].extend(out.new_token_ids)
        self.assertEqual(engine.scheduler.block_manager.num_preemptions, 1)
        self.assertEqual(len(engine.scheduler.preempted), 1)
        victim = engine.scheduler.preempted[0]
        self.assertGreater(victim.num_completion_tokens, 1)
        self.assertEqual(victim.num_prefill_tokens, len(victim))
        self.assertEqual(victim.block_table, [])
        drain(self, engine, seqs, emitted)
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 4)
        self.assertEqual(engine.scheduler.block_manager.num_requests_admitted, 2)

    def test_selection_allocates_nothing_and_preforward_can_defer_current_row(self):
        engine = checked_engine(num_kv_blocks=3, block_size=2,
                                max_num_batched_tokens=32, enable_prefix_caching=False)
        seqs = [sequence([i] * 4, max_tokens=2) for i in (1, 2)]
        for seq in seqs:
            engine.add_seq(seq)
        selected = engine.scheduler.schedule()
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 3)
        executable = engine._allocate_batch(selected)
        self.assertEqual(executable.seqs, seqs[:1])
        self.assertEqual(executable.query_lengths, (4,))
        self.assertEqual(list(engine.scheduler.preempted), seqs[1:])
        self.assertEqual(seqs[1].num_scheduled_tokens, 0)
        # Put selection back into the normal execution path without committing KV.
        seqs[0].num_scheduled_tokens = 0
        drain(self, engine, seqs)

    def test_cancel_deferred_request_releases_registry_and_replay_queue(self):
        engine = checked_engine(num_kv_blocks=3, block_size=2,
                                max_num_batched_tokens=32, enable_prefix_caching=False)
        seqs = [sequence([i] * 4, max_tokens=2) for i in (1, 2)]
        for seq in seqs:
            engine.add_seq(seq)
        engine.step()
        victim = engine.scheduler.preempted[0]
        engine.abort_seq(victim.seq_id)
        engine.abort_seq(victim.seq_id)
        self.assertEqual(victim.finish_reason, "abort")
        self.assertNotIn(victim.seq_id, engine.seqs)
        self.assertFalse(engine.scheduler.preempted)
        engine.abort_seq(seqs[0].seq_id)
        self.assertTrue(engine.is_finished())
        self.assertEqual(engine.scheduler.block_manager.num_free_blocks, 3)


class ChunkReplayTests(unittest.TestCase):
    def test_partial_prompts_prefix_hits_and_pressure_complete_under_both_policies(self):
        for caching in (False, True):
            for policy in ("fcfs", "sjf"):
                with self.subTest(caching=caching, policy=policy):
                    engine = checked_engine(num_kv_blocks=7, block_size=2,
                                            max_num_batched_tokens=3, max_num_seqs=3,
                                            decode_iterations=3, enable_prefix_caching=caching)
                    engine.scheduler.batching_policy = policy
                    rng = random.Random(498)
                    seqs = [sequence([1, 2, 3, 4] + [i + 10] * rng.randint(0, 3),
                                     max_tokens=rng.randint(4, 8)) for i in range(12)]
                    for seq in seqs:
                        engine.add_seq(seq)
                    drain(self, engine, seqs)
                    pool = engine.scheduler.block_manager
                    self.assertGreater(pool.num_preemptions, 0)
                    self.assertEqual(pool.num_requests_admitted, len(seqs))
                    if caching:
                        self.assertGreater(pool.num_prefix_cache_hit_tokens, 0)

    def test_replay_reuses_aligned_original_prompt_without_reemitting_output(self):
        engine = checked_engine(num_kv_blocks=8, max_num_batched_tokens=3)
        seq = sequence([1, 2, 3, 4], max_tokens=5)
        engine.add_seq(seq)
        emitted = {seq.seq_id: []}
        for _ in range(3):
            outputs, _ = engine.step()
            for out in outputs:
                emitted[out.seq_id].extend(out.new_token_ids)
        original = list(seq.token_ids)
        engine.scheduler.preempt(seq)
        batch = engine.scheduler.schedule()
        self.assertEqual(seq.num_computed_tokens, 4)
        self.assertEqual(seq.num_prefill_tokens, len(original))
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(batch.query_lengths, (len(original) - 4,))
        drain(self, engine, [seq], emitted)
