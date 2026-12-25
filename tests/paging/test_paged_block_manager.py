"""Incremental ownership and prefix contracts; no model or CUDA required."""

import sys
import unittest

from illm.engine.block_manager import PagedKVBlockManager
from illm.engine.sequence import Sequence
from illm.sampling_params import SamplingParams


def make_seq(tokens, max_tokens=1):
    return Sequence(tokens, SamplingParams(max_tokens=max_tokens, ignore_eos=True))


def allocate_prompt(manager, seq):
    manager.reuse_prefix(seq)
    manager.allocate(seq, seq.num_prefill_tokens - seq.num_computed_tokens)


def compute(manager, seq, count):
    manager.record_computed_tokens(seq, seq.num_computed_tokens, count)
    seq.num_computed_tokens += count


def publish_prompt(manager, seq):
    compute(manager, seq, seq.num_prompt_tokens - seq.num_computed_tokens)
    manager.cache_blocks(seq)


class IncrementalPagingTests(unittest.TestCase):
    def test_first_chunk_does_not_reserve_prompt_or_generation_capacity(self):
        pool = PagedKVBlockManager(2, 4, False)
        seq = make_seq(list(range(100)), max_tokens=1000)
        pool.reuse_prefix(seq)
        self.assertEqual(seq.block_table, [])
        self.assertTrue(pool.can_allocate(seq, 3))
        pool.allocate(seq, 3)
        self.assertEqual(len(seq.block_table), 1)
        self.assertEqual(pool.num_free_blocks, 1)
        self.assertEqual(seq.num_computed_tokens, 0)

    def test_tail_fill_then_page_boundary_and_idempotent_preparation(self):
        pool = PagedKVBlockManager(3, 4, False)
        seq = make_seq([1, 2, 3], max_tokens=10)
        allocate_prompt(pool, seq)
        compute(pool, seq, 3)
        first = list(seq.block_table)
        seq.append_token(4)
        pool.allocate(seq, 1)
        self.assertEqual(seq.block_table, first)
        compute(pool, seq, 1)
        seq.append_token(5)
        pool.allocate(seq, 1)
        grown = list(seq.block_table)
        pool.allocate(seq, 1)
        self.assertEqual(seq.block_table, grown)
        self.assertEqual(grown[:1], first)
        self.assertEqual(len(set(grown)), 2)
        self.assertEqual(pool.num_active_blocks, 2)
        pool.deallocate(seq)
        pool.deallocate(seq)
        self.assertEqual(pool.num_free_blocks, 3)
        self.assertEqual(pool.num_valid_tokens, 0)

    def test_failed_growth_is_atomic_and_does_not_preempt(self):
        pool = PagedKVBlockManager(2, 2, False)
        a, b = make_seq([1, 2], 5), make_seq([3, 4], 5)
        for seq in (a, b):
            allocate_prompt(pool, seq)
            compute(pool, seq, 2)
            seq.append_token(9)
        before = (list(a.block_table), list(b.block_table), pool.num_valid_tokens)
        self.assertFalse(pool.can_allocate(a, 1))
        with self.assertRaises(RuntimeError):
            pool.allocate(a, 1)
        self.assertEqual((a.block_table, b.block_table, pool.num_valid_tokens), before)
        self.assertEqual(pool.num_preemptions, 0)

    def test_capacity_probe_is_read_only_and_is_rechecked(self):
        pool = PagedKVBlockManager(2, 2, False)
        a, b = make_seq([1, 2, 3]), make_seq([9])
        self.assertTrue(pool.can_allocate(a, 3))
        self.assertEqual(pool.num_requests_admitted, 0)
        self.assertEqual(a.block_table, [])
        allocate_prompt(pool, b)
        with self.assertRaises(RuntimeError):
            pool.allocate(a, 3)
        self.assertEqual(a.block_table, [])
        self.assertEqual(pool.num_active_blocks, 1)

    def test_fragmented_recycled_pages_remain_unique(self):
        pool = PagedKVBlockManager(6, 2, False)
        seqs = [make_seq([i, i]) for i in range(6)]
        for seq in seqs:
            allocate_prompt(pool, seq)
        available = {seqs[i].block_table[0] for i in (1, 3, 5)}
        for i in (1, 3, 5):
            pool.deallocate(seqs[i])
        fresh = make_seq([9] * 5)
        allocate_prompt(pool, fresh)
        self.assertEqual(set(fresh.block_table), available)
        self.assertEqual(len(fresh.block_table), 3)

    def test_invalid_ranges_leave_ownership_unchanged(self):
        pool = PagedKVBlockManager(4, 2, False)
        seq = make_seq([1, 2])
        for count in (0, -1, 3):
            with self.assertRaises(ValueError):
                pool.can_allocate(seq, count)
            with self.assertRaises(ValueError):
                pool.allocate(seq, count)
        self.assertEqual(pool.num_free_blocks, 4)


class PrefixPagingTests(unittest.TestCase):
    def test_reuse_pins_existing_pages_without_private_reservation(self):
        pool = PagedKVBlockManager(6, 2)
        a = make_seq([1, 2, 3, 4, 5])
        allocate_prompt(pool, a)
        publish_prompt(pool, a)
        cached = a.block_table[:2]
        pool.deallocate(a)
        b = make_seq([1, 2, 3, 4, 99], 1000)
        free = pool.num_free_blocks
        pool.reuse_prefix(b)
        self.assertEqual(b.block_table, cached)
        self.assertEqual(pool.num_free_blocks, free)
        self.assertEqual(b.num_cached_tokens, 4)
        self.assertEqual(b.num_computed_tokens, 4)
        pool.allocate(b, 1)
        self.assertEqual(len(b.block_table), 3)
        self.assertEqual(pool.num_prefix_cache_hit_tokens, 4)

    def test_aligned_prompt_publication_and_lookup_cap(self):
        pool = PagedKVBlockManager(8, 2)
        a = make_seq([1, 2, 3, 4])
        allocate_prompt(pool, a)
        publish_prompt(pool, a)
        pool.deallocate(a)
        self.assertEqual(pool.num_cached_blocks, 2)
        for tokens, expected in (([1, 2, 3, 4], 2), ([1, 2, 3, 4, 5], 4)):
            b = make_seq(tokens)
            pool.reuse_prefix(b)
            self.assertEqual(b.num_cached_tokens, expected)
            pool.deallocate(b)

    def test_exact_prefix_identity_and_python_hash_collisions(self):
        modulus = sys.hash_info.modulus
        self.assertEqual(hash((0, 0)), hash((modulus, modulus)))
        pool = PagedKVBlockManager(12, 2)
        ids = []
        for parent in (0, modulus, 1):
            a = make_seq([parent, parent, 9, 9, 5])
            allocate_prompt(pool, a)
            publish_prompt(pool, a)
            ids.append(a.block_table[:2])
            pool.deallocate(a)
        for index, parent in enumerate((0, modulus, 1)):
            b = make_seq([parent, parent, 9, 9, 7])
            pool.reuse_prefix(b)
            self.assertEqual(b.block_table, ids[index])
            pool.deallocate(b)
        self.assertEqual(len({page for pair in ids for page in pair}), 6)

    def test_partial_publication_excludes_unwritten_and_generated_rows(self):
        pool = PagedKVBlockManager(8, 2)
        a = make_seq([1, 2, 3, 4, 5], 4)
        pool.reuse_prefix(a)
        pool.allocate(a, 3)
        compute(pool, a, 3)
        pool.cache_blocks(a)
        self.assertEqual(pool.num_cached_blocks, 1)
        pool.allocate(a, 2)
        compute(pool, a, 2)
        a.append_token(6)
        pool.allocate(a, 1)
        compute(pool, a, 1)
        pool.cache_blocks(a)
        self.assertEqual(pool.num_cached_blocks, 2)

    def test_duplicate_publication_retains_private_rows_until_release(self):
        pool = PagedKVBlockManager(6, 2)
        a, b = make_seq([1, 2, 3]), make_seq([1, 2, 4])
        for seq in (a, b):
            allocate_prompt(pool, seq)
        for seq in (a, b):
            publish_prompt(pool, seq)
        self.assertNotEqual(a.block_table[0], b.block_table[0])
        self.assertEqual(pool.num_valid_tokens, 6)
        c = make_seq([1, 2, 9])
        pool.reuse_prefix(c)
        self.assertEqual(c.block_table[0], a.block_table[0])
        for seq in (a, b, c):
            pool.deallocate(seq)
        self.assertEqual(pool.num_valid_tokens, 2)
        self.assertEqual(pool.num_active_blocks, 0)

    def test_private_duplicate_republishes_after_canonical_eviction(self):
        pool = PagedKVBlockManager(4, 2)
        a, b = make_seq([1, 2, 3, 4, 5]), make_seq([1, 2, 3, 4, 6])
        for seq in (a, b):
            pool.reuse_prefix(seq)
            pool.allocate(seq, 2)
            compute(pool, seq, 2)
        pool.cache_blocks(a)
        pool.cache_blocks(b)
        pool.deallocate(a)
        c = make_seq([99] * 5)
        allocate_prompt(pool, c)
        self.assertEqual(pool.num_cache_evictions, 1)
        pool.deallocate(c)
        pool.allocate(b, 2)
        compute(pool, b, 2)
        pool.cache_blocks(b)
        pool.deallocate(b)
        d = make_seq([1, 2, 3, 4, 7])
        pool.reuse_prefix(d)
        self.assertEqual(d.num_cached_tokens, 4)

    def test_growth_reclaims_unused_leaves_but_preserves_live_hits(self):
        pool = PagedKVBlockManager(6, 2)
        old = make_seq([1, 1, 2, 2, 3])
        allocate_prompt(pool, old)
        publish_prompt(pool, old)
        old_ids = old.block_table[:2]
        pool.deallocate(old)
        recent = make_seq([4, 4, 5, 5, 6])
        allocate_prompt(pool, recent)
        publish_prompt(pool, recent)
        pool.deallocate(recent)
        hit = make_seq([1, 1, 2, 2, 7])
        pool.reuse_prefix(hit)
        newcomer = make_seq([9] * 7)
        allocate_prompt(pool, newcomer)
        self.assertEqual(hit.block_table, old_ids)
        self.assertEqual(pool.num_cache_evictions, 2)
        self.assertEqual(pool.num_active_blocks, 6)

    def test_disabled_cache_and_admission_statistics(self):
        pool = PagedKVBlockManager(4, 2, False)
        a = make_seq([1, 2, 3], 10)
        allocate_prompt(pool, a)
        publish_prompt(pool, a)
        self.assertEqual(pool.num_cached_blocks, 0)
        a.append_token(9)
        pool.evict(a)
        pool.reuse_prefix(a)
        self.assertEqual(pool.num_requests_admitted, 1)
        self.assertEqual(pool.num_prompt_tokens_admitted, 3)
        self.assertEqual(a.num_computed_tokens, 0)
        self.assertEqual(a.token_ids, [1, 2, 3, 9])
        self.assertEqual(a.num_prefill_tokens, 4)
