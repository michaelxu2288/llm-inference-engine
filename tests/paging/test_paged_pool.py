"""Pool and prefix-tree checks."""

import unittest

from illm.engine.paged_block_pool import PagedBlockPool
from illm.engine.prefix_cache import PrefixCache
from illm.engine.sequence import Sequence


class ProvidedPoolTests(unittest.TestCase):
    def test_rejected_write_and_release_leave_pool_unchanged(self):
        pool = PagedBlockPool(3, block_size=2)
        seq = Sequence([1, 2, 3])
        seq.block_table = pool.reserve(2)
        pool.record_computed_tokens(seq, 0, 1)
        seq.num_computed_tokens = 1
        original = list(seq.block_table)
        seq.block_table[1] = seq.block_table[0]
        with self.assertRaises(RuntimeError):
            pool.record_computed_tokens(seq, 1, 2)
        with self.assertRaises(RuntimeError):
            pool.release(seq.block_table)
        self.assertEqual(pool.num_valid_tokens, 1)
        self.assertEqual(pool.peak_num_valid_tokens, 1)
        self.assertEqual(pool.num_active_blocks, 2)
        seq.block_table = original
        pool.record_computed_tokens(seq, 1, 2)
        self.assertEqual(pool.num_valid_tokens, 3)

    def test_publication_guard_rejects_unwritten_or_invalid_progress(self):
        pool = PagedBlockPool(2, block_size=2)
        seq = Sequence([1, 2, 3])
        seq.block_table = pool.reserve(2)
        pool.record_computed_tokens(seq, 0, 1)
        for progress in (3, 4):
            seq.num_computed_tokens = progress
            with self.assertRaises(RuntimeError):
                pool._validate_publication(seq)
        self.assertEqual(pool.num_cached_blocks, 0)
        self.assertEqual(pool.num_valid_tokens, 1)

    def test_reference_and_valid_row_accounting(self):
        pool = PagedBlockPool(4, block_size=2)
        seq = Sequence([1, 2, 3])
        seq.block_table = pool.reserve(2)
        pool.record_computed_tokens(seq, 0, 3)
        seq.num_computed_tokens = 3
        pool._validate_publication(seq)
        cached_id = seq.block_table[0]
        pool.prefix_cache.publish_block(0, (1, 2), cached_id)
        shared = pool.reserve(2, (cached_id,))
        self.assertEqual(pool.num_active_blocks, 3)
        self.assertEqual(pool.num_valid_tokens, 3)
        pool.release(seq.block_table)
        self.assertEqual(pool.num_valid_tokens, 2)
        pool.release(shared)
        self.assertEqual(pool.num_active_blocks, 0)
        self.assertEqual(pool.num_cached_blocks, 1)
        self.assertEqual(pool.num_valid_tokens, 2)
        pool.reserve(4)
        self.assertEqual(pool.num_cache_evictions, 1)
        self.assertEqual(pool.num_valid_tokens, 0)
        self.assertEqual(pool.peak_num_valid_tokens, 3)

    def test_capacity_check_does_not_reserve_or_touch_cache(self):
        pool = PagedBlockPool(2, block_size=2)
        self.assertTrue(pool.can_reserve(2))
        first = pool.reserve(1)
        with self.assertRaises(RuntimeError):
            pool.reserve(2)
        self.assertEqual(pool.num_active_blocks, 1)
        self.assertEqual(pool.num_free_blocks, 1)
        pool.release(first)


class ProvidedPrefixTreeTests(unittest.TestCase):
    def setUp(self):
        self.live = set(range(8))
        self.cache = PrefixCache(2, self.live.__contains__)

    def test_lru_leaf_eviction_exposes_parents_without_mutating_on_probe(self):
        old_parent = self.cache.publish_block(0, (1, 1), 0)
        self.cache.publish_block(old_parent, (2, 2), 1)
        recent_parent = self.cache.publish_block(0, (3, 3), 2)
        recent_leaf = self.cache.publish_block(recent_parent, (4, 4), 3)
        self.live.clear()
        self.cache.touch((0, 1))
        plan = self.cache.plan_eviction(2)
        self.assertEqual(plan, (recent_leaf, recent_parent))
        self.assertEqual(self.cache.lookup_prefix([3, 3, 4, 4], 2), (2, 3))
        self.assertEqual(len(self.cache), 4)
        self.assertEqual(self.cache.commit_eviction(plan), (3, 2))
        self.assertEqual(self.cache.lookup_prefix([1, 1, 2, 2], 2), (0, 1))

    def test_stale_eviction_plan_rechecks_live_owners_and_children(self):
        parent = self.cache.publish_block(0, (1, 2), 0)
        self.live.remove(0)
        plan = self.cache.plan_eviction(1)
        self.live.add(0)
        with self.assertRaises(RuntimeError):
            self.cache.commit_eviction(plan)
        self.live.remove(0)
        self.cache.publish_block(parent, (3, 4), 1)
        with self.assertRaises(RuntimeError):
            self.cache.commit_eviction(plan)
        self.assertEqual(len(self.cache), 2)

    def test_duplicate_publication_returns_canonical_node_without_acquiring(self):
        parent = self.cache.publish_block(0, (1, 2), 0)
        duplicate = self.cache.publish_block(0, (1, 2), 1)
        self.assertEqual(duplicate, parent)
        self.assertIsNone(self.cache.key_for_block(1))
        child = self.cache.publish_block(duplicate, (3, 4), 2)
        self.assertNotEqual(child, parent)
        self.assertEqual(self.cache.lookup_prefix([1, 2, 3, 4], 2), (0, 2))

    def test_planned_hits_are_protected(self):
        self.cache.publish_block(0, (1, 2), 0)
        self.cache.publish_block(0, (3, 4), 1)
        self.live.clear()
        plan = self.cache.plan_eviction(1, (0,))
        self.assertEqual(self.cache.commit_eviction(plan), (1,))
        self.assertIsNone(self.cache.plan_eviction(1, (0,)))
