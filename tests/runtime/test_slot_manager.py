import unittest

from illm.engine.block_manager import KVBlockManager
from illm.engine.sequence import Sequence


class KVBlockManagerPublicTests(unittest.TestCase):

    def test_unique_slots_exhaustion_and_reuse(self):
        manager = KVBlockManager(2)
        first, second, third = (Sequence([token]) for token in (1, 2, 3))
        first_slot = manager.allocate(first)
        second_slot = manager.allocate(second)
        self.assertEqual(first.slot_id, first_slot)
        self.assertEqual(second.slot_id, second_slot)
        self.assertEqual({first_slot, second_slot}, {0, 1})
        self.assertFalse(manager.can_allocate(third))
        self.assertEqual(manager.utilization, 1.0)
        with self.assertRaises(RuntimeError):
            manager.allocate(third)

        manager.deallocate(first)
        third_slot = manager.allocate(third)
        self.assertEqual(third.slot_id, third_slot)
        self.assertEqual(third_slot, first_slot)
        self.assertIsNone(first.slot_id)
        self.assertEqual(len({second.slot_id, third.slot_id}), 2)

    def test_double_allocation_rejected_and_empty_release_is_safe(self):
        manager = KVBlockManager(1)
        seq = Sequence([1])
        manager.deallocate(seq)
        manager.allocate(seq)
        with self.assertRaises(RuntimeError):
            manager.allocate(seq)


if __name__ == "__main__":
    unittest.main()
