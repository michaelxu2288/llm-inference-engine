"""Physical references, validation, and telemetry for the paged KV cache.

PagedKVBlockManager chooses reservation sizes, prefix hits, and publication
boundaries. These helpers apply those choices without exposing tree maintenance
or telemetry counters.
"""

from collections.abc import Sequence as BlockIDs
from dataclasses import dataclass

from illm.engine.prefix_cache import PrefixCache
from illm.engine.sequence import Sequence


@dataclass(slots=True)
class _PhysicalBlock:
    ref_count: int = 0
    valid_tokens: int = 0


class PagedBlockPool:
    """Base class. It manages IDs only, never GPU tensors."""

    def __init__(self, num_blocks: int, block_size: int = 16,
                 enable_prefix_caching: bool = True) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self._blocks = [_PhysicalBlock() for _ in range(num_blocks)]
        self._free_block_ids = set(range(num_blocks))
        self.prefix_cache = PrefixCache(block_size, self._is_referenced)
        self._num_active_blocks = 0
        self._num_valid_tokens = 0
        self._peak_num_valid_tokens = 0
        self.num_prefix_cache_hits = 0
        self.num_prefix_cache_hit_requests = 0
        self.num_prefix_cache_hit_tokens = 0
        self.num_requests_admitted = 0
        self.num_prompt_tokens_admitted = 0
        self.num_cache_evictions = 0
        self.num_preemptions = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_block_ids)

    @property
    def num_active_blocks(self) -> int:
        """Unique physical blocks with at least one live request reference."""
        return self._num_active_blocks

    @property
    def num_cached_blocks(self) -> int:
        return len(self.prefix_cache)

    @property
    def num_valid_tokens(self) -> int:
        """Written physical rows, counting shared rows once."""
        return self._num_valid_tokens

    @property
    def peak_num_valid_tokens(self) -> int:
        return self._peak_num_valid_tokens

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    @property
    def utilization(self) -> float:
        return self.num_used_blocks / self.num_blocks

    def _is_referenced(self, block_id: int) -> bool:
        return 0 <= block_id < self.num_blocks and self._blocks[block_id].ref_count > 0

    def _set_valid_tokens(self, block_id: int, count: int) -> None:
        block = self._blocks[block_id]
        self._num_valid_tokens += count - block.valid_tokens
        block.valid_tokens = count
        self._peak_num_valid_tokens = max(self._peak_num_valid_tokens, self._num_valid_tokens)

    def _record_admission(self, seq: Sequence) -> None:
        """Call once after installing the request's page table and hit progress."""
        if seq.was_admitted:
            return
        seq.was_admitted = True
        self.num_requests_admitted += 1
        self.num_prompt_tokens_admitted += seq.num_prompt_tokens
        self.num_prefix_cache_hit_tokens += seq.num_cached_tokens
        self.num_prefix_cache_hits += seq.num_cached_tokens // self.block_size
        if seq.num_cached_tokens:
            self.num_prefix_cache_hit_requests += 1

    def eviction_candidates(self, seqs, protected=()) -> list[Sequence]:
        """Deterministic victims, excluding this forward's pinned rows.

        Selection is read-only. The engine helper chooses whether to preempt.
        Scheduler.preempt calls evict and moves the victim to the replay queue.
        """
        protected_ids = {seq.seq_id for seq in protected}
        return [seq for seq in reversed(list(seqs))
                if seq.block_table and not seq.is_finished
                and seq.seq_id not in protected_ids]

    def evict(self, seq: Sequence) -> None:
        """Active-request eviction; no token is discarded or emitted.

        Release physical references and restart computation over known tokens.
        Cached pages remain reclaimable through the normal leaf-eviction API.
        The scheduler owns queue changes and prevents immediate replay thrashing.
        """
        self.release(seq.block_table)
        seq.block_table = []
        seq.num_computed_tokens = 0
        seq.num_scheduled_tokens = 0
        seq.num_prefill_tokens = len(seq)
        self.num_preemptions += 1

    def _reservation_plan(self, required_blocks: int, shared_ids: BlockIDs[int]):
        if required_blocks <= 0 or len(shared_ids) > required_blocks:
            raise ValueError("invalid reservation size")
        if len(set(shared_ids)) != len(shared_ids) or any(
            self.prefix_cache.key_for_block(block_id) is None for block_id in shared_ids
        ):
            raise RuntimeError("shared IDs must name distinct resident prefix blocks")
        if required_blocks > self.num_blocks:
            return None
        fresh_needed = required_blocks - len(shared_ids)
        return self.prefix_cache.plan_eviction(
            max(0, fresh_needed - self.num_free_blocks), shared_ids
        )

    def can_reserve(self, required_blocks: int, shared_ids: BlockIDs[int] = ()) -> bool:
        """Read-only capacity check, protecting the selected prefix hits."""
        return self._reservation_plan(required_blocks, shared_ids) is not None

    def reserve(self, required_blocks: int, shared_ids: BlockIDs[int] = ()) -> list[int]:
        """Acquire shared blocks plus fresh private capacity atomically.

        Return shared IDs first, followed by fresh IDs. Recompute capacity on
        every call; an earlier can_reserve result does not reserve anything.
        This helper handles eviction, references, LRU touches, and pool counters.
        It does not modify a Sequence or record admission statistics.
        """
        plan = self._reservation_plan(required_blocks, shared_ids)
        if plan is None:
            raise RuntimeError("insufficient KV blocks for request reservation")
        evicted = self.prefix_cache.commit_eviction(plan)
        for block_id in evicted:
            self._set_valid_tokens(block_id, 0)
            self._free_block_ids.add(block_id)
        self.num_cache_evictions += len(evicted)
        fresh = sorted(self._free_block_ids)[:required_blocks - len(shared_ids)]
        self._free_block_ids.difference_update(fresh)
        for block_id in (*shared_ids, *fresh):
            block = self._blocks[block_id]
            if block.ref_count == 0:
                self._num_active_blocks += 1
            block.ref_count += 1
        self.prefix_cache.touch(shared_ids)
        return list(shared_ids) + fresh

    def release(self, block_ids: BlockIDs[int]) -> None:
        """Release one request's references; retain cached blocks at zero refs.

        Empty input is valid. Validate the whole table before releasing any ID.
        The caller clears its Sequence's page table after this returns.
        """
        if len(set(block_ids)) != len(block_ids) or any(
            not self._is_referenced(block_id) for block_id in block_ids
        ):
            raise RuntimeError("invalid or unowned physical block in release")
        for block_id in block_ids:
            block = self._blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._num_active_blocks -= 1
                if self.prefix_cache.key_for_block(block_id) is None:
                    self._set_valid_tokens(block_id, 0)
                    self._free_block_ids.add(block_id)

    def record_computed_tokens(self, seq: Sequence, start_token: int, num_tokens: int) -> None:
        """Post-call validity update; the scheduler advances progress.

        Validate the complete write range before updating physical row counts.
        This rejects holes, overwrites, and invalid or repeated physical IDs.
        """
        if num_tokens <= 0 or start_token != seq.num_computed_tokens:
            raise ValueError("writes must be positive and start at num_computed_tokens")
        end_token = start_token + num_tokens
        if start_token < 0 or end_token > len(seq):
            raise RuntimeError("computed-token range is outside the sequence")
        updates = []
        seen = set()
        position = start_token
        while position < end_token:
            logical_block, offset = divmod(position, self.block_size)
            if logical_block >= len(seq.block_table):
                raise RuntimeError("block table is shorter than the computed range")
            block_id = seq.block_table[logical_block]
            if block_id in seen or not self._is_referenced(block_id):
                raise RuntimeError("invalid, repeated, or unowned physical block")
            if self._blocks[block_id].valid_tokens != offset:
                raise RuntimeError("write would overwrite valid rows or leave a hole")
            block_end = min(end_token, (logical_block + 1) * self.block_size)
            updates.append((block_id, offset + block_end - position))
            seen.add(block_id)
            position = block_end
        for block_id, count in updates:
            self._set_valid_tokens(block_id, count)

    def _validate_publication(self, seq: Sequence) -> None:
        """Guard for the publication loop, without mutation."""
        if not seq.block_table or not 0 <= seq.num_computed_tokens <= len(seq):
            raise RuntimeError("invalid ownership or progress for prefix publication")
        count = min(seq.num_computed_tokens, seq.num_prompt_tokens) // self.block_size
        if count > len(seq.block_table):
            raise RuntimeError("block table is shorter than the computed prompt")
        parent: int | None = self.prefix_cache.ROOT
        seen = set()
        for index in range(count):
            block_id = seq.block_table[index]
            if block_id in seen or not self._is_referenced(block_id):
                raise RuntimeError("invalid, repeated, or unowned publication block")
            if self._blocks[block_id].valid_tokens != self.block_size:
                raise RuntimeError("publication requires a fully computed block")
            start = index * self.block_size
            tokens = seq.prompt_token_ids[start:start + self.block_size]
            key = self.prefix_cache.find_child(parent, tokens) if parent is not None else None
            current = self.prefix_cache.key_for_block(block_id)
            if current is not None and current != key:
                raise RuntimeError("physical block represents a different prefix")
            parent = key
            seen.add(block_id)
