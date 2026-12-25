"""KV-cache managers: fixed slots (KVBlockManager) and pages (PagedKVBlockManager)."""

from collections import deque

from illm.engine.paged_block_pool import PagedBlockPool
from illm.engine.sequence import Sequence


class KVBlockManager:
    """Track ownership of a fixed number of interchangeable KV-cache slots.

    The scheduler, serving statistics, and evaluator all use this interface.
    Slot selection order is unspecified: any currently free slot may be assigned
    as long as live owners remain unique and released slots can be reused.

    Attributes:
        num_slots: Total number of physical slots managed by this instance.
        free_slot_ids: IDs that do not currently belong to a sequence.
        used_slot_ids: IDs currently owned by live sequences.
    """

    def __init__(self, num_slots: int):
        """Initialize bookkeeping for a fixed number of KV-cache slots.

        Args:
            num_slots: Total physical slot capacity. It must be positive.

        Returns:
            None.

        Raises:
            ValueError: If ``num_slots`` is not positive.

        Side Effects:
            Creates empty ownership state in which all valid slot IDs are free.
        """

        if num_slots <= 0:
            raise ValueError("num_slots must be positive")
        self.num_slots = num_slots
        self.free_slot_ids: deque[int] = deque(range(num_slots))
        self.used_slot_ids: set[int] = set()

    @property
    def num_free_slots(self) -> int:
        """Return the number of slots available for admission.

        Returns:
            Count of physical slots not currently owned by a sequence.

        Side Effects:
            None.
        """

        return len(self.free_slot_ids)

    @property
    def num_used_slots(self) -> int:
        """Return the number of currently allocated slots.

        Returns:
            Count of physical slots owned by live sequences.

        Side Effects:
            None.
        """

        return len(self.used_slot_ids)

    @property
    def utilization(self) -> float:
        """Return the fraction of KV-cache capacity currently allocated.

        Returns:
            ``num_used_slots / num_slots`` as a value in the closed interval
            ``[0.0, 1.0]``.

        Side Effects:
            None.
        """

        return self.num_used_slots / self.num_slots

    def can_allocate(self, seq: Sequence) -> bool:
        """Return whether a sequence can receive one slot without mutation.

        Args:
            seq: Candidate sequence whose current ownership should be checked.

        Returns:
            ``True`` only when at least one slot is free and ``seq.slot_id`` is
            ``None``; otherwise ``False``.

        Side Effects:
            None. Neither manager state nor ``seq`` is changed.
        """

        if seq.slot_id is not None:
            return False
        return len(self.free_slot_ids) > 0

    def allocate(self, seq: Sequence) -> int:
        """Assign any free slot exclusively to one sequence.

        Args:
            seq: Sequence that does not already own a slot.

        Returns:
            The selected free slot ID. The contract does not require a
            particular free-slot selection order.

        Raises:
            RuntimeError: If ``seq`` already owns a slot or no slot is free.

        Side Effects:
            Moves the selected ID from free to used ownership and stores it in
            ``seq.slot_id``.
        """

        if seq.slot_id is not None:
            raise RuntimeError("sequence already owns a kv slot")
        if len(self.free_slot_ids) == 0:
            raise RuntimeError("no free kv slot")

        slot = self.free_slot_ids.popleft()
        self.used_slot_ids.add(slot)
        seq.slot_id = slot
        return slot

    def deallocate(self, seq: Sequence) -> None:
        """Release a sequence's slot for reuse.

        Args:
            seq: Sequence whose current slot should be released.

        Returns:
            None. A sequence with ``slot_id is None`` is already unallocated and
            is accepted as a no-op.

        Raises:
            RuntimeError: If ``seq.slot_id`` is invalid or names a slot that the
                manager does not consider allocated.

        Side Effects:
            Returns an owned slot to the free pool and resets ``seq.slot_id`` to
            ``None``.
        """

        slot = seq.slot_id
        if slot is None:
            return
        if slot not in self.used_slot_ids:
            raise RuntimeError("slot " + str(slot) + " is not allocated")

        self.used_slot_ids.remove(slot)
        self.free_slot_ids.append(slot)
        seq.slot_id = None


class PagedKVBlockManager(PagedBlockPool):
    """Incremental pages, prefix attachment/publication, release.

    The pool owns physical references, validation, telemetry and safe
    eviction APIs. No request reserves future generation or future prompt chunks.
    """

    def can_allocate(self, seq: Sequence, num_tokens: int) -> bool:
        """Read-only check for the next forward's input rows.

        Require 0 < num_tokens <= len(seq) - num_computed_tokens. Compute the
        table size for computed + num_tokens, subtract pages already owned,
        and check only that many fresh pages via can_reserve. No new page is
        needed when the current tail has room. Never consult max_tokens here.
        """
        left = len(seq) - seq.num_computed_tokens
        if num_tokens <= 0 or num_tokens > left:
            raise ValueError("num_tokens is outside the uncomputed token range")
        end = seq.num_computed_tokens + num_tokens
        need = (end + self.block_size - 1) // self.block_size
        extra = need - len(seq.block_table)
        if extra <= 0:
            return True
        return self.can_reserve(extra)

    def allocate(self, seq: Sequence, num_tokens: int) -> None:
        """Append only pages needed for the next forward, preserving old IDs.

        Validate the input range as in can_allocate. reserve(additional) can
        reclaim unused cache leaves, but never preempts a live request. Append
        its result only after success. Leave computed/scheduled progress alone.
        Repeating this call before execution must not acquire extra references.
        """
        left = len(seq) - seq.num_computed_tokens
        if num_tokens <= 0 or num_tokens > left:
            raise ValueError("num_tokens is outside the uncomputed token range")
        end = seq.num_computed_tokens + num_tokens
        need = (end + self.block_size - 1) // self.block_size
        extra = need - len(seq.block_table)
        if extra <= 0:
            return
        fresh = self.reserve(extra)
        seq.block_table.extend(fresh)

    def reuse_prefix(self, seq: Sequence) -> None:
        """Attach resident prefix pages at admission or replay admission.

        Called only with an empty table and zero computed progress. Acquire no
        fresh pages. Limit hits to full original-prompt blocks and leave at
        least one known token before num_prefill_tokens to execute. On replay
        this can reuse an aligned original prompt in full. reserve(H, hits)
        pins H existing pages without allocating any private capacity.

        Set computed progress to the hit length. Set historical cached progress
        only on first admission; call the idempotent _record_admission.
        """
        if seq.block_table or seq.num_computed_tokens:
            raise RuntimeError("prefix attachment requires an uncomputed request")
        if self.enable_prefix_caching:
            limit = min(seq.num_prompt_tokens, seq.num_prefill_tokens - 1)
            limit = limit // self.block_size
            hits = self.prefix_cache.lookup_prefix(seq.prompt_token_ids, limit)
            if len(hits) > 0:
                seq.block_table = self.reserve(len(hits), hits)
                seq.num_computed_tokens = len(hits) * self.block_size
        if not seq.was_admitted:
            seq.num_cached_tokens = seq.num_computed_tokens  # first admission only
        self._record_admission(seq)

    def cache_blocks(self, seq: Sequence) -> None:
        """Publish complete, computed prompt blocks as immutable entries.

        Walk from prefix_cache.ROOT through every complete computed prompt
        block. Call publish_block(parent, block_tokens, physical_id), using its
        returned canonical node as the next parent. Include an aligned final
        prompt block; exclude partial blocks and generated tokens. An existing
        entry wins and a private duplicate may remain until normal release.
        No page-table redirection is required. The guard checks state.
        """
        if not self.enable_prefix_caching:
            return
        self._validate_publication(seq)
        done = min(seq.num_computed_tokens, seq.num_prompt_tokens)
        count = done // self.block_size
        parent = self.prefix_cache.ROOT
        for index in range(count):
            start = index * self.block_size
            tokens = seq.token_ids[start:start + self.block_size]
            block_id = seq.block_table[index]
            parent = self.prefix_cache.publish_block(parent, tokens, block_id)

    def deallocate(self, seq: Sequence) -> None:
        """Release the sequence's references; repeated cleanup is a no-op.

        Call release(seq.block_table), which frees private blocks and retains
        cached ones. Clear block_table and num_scheduled_tokens. Preserve the
        historical num_cached_tokens and num_computed_tokens counts. release
        accepts an empty table and handles validation and all pool counters.
        """
        self.release(seq.block_table)
        seq.block_table = []
        seq.num_scheduled_tokens = 0
