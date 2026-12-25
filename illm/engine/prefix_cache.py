"""Exact-prefix index and LRU leaf maintenance.

This module stores metadata only. Physical references and valid K/V rows belong
to PagedBlockPool. All calls are serialized on the engine thread.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import heapq


@dataclass
class _Entry:
    parent: int
    tokens: tuple[int, ...]
    block_id: int
    children: set[int] = field(default_factory=set)
    last_access: int = 0


class PrefixCache:
    """A tree of exact, full-block prefixes. Node 0 is the root.

    The block manager uses lookup_prefix and publish_block. The physical pool
    uses the other methods to maintain references and reclaim unused cache capacity.
    Node IDs are opaque; they are not physical block IDs.
    """

    ROOT = 0

    def __init__(self, block_size: int, is_referenced: Callable[[int], bool]):
        self.block_size = block_size
        self._is_referenced = is_referenced
        self._entries: dict[int, _Entry] = {}
        self._index: dict[tuple[int, tuple[int, ...]], int] = {}
        self._by_block: dict[int, int] = {}
        self._next_key = 1
        self._clock = 0

    def __len__(self) -> int:
        return len(self._entries)

    def key_for_block(self, block_id: int) -> int | None:
        return self._by_block.get(block_id)

    def find_child(self, parent: int, tokens: Sequence[int]) -> int | None:
        """Read-only exact lookup. Tuple equality resolves hash collisions."""
        return self._index.get((parent, tuple(tokens)))

    def lookup_prefix(self, token_ids: Sequence[int], max_blocks: int) -> tuple[int, ...]:
        """Return physical IDs for the longest cached prefix, without touching LRU.

        The caller chooses max_blocks, including the limit needed to leave a
        final prompt token for execution. Partial token blocks are ignored.
        """
        parent = self.ROOT
        matched = []
        for index in range(min(max_blocks, len(token_ids) // self.block_size)):
            start = index * self.block_size
            key = self.find_child(parent, token_ids[start:start + self.block_size])
            if key is None:
                break
            matched.append(self._entries[key].block_id)
            parent = key
        return tuple(matched)

    def publish_block(self, parent: int, block_tokens: Sequence[int], block_id: int) -> int:
        """Publish a full block and return its canonical tree node ID.

        The caller has validated that this physical block is fully computed.
        An existing exact entry wins: the caller keeps its private duplicate
        until normal release. No request page table or reference is changed.
        Use the returned node as the parent for the next logical prompt block.
        """
        tokens = tuple(block_tokens)
        if len(tokens) != self.block_size:
            raise ValueError("only full token blocks can be published")
        if parent != self.ROOT and parent not in self._entries:
            raise RuntimeError("prefix parent is not resident")
        if not self._is_referenced(block_id):
            raise RuntimeError("published physical block must have a live owner")
        key = self.find_child(parent, tokens)
        previous = self.key_for_block(block_id)
        if previous is not None and previous != key:
            raise RuntimeError("physical block already represents a different prefix")
        if key is None:
            key = self._next_key
            self._next_key += 1
            self._entries[key] = _Entry(parent, tokens, block_id)
            self._index[parent, tokens] = key
            self._by_block[block_id] = key
            if parent != self.ROOT:
                self._entries[parent].children.add(key)
        self.touch((self._entries[key].block_id,))
        return key

    def touch(self, block_ids: Sequence[int]) -> None:
        """Record committed reuse/publication, rather than a feasibility probe."""
        for block_id in block_ids:
            key = self._by_block[block_id]
            self._clock += 1
            self._entries[key].last_access = self._clock

    def plan_eviction(self, count: int, protected_ids: Sequence[int] = ()) -> tuple[int, ...] | None:
        """Plan LRU zero-reference leaf removals without changing the tree.

        Removing a child can expose its parent during the same plan. The result
        contains opaque node IDs. None means insufficient reclaimable capacity.
        """
        if count <= 0:
            return ()
        protected = set(protected_ids)
        child_counts = {key: len(entry.children) for key, entry in self._entries.items()}

        def eligible(key: int) -> bool:
            entry = self._entries[key]
            return (
                child_counts[key] == 0
                and entry.block_id not in protected
                and not self._is_referenced(entry.block_id)
            )

        def priority(key: int) -> tuple[int, int, int]:
            entry = self._entries[key]
            return entry.last_access, entry.block_id, key

        candidates = [priority(key) for key in self._entries if eligible(key)]
        heapq.heapify(candidates)
        planned = []
        while candidates and len(planned) < count:
            _, _, key = heapq.heappop(candidates)
            planned.append(key)
            parent = self._entries[key].parent
            if parent != self.ROOT:
                child_counts[parent] -= 1
                if eligible(parent):
                    heapq.heappush(candidates, priority(parent))
        return tuple(planned) if len(planned) == count else None

    def commit_eviction(self, plan: Sequence[int]) -> tuple[int, ...]:
        """Remove a valid leaf plan and return recycled physical IDs.

        Recheck the complete plan before mutation. A caller may have acquired
        a reference or published a child since planning.
        """
        removed: set[int] = set()
        for key in plan:
            entry = self._entries.get(key)
            if (
                entry is None or key in removed
                or self._is_referenced(entry.block_id)
                or entry.children - removed
            ):
                raise RuntimeError("eviction plan is no longer safe")
            removed.add(key)
        block_ids = []
        for key in plan:
            entry = self._entries.pop(key)
            if entry.parent != self.ROOT:
                self._entries[entry.parent].children.remove(key)
            del self._index[entry.parent, entry.tokens]
            del self._by_block[entry.block_id]
            block_ids.append(entry.block_id)
        return tuple(block_ids)
