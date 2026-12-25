"""Paged continuous-batching scheduler."""

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from illm.config import Config
from illm.engine.block_manager import PagedKVBlockManager
from illm.engine.sequence import Sequence, SequenceStatus


Phase = Literal["prefill", "decode"]


@dataclass(slots=True, frozen=True)
class ScheduledBatch:
    """Describe one homogeneous model call selected by the scheduler.

    ``query_lengths`` is essential for chunked prefill: different requests may
    contribute different numbers of prompt tokens even though they share one
    packed model call. Decode always uses one query token per request.
    """

    seqs: list[Sequence]
    is_prefill: bool
    query_lengths: tuple[int, ...]
    _sampled_seqs: tuple[Sequence, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.seqs) != len(self.query_lengths):
            raise ValueError("query_lengths must contain one entry per sequence")
        if any(length <= 0 for length in self.query_lengths):
            raise ValueError("scheduled query lengths must be positive")
        if not self.is_prefill and any(length != 1 for length in self.query_lengths):
            raise ValueError("decode contributes exactly one token per request")
        sampled = (
            tuple(self.seqs)
            if not self.is_prefill
            else tuple(
                seq
                for seq, query_length in zip(self.seqs, self.query_lengths)
                if seq.num_computed_tokens + query_length == seq.num_prefill_tokens
            )
        )
        object.__setattr__(self, "_sampled_seqs", sampled)

    @property
    def sampled_seqs(self) -> list[Sequence]:
        """Return requests that produce a sampled token in this model call."""
        return list(self._sampled_seqs)


class Scheduler:
    """Select paged prefill chunks or decode requests and own page lifetimes.

    Selection attaches cached prefixes but allocates no fresh pages. The engine
    helper acquires pages and may preempt before each forward. Under pressure,
    drain surviving requests before readmitting deferred work to avoid thrashing.
    """

    def __init__(self, config: Config):
        if config.num_kv_blocks is None:
            raise ValueError("Config must resolve num_kv_blocks before scheduling")
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.batching_policy = config.batching_policy
        self.eos = config.eos
        self.block_manager = PagedKVBlockManager(
            config.num_kv_blocks,
            block_size=config.block_size,
            enable_prefix_caching=config.enable_prefix_caching,
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.preempted: deque[Sequence] = deque()
        self.draining = False
        self.offload = None

    def is_finished(self) -> bool:
        return not self.waiting and not self.running and not self.preempted

    def preempt(self, seq: Sequence) -> None:
        """Queue/replay wiring for a victim chosen by the engine helper."""
        if seq not in self.running:
            raise RuntimeError("only a running request can be preempted")
        if self.offload is not None:
            self.offload.save(seq)
        self.block_manager.evict(seq)
        self.running.remove(seq)
        seq.status = SequenceStatus.WAITING
        self.preempted.append(seq)
        self.draining = True

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def _ordered(self, seqs: list[Sequence], phase: Phase) -> list[Sequence]:
        if len(seqs) < 2 or self.batching_policy == "fcfs":
            return list(seqs)
        if phase == "prefill":
            return sorted(
                seqs,
                key=lambda seq: (
                    seq.num_prefill_tokens - seq.num_computed_tokens,
                    seq.seq_id,
                ),
            )
        return sorted(seqs, key=lambda seq: (len(seq), seq.seq_id))

    def _schedule_prefill(self) -> ScheduledBatch | None:
        """Select prefill work, splitting long prompts into chunks.

        Attach cached prefixes before selecting query lengths.
        Continue partial running prompts before admitting new ones.
        Bound each chunk by the remaining token budget and respect the
        request limit. During draining, continue resident work but admit no new
        requests. The engine helper handles physical capacity after selection.
        """
        scheduled: list[Sequence] = []
        lengths: list[int] = []
        budget = self.max_num_batched_tokens
        partial: list[Sequence] = []
        for seq in self.running:
            if seq.num_computed_tokens < seq.num_prefill_tokens:
                partial.append(seq)
        candidates = self._ordered(partial, "prefill")
        num_resident = len(candidates)
        if not self.draining:
            candidates = candidates + self._ordered(list(self.waiting), "prefill")
        for index in range(len(candidates)):
            if len(scheduled) >= self.max_num_seqs:
                break
            if budget <= 0:
                break
            seq = candidates[index]
            if index >= num_resident:
                if self.offload is None or not self.offload.restore(seq, self.block_manager):
                    self.block_manager.reuse_prefix(seq)  # new admission
                self.waiting.remove(seq)
                seq.status = SequenceStatus.RUNNING
                self.running.append(seq)
            count = seq.num_prefill_tokens - seq.num_computed_tokens
            if count <= 0:
                continue  # fully restored
            if count > budget:
                count = budget
            seq.num_scheduled_tokens = count
            scheduled.append(seq)
            lengths.append(count)
            budget = budget - count
        if len(scheduled) == 0:
            return None
        return ScheduledBatch(scheduled, True, tuple(lengths))

    def _schedule_decode(self) -> ScheduledBatch | None:
        candidates = [
            seq for seq in self.running if seq.num_computed_tokens >= seq.num_prefill_tokens
        ]
        ordered = self._ordered(candidates, "decode")
        scheduled = ordered[: self.max_num_seqs]
        if not scheduled:
            return None

        # Paging decouples resident capacity from model batch size. FCFS thus
        # needs round-robin cohort rotation once more than one decode batch can
        # remain resident. SJF deliberately recomputes its priority each step.
        if self.batching_policy == "fcfs" and len(candidates) > len(scheduled):
            for seq in scheduled:
                self.running.remove(seq)
                self.running.append(seq)
        for seq in scheduled:
            seq.num_scheduled_tokens = 1
        return ScheduledBatch(scheduled, False, (1,) * len(scheduled))

    def schedule(self) -> ScheduledBatch:
        if not self.running:
            self.draining = False
            self.waiting.extendleft(reversed(self.preempted))
            self.preempted.clear()
        prefill = self._schedule_prefill()
        if prefill is not None:
            return prefill
        decode = self._schedule_decode()
        if decode is not None:
            return decode
        return ScheduledBatch([], False, ())

    def abort(self, seq: Sequence) -> None:
        if seq.status == SequenceStatus.FINISHED:
            return
        if seq in self.waiting:
            self.waiting.remove(seq)
        if seq in self.running:
            self.running.remove(seq)
        if seq in self.preempted:
            self.preempted.remove(seq)
        if self.offload is not None:
            self.offload.drop(seq.seq_id)
        self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = "abort"
        seq.num_scheduled_tokens = 0

    def _append_and_maybe_finish(self, seq: Sequence, token_id: int) -> None:
        seq.append_token(int(token_id))
        if not seq.ignore_eos and token_id in self.eos:
            seq.finish_reason = "stop"
        elif seq.num_completion_tokens >= seq.max_tokens:
            seq.finish_reason = "length"
        else:
            return

        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        self.running.remove(seq)

    def postprocess(self, batch: ScheduledBatch, token_ids: list[int]) -> None:
        """Commit KV progress and append only tokens produced by this batch."""
        # Commit every chunk, sample only prompt endings.
        sampled = batch.sampled_seqs
        if len(sampled) != len(token_ids):
            raise ValueError("the model returned the wrong number of sampled tokens")

        for seq, query_length in zip(batch.seqs, batch.query_lengths):
            start_token = seq.num_computed_tokens
            self.block_manager.record_computed_tokens(
                seq,
                start_token,
                query_length,
            )
            seq.num_computed_tokens += query_length
            seq.num_scheduled_tokens = 0
            if seq.num_computed_tokens > len(seq):
                raise RuntimeError("computed-token count exceeds sequence length")
            # Generated tokens never become prompt-prefix cache entries. The
            # final prefill call has already published every complete prompt
            # block, so revisiting the prompt key chain during decode is both
            # redundant and expensive.
            if batch.is_prefill and self.block_manager.enable_prefix_caching:
                self.block_manager.cache_blocks(seq)

        token_by_id = {
            seq.seq_id: int(token_id) for seq, token_id in zip(sampled, token_ids)
        }
        for seq in sampled:
            self._append_and_maybe_finish(seq, token_by_id[seq.seq_id])
