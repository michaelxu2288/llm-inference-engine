"""Per-request state shared by the scheduler, cache manager, and model runner."""

from copy import copy
from enum import Enum, auto
from itertools import count
from typing import overload

from illm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    """Lifecycle state of one generation request."""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    """Store one prompt, its generated tokens, and its KV-cache metadata.

    ``token_ids`` grows as decoding appends sampled tokens. The original prompt
    boundary never moves, so ``prompt_token_ids`` remains immutable from the
    cache manager's point of view.

    Logical token progress is separate from physical cache pages:

    * ``block_table[i]`` is the physical KV block for logical token positions
      ``i * block_size`` through ``(i + 1) * block_size - 1``. The table is
      extended by ``PagedKVBlockManager.allocate`` before each forward, only
      through that forward's last input token.
    * ``num_computed_tokens`` counts leading sequence tokens whose K/V rows are
      already valid. A prefix-cache hit advances this counter without running
      the model.
    * ``num_cached_tokens`` records how many leading prompt tokens were reused
      at admission. It is useful for reporting cache effectiveness and does not
      grow when this request contributes new entries to the cache.
    * ``num_scheduled_tokens`` is the number of new input tokens selected for
      the next model-runner call. It is reset or replaced by the scheduler for
      every call.

    ``slot_id`` remains only for the fixed-slot manager. Paged code uses
    ``block_table`` instead.
    """

    counter = count()

    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams | None = None,
    ) -> None:
        """Create a waiting sequence with no physical KV blocks.

        Args:
            token_ids: Non-empty tokenized prompt. The list is copied so later
                caller mutations cannot change prefix-cache identity.
            sampling_params: Sampling and stopping controls. Defaults to a new
                ``SamplingParams`` instance when omitted.

        Raises:
            ValueError: If the prompt is empty.

        Side Effects:
            Consumes one process-local sequence ID. No KV memory is reserved.
        """
        if not token_ids:
            raise ValueError("prompt must contain at least one token")
        if sampling_params is None:
            sampling_params = SamplingParams()
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)

        # Fixed-slot cache only. Paged cache users leave this field as None.
        self.slot_id: int | None = None

        # Paged-cache ownership and progress.
        self.block_table: list[int] = []
        self.num_computed_tokens = 0
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        # A preempted request replays known tokens through this fixed boundary.
        # Sampling at that boundary produces only the next new completion token.
        self.num_prefill_tokens = self.num_prompt_tokens
        self.was_admitted = False

        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.finish_reason: str | None = None  # "stop" | "length" | "abort"

    def __len__(self) -> int:
        """Return the current prompt-plus-completion token count."""
        return self.num_tokens

    @overload
    def __getitem__(self, key: int) -> int: ...

    @overload
    def __getitem__(self, key: slice) -> list[int]: ...

    def __getitem__(self, key: int | slice) -> int | list[int]:
        """Read current token IDs using normal list indexing or slicing."""
        return self.token_ids[key]

    @property
    def is_finished(self) -> bool:
        """Return whether this request has reached a terminal state."""
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        """Return the number of sampled tokens appended after the prompt."""
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self) -> list[int]:
        """Return a copy of the original prompt token IDs."""
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self) -> list[int]:
        """Return a copy of the generated completion token IDs."""
        return self.token_ids[self.num_prompt_tokens :]

    def append_token(self, token_id: int) -> None:
        """Append one sampled completion token.

        This updates token storage only. Scheduler postprocessing advances
        ``num_computed_tokens`` after a successful model call.
        """
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
