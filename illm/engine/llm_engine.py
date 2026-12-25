"""Synchronous engine loop shared by offline and online inference."""

import atexit
from dataclasses import dataclass, fields
from time import perf_counter
from typing import TypedDict

from tqdm.auto import tqdm
from transformers import AutoTokenizer, GenerationConfig

from illm.config import Config
from illm.engine.kv_offload import KVOffloadStore
from illm.engine.model_runner import ModelRunner
from illm.engine.scheduler import ScheduledBatch, Scheduler
from illm.engine.sequence import Sequence
from illm.sampling_params import SamplingParams


@dataclass
class RequestOutput:
    """Describe the changes to one request made by a single engine step.

    The engine creates these records only for requests whose model calls ran.
    :meth:`LLMEngine.abort_seq` performs cancellation cleanup and returns no
    ``RequestOutput``.

    Attributes:
        seq_id: Stable identifier of the request that produced the update.
        new_token_ids: Completion tokens appended during this engine step. A
            retained decode cohort may append more than one token when
            ``decode_iterations`` is greater than one.
        finished: Whether the request reached a terminal state during the
            step.
        finish_reason: ``"stop"`` or ``"length"`` for a request that
            finished during this step; otherwise ``None``.
    """

    seq_id: int
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None


class CompletionOutput(TypedDict):
    """Represent one completed offline generation result.

    Attributes:
        text: Decoded completion text, excluding the prompt.
        token_ids: Completion token IDs in generation order, excluding the
            prompt tokens.
    """

    text: str
    token_ids: list[int]


def _eos_ids(model: str, tokenizer) -> set[int]:
    """Collect every end-of-sequence token advertised by the checkpoint.

    Args:
        model: Local model directory passed to ``GenerationConfig``.
        tokenizer: Loaded tokenizer whose primary ``eos_token_id`` is always
            considered when present.

    Returns:
        The union of the tokenizer EOS token and the one or more EOS tokens in
        the generation configuration. If the generation configuration cannot
        be loaded, returns the tokenizer-derived set.

    Side Effects:
        Reads generation-configuration files through Transformers. This helper
        does not mutate the tokenizer or model directory.
    """
    ids = set() if tokenizer.eos_token_id is None else {tokenizer.eos_token_id}
    try:
        eos = GenerationConfig.from_pretrained(model).eos_token_id
    except Exception:
        return ids
    if not eos:
        return ids
    return ids | ({eos} if isinstance(eos, int) else set(eos))


class LLMEngine:
    """Run the synchronous request lifecycle for offline and online callers.

    The engine owns model execution, tokenization, scheduling, and the live
    sequence registry. Calls that mutate it are expected to be serialized on
    one engine thread. ``add_seq``, ``abort_seq``, and ``step`` form the
    engine control surface shared by online serving and offline
    generation. ``add_request`` and ``generate`` are
    for offline inference: they construct requests and repeatedly step the
    engine until a group of requests completes.

    Attributes:
        model_runner: GPU model runner while the engine is active, or ``None``
            after ``exit``.
        tokenizer: Fast tokenizer loaded from the configured local checkpoint.
        config: Validated engine and model configuration.
        scheduler: Owner of the waiting/running queues and KV-page lifecycle.
        seqs: Live sequences indexed by their stable sequence IDs.
        exited: Whether shutdown has already begun.
    """

    def __init__(self, model, **kwargs):
        """Initialize model execution, tokenization, and scheduling state.

        Args:
            model: Local Qwen3 or Qwen3-MoE checkpoint directory.
            **kwargs: Configuration overrides whose names are initializer
                fields of ``Config``. Other keyword arguments are ignored for
                compatibility with higher-level wrappers.

        Returns:
            None.

        Raises:
            ValueError: If the model path or an engine limit/policy is invalid.
            TypeError: If checkpoint metadata contains an unsupported model
                dtype or another invalid value required during initialization.
            OSError: If model or tokenizer files cannot be loaded.
            RuntimeError: If model loading, CUDA setup, or paged KV-cache
                initialization fails.

        Side Effects:
            Loads model weights and a tokenizer, allocates the paged KV
            cache on CUDA, creates empty scheduler state, and registers
            ``exit`` with ``atexit``.
        """
        self.model_runner: ModelRunner | None = None
        config_fields = {field.name for field in fields(Config) if field.init}
        config_kwargs = {key: value for key, value in kwargs.items() if key in config_fields}
        config = Config(model, **config_kwargs)
        self.model_runner = ModelRunner(config)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = _eos_ids(config.model, self.tokenizer)
        self.config = config
        self.scheduler = Scheduler(config)
        if config.kv_offload:
            if config.pipeline_stages > 1:
                raise ValueError("kv_offload needs one GPU")
            self.scheduler.offload = KVOffloadStore(
                self.model_runner.kv_cache, config.block_size, 64 * 2 ** 30,
            )
        self.seqs: dict[int, Sequence] = {}
        self.exited = False
        atexit.register(self.exit)

    def exit(self):
        """Shut down model execution once and release the runner reference.

        Returns:
            None.

        Raises:
            RuntimeError: If CUDA reports an error while the model runner waits
                for outstanding work to finish.

        Side Effects:
            Marks the engine exited, synchronizes outstanding model work on the
            first call, and clears ``model_runner``. Later calls are no-ops.
        """
        if self.exited:
            return
        self.exited = True
        if self.config.kv_offload:
            print("[offload]", self.scheduler.offload.stats)
        if self.config.expert_devices == 2:
            print("[expert]", self.model_runner.expert_rows())
        if self.model_runner is not None:
            self.model_runner.exit()
        self.model_runner = None

    def _require_model_runner(self) -> ModelRunner:
        """Return the active model runner or reject use after shutdown.

        Returns:
            The model runner owned by this engine.

        Raises:
            RuntimeError: If ``exit`` has cleared the runner.

        Side Effects:
            None.
        """
        if self.model_runner is None:
            raise RuntimeError("engine has exited")
        return self.model_runner

    @property
    def max_model_len(self) -> int:
        """Return the logical prompt-plus-completion token limit.

        Returns:
            The configured maximum sequence length in tokens.

        Side Effects:
            None.
        """
        return self.config.max_model_len

    @property
    def num_kv_blocks(self) -> int:
        """Return the physical KV-page capacity exposed to callers.

        Returns:
            The configured number of equally sized physical cache blocks.

        Side Effects:
            None.
        """
        num_kv_blocks = self.config.num_kv_blocks
        if num_kv_blocks is None:
            raise RuntimeError("Config did not resolve num_kv_blocks")
        return num_kv_blocks

    def _validate_sequence(self, seq: Sequence) -> None:
        """Check that a whole prompt and its completion fit engine limits.

        Args:
            seq: Newly created sequence to validate before enqueueing.

        Returns:
            None.

        Raises:
            ValueError: If the requested total length exceeds
                ``max_model_len`` or one request cannot fit in the physical
                page pool even when it is otherwise empty.

        Side Effects:
            None. Validation does not enqueue or modify ``seq``.
        """
        total = seq.num_prompt_tokens + seq.max_tokens
        if total > self.max_model_len:
            raise ValueError(
                f"prompt + max_tokens = {total} exceeds max_model_len {self.max_model_len}"
            )
        kv_input_tokens = total - 1
        required_blocks = (
            kv_input_tokens + self.config.block_size - 1
        ) // self.config.block_size
        if required_blocks > self.num_kv_blocks:
            raise ValueError(
                f"request needs {required_blocks} KV blocks, but the cache has "
                f"only {self.num_kv_blocks}"
            )

    # These methods and Scheduler/manager state are called from one thread only.
    def add_seq(self, seq: Sequence) -> None:
        """Validate and enqueue a sequence that is not already live.

        Args:
            seq: New waiting sequence with a unique ``seq_id`` and no KV pages.

        Returns:
            None.

        Raises:
            ValueError: If the request exceeds a model-length or physical-page
                capacity limit, or another live sequence already has the same
                ID.

        Side Effects:
            Adds ``seq`` to the live-sequence registry and appends it to the
            scheduler's waiting queue. It does not allocate KV pages or run
            the model.
        """
        self._validate_sequence(seq)
        if seq.seq_id in self.seqs:
            raise ValueError(f"duplicate sequence id: {seq.seq_id}")
        self.seqs[seq.seq_id] = seq
        self.scheduler.add(seq)

    def abort_seq(self, seq_id: int) -> None:
        """Cancel a known request; treat an unknown ID as an idempotent no-op.

        Args:
            seq_id: Stable identifier returned by ``add_request``.

        Returns:
            None.

        Raises:
            RuntimeError: If scheduler and KV-page ownership state are
                inconsistent while cleaning up a known request.

        Side Effects:
            Removes a known sequence from the live registry and scheduler
            queues, marks it aborted, and releases its KV pages if allocated.
            An unknown ID changes nothing.
        """
        seq = self.seqs.pop(seq_id, None)
        if seq is not None:
            self.scheduler.abort(seq)

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> int:
        """Convert one offline prompt into a sequence and enqueue it for prefill.

        This convenience method is used by :meth:`generate`. Online
        serving constructs a :class:`Sequence` before crossing the engine-thread
        boundary and submits it through :meth:`add_seq` instead.

        Args:
            prompt: Prompt text to tokenize, or an existing list of token IDs.
            sampling_params: Temperature, completion limit, and EOS behavior
                for this request.

        Returns:
            The new sequence ID used by later step outputs and cancellation.

        Raises:
            ValueError: If the prompt is empty, tokenization yields no tokens,
                the request exceeds an engine limit, or its sequence ID
                collides with a live request.
            TypeError: If ``prompt`` or ``sampling_params`` does not satisfy the
                declared interface.

        Side Effects:
            Tokenizes text when needed, creates a ``Sequence``, stores it in the
            live registry, and appends it to the scheduler's waiting queue.
        """
        token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
        seq = Sequence(token_ids, sampling_params)
        self.add_seq(seq)
        return seq.seq_id

    def _allocate_batch(self, batch: ScheduledBatch) -> ScheduledBatch:
        """Acquire input pages and evict before a forward.

        Process requests in batch order. Keep already accepted requests pinned.
        While can_allocate(seq, q) is false, use eviction_candidates on running
        requests excluding the accepted requests and seq; call scheduler.preempt
        on a victim and retry. If only protected pages remain, defer seq itself.
        Skip requests already preempted earlier in this call. Allocate before
        accepting a row. Return a new ScheduledBatch with matching query lengths.

        The pool reclaims unused cached leaves inside reserve. The scheduler's
        preempt method releases active ownership and arranges lossless replay.
        A single valid request fits the pool, so an empty accepted batch signals
        an invalid configuration or allocator bug. No GPU tensor allocation here.
        """
        scheduler = self.scheduler
        manager = scheduler.block_manager
        for attempt in range(2):
            accepted: list[Sequence] = []
            lengths: list[int] = []
            for index in range(len(batch.seqs)):
                seq = batch.seqs[index]
                count = batch.query_lengths[index]
                if seq not in scheduler.running:
                    continue  # already preempted
                fits = manager.can_allocate(seq, count)
                while not fits:
                    protected = accepted + [seq]
                    victims = manager.eviction_candidates(scheduler.running, protected)
                    if len(victims) == 0:
                        break
                    scheduler.preempt(victims[0])
                    fits = manager.can_allocate(seq, count)
                if not fits:
                    scheduler.preempt(seq)  # defer this row
                    continue
                manager.allocate(seq, count)
                accepted.append(seq)
                lengths.append(count)
            if len(accepted) > 0:
                return ScheduledBatch(accepted, batch.is_prefill, tuple(lengths))
            if not batch.is_prefill:
                return ScheduledBatch([], False, ())  # cohort fully deferred
            if attempt == 0:
                batch = scheduler.schedule()  # pages are free now
        raise RuntimeError("no scheduled request could acquire its KV pages")

    def step(self) -> tuple[list[RequestOutput], int]:
        """Run one scheduled prefill or up to ``decode_iterations`` decode calls.

        A prefill decision executes once. A decode decision may reuse its
        original cohort for several one-token forwards, dropping finished
        members without backfilling them before the next scheduling decision.

        Returns:
            A pair ``(outputs, work_count)``. ``outputs`` contains one delta for
            each sequence selected by the scheduling decision. ``work_count``
            is positive for the number of prompt tokens processed by prefill,
            negative for the number of active decode rows processed across all
            retained iterations, and zero only when the engine is idle.

        Raises:
            RuntimeError: If the scheduler reports pending work but returns no
                batch, the engine has exited, model execution fails, or KV-page
                ownership is inconsistent during postprocessing.
            ValueError: If model output cardinality violates the scheduler
                contract while postprocessing sampled tokens.
            TypeError: If a sampled token cannot be converted to an integer.

        Side Effects:
            May admit waiting requests and allocate their KV pages, executes
            model forwards, appends sampled tokens, finishes requests and
            releases their pages, and removes finished requests from ``seqs``.
            An idle call changes no state.
        """
        if self.scheduler.is_finished():
            return [], 0
        batch = self.scheduler.schedule()
        if not batch.seqs:
            raise RuntimeError("scheduler has pending work but produced no batch")
        # Every model call owns its complete input range before metadata transfer.
        batch = self._allocate_batch(batch)

        seqs = batch.seqs
        previous_lengths = {seq.seq_id: len(seq) for seq in seqs}
        model_runner = self._require_model_runner()
        if batch.is_prefill:
            # Intermediate chunks
            # execute input rows even when they append no completion token.
            num_model_tokens = sum(batch.query_lengths)
            token_ids = model_runner.run(batch)
            self.scheduler.postprocess(batch, token_ids)
        else:
            num_model_tokens = 0
            active = list(seqs)
            for iteration in range(self.config.decode_iterations):
                if not active:
                    break
                for seq in active:
                    # The scheduler marks the first retained decode call. Each
                    # successful postprocess clears that marker, so rebuild it
                    # together with the metadata for every additional call.
                    seq.num_scheduled_tokens = 1
                active_batch = ScheduledBatch(
                    active,
                    False,
                    (1,) * len(active),
                )
                if iteration:
                    active_batch = self._allocate_batch(active_batch)
                    active = active_batch.seqs
                token_ids = model_runner.run(active_batch)
                num_model_tokens += len(active)
                self.scheduler.postprocess(active_batch, token_ids)
                active = [seq for seq in active if not seq.is_finished]
            num_model_tokens = -num_model_tokens

        outputs = [
            RequestOutput(
                seq_id=seq.seq_id,
                new_token_ids=seq.token_ids[previous_lengths[seq.seq_id]:],
                finished=seq.is_finished,
                finish_reason=seq.finish_reason,
            )
            for seq in seqs
        ]
        for seq in seqs:
            if seq.is_finished:
                self.seqs.pop(seq.seq_id, None)
        return outputs, num_model_tokens

    def is_finished(self) -> bool:
        """Report whether the scheduler has no waiting or running requests.

        Returns:
            ``True`` when all queued work is finished; otherwise ``False``.

        Side Effects:
            None.
        """
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[CompletionOutput]:
        """Generate a complete offline result for every prompt.

        It composes ``add_request``, ``step``, and
        ``is_finished`` while retaining outputs in caller input order.

        Args:
            prompts: Prompt strings or token-ID lists. All prompts are enqueued
                before the first engine step.
            sampling_params: One shared parameter object, or one object per
                prompt in matching order.
            use_tqdm: Whether to display progress and recent prefill/decode
                throughput on the process's progress output.

        Returns:
            One ``CompletionOutput`` per prompt in input order. Each result
            contains decoded completion text and completion token IDs; prompt
            tokens are excluded. An empty prompt list returns an empty list.

        Raises:
            ValueError: If a parameter list does not match the prompt count or
                a request fails prompt/length validation.
            TypeError: If prompts or sampling parameters do not satisfy the
                declared interface, or a sampled token is invalid.
            RuntimeError: If the engine has exited, scheduling/model execution
                fails, or request/KV-page state becomes inconsistent.

        Side Effects:
            Enqueues all prompts, executes the model until those requests
            finish, mutates scheduler and sequence state exactly as repeated
            ``step`` calls would, and optionally updates a ``tqdm`` progress
            display. On normal completion, all submitted requests have left the
            live registry and released their KV pages.
        """
        if not prompts:
            return []
        if isinstance(sampling_params, list):
            if len(sampling_params) != len(prompts):
                raise ValueError("sampling_params must have one entry per prompt")
            params = sampling_params
        else:
            params = [sampling_params] * len(prompts)

        request_ids = [
            self.add_request(prompt, request_params)
            for prompt, request_params in zip(prompts, params)
        ]
        generated: dict[int, list[int]] = {seq_id: [] for seq_id in request_ids}
        pbar = tqdm(
            total=len(prompts),
            desc="Generating",
            dynamic_ncols=True,
            disable=not use_tqdm,
        )
        prefill_throughput = decode_throughput = 0.0
        while not self.is_finished():
            start = perf_counter()
            step_outputs, num_tokens = self.step()
            elapsed = perf_counter() - start
            if num_tokens > 0:
                prefill_throughput = num_tokens / elapsed
            elif num_tokens < 0:
                decode_throughput = -num_tokens / elapsed
            pbar.set_postfix(
                {
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    "Decode": f"{int(decode_throughput)}tok/s",
                }
            )
            for output in step_outputs:
                generated[output.seq_id].extend(output.new_token_ids)
                if output.finished:
                    pbar.update(1)
        pbar.close()

        return [
            {
                "text": self.tokenizer.decode(generated[seq_id]),
                "token_ids": generated[seq_id],
            }
            for seq_id in request_ids
        ]
