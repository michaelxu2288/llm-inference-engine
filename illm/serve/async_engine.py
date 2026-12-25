"""An asyncio front-end for LLMEngine, so many HTTP requests can share one running batch.

The design is one rule:

    The event loop owns HTTP, the tokenizer, the detokenizers and the per-request queues.
    The engine thread owns LLMEngine, the scheduler, the KV manager and every Sequence.
    They exchange plain data, never objects they both mutate.

That is why there is not a single lock in this file. A request that arrives mid-generation is
not injected into a running batch -- it is put on a list, and the engine thread picks it up at
the next step boundary, where nothing is in flight. Same for cancellation. This is the whole
trick behind continuous batching, and the reason it is safe.
"""
import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from illm.engine.llm_engine import LLMEngine, RequestOutput
from illm.engine.sequence import Sequence
from illm.sampling_params import SamplingParams
from illm.serve.detokenizer import IncrementalDetokenizer


@dataclass
class Delta:
    text: str  # "" is normal: a partial prefill step, or a held-back partial character
    finished: bool
    finish_reason: str | None
    num_completion_tokens: int


@dataclass
class Stats:
    is_prefill: bool
    batch: int
    running: int
    waiting: int
    kv_used: float
    kv_active_blocks: int
    kv_cached_blocks: int
    kv_valid_tokens: int
    peak_kv_valid_tokens: int
    prefix_cache_hits: int
    prefix_cache_hit_requests: int
    prefix_cache_hit_tokens: int
    requests_admitted: int
    prompt_tokens_admitted: int
    cache_evictions: int
    step_input_tokens: int
    executed_prefill_tokens: int
    peak_active_blocks: int
    peak_cached_blocks: int
    preemptions: int


@dataclass
class RequestState:
    seq_id: int
    queue: asyncio.Queue  # carries Delta, or an exception if the engine died
    detokenizer: IncrementalDetokenizer
    num_completion_tokens: int = 0


class AsyncLLMEngine:

    @classmethod
    async def launch(cls, model: str, log_stats: bool = True, **engine_kwargs):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")
        loop = asyncio.get_running_loop()
        # Build the engine ON the engine thread: torch's default device, default dtype and current
        # CUDA device are all thread-local, so the thread that builds the model must be the thread
        # that runs it. max_workers=1 means this pool has exactly one thread and reuses it forever,
        # so this is that thread.
        engine = await loop.run_in_executor(executor, lambda: LLMEngine(model, **engine_kwargs))
        return cls(engine, executor, log_stats)

    def __init__(self, engine: LLMEngine, executor: ThreadPoolExecutor, log_stats: bool = True):
        self.engine = engine
        self.executor = executor
        self.log_stats = log_stats
        self.tokenizer = engine.tokenizer  # event-loop-owned; the engine thread is passed token ids
        self.states: dict[int, RequestState] = {}
        self.new: list[Sequence] = []
        self.aborts: list[int] = []
        self.wake = asyncio.Event()
        self.stopping = False
        self.crash: BaseException | None = None
        self.loop_task: asyncio.Task | None = None
        self.last_shape = None
        self.executed_prefill_tokens = 0
        self.peak_active_blocks = 0
        self.peak_cached_blocks = 0

    @property
    def max_model_len(self):
        return self.engine.max_model_len

    @property
    def num_kv_blocks(self):
        return self.engine.num_kv_blocks

    @property
    def healthy(self):
        return self.crash is None

    # ---------------------------------------------------------------- event loop side

    def submit(self, prompt_token_ids: list[int], sampling_params: SamplingParams) -> RequestState:
        seq = Sequence(prompt_token_ids, sampling_params)
        state = RequestState(seq.seq_id, asyncio.Queue(), IncrementalDetokenizer(self.tokenizer))
        self.states[seq.seq_id] = state
        self.new.append(seq)  # handed to the engine thread at the next step boundary
        self.wake.set()
        return state

    def abort(self, seq_id: int):
        if self.states.pop(seq_id, None) is None:
            return  # already finished, or already aborted
        self.aborts.append(seq_id)
        self.wake.set()

    async def generate(self, prompt_token_ids: list[int], sampling_params: SamplingParams):
        """Yields a Delta per step until the sequence finishes."""
        if self.crash is not None:
            raise RuntimeError("engine is dead") from self.crash
        state = self.submit(prompt_token_ids, sampling_params)
        try:
            while True:
                item = await state.queue.get()
                if isinstance(item, BaseException):
                    raise RuntimeError("engine step failed") from item
                yield item
                if item.finished:
                    return
        finally:
            # Runs on a normal finish (no-op), and on client disconnect -- which is what frees
            # the KV slot of a request nobody is listening to any more.
            self.abort(state.seq_id)

    def start(self):
        self.loop_task = asyncio.create_task(self.run_loop())

    async def shutdown(self):
        self.stopping = True
        self.wake.set()
        if self.loop_task:
            await self.loop_task  # let any in-flight step finish
        # atexit always fires on the main thread, which would tear the engine down underneath a
        # step still running on the engine thread. Take that path away and do it ourselves, below.
        atexit.unregister(self.engine.exit)
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self.executor, self.engine.exit)  # tear down on the owning thread
        self.executor.shutdown(wait=True)

    async def run_loop(self):
        loop = asyncio.get_running_loop()
        while not self.stopping:
            if not (self.new or self.aborts or self.states):
                await self.wake.wait()  # idle: burn no CPU, and never step an empty scheduler
                self.wake.clear()
                continue
            # Swap-and-take: the engine thread receives lists the event loop has let go of, so
            # from here on the two threads share no mutable state at all.
            new, self.new = self.new, []
            aborts, self.aborts = self.aborts, []
            try:
                outputs, stats = await loop.run_in_executor(self.executor, self.step, new, aborts)
            except Exception as e:
                # A failure mid-batch leaves the scheduler and KV manager in an unknown state.
                # Fail every live request loudly rather than serve from a corrupt engine.
                self.fail_all(e)
                return
            for out in outputs:
                self.emit(out)
            self.log(stats)
            if not outputs:
                await asyncio.sleep(0.005)  # nothing was scheduled; don't spin a core

    def emit(self, out: RequestOutput):
        state = self.states.get(out.seq_id)
        if state is None:
            return  # aborted while this step was running
        if not out.new_token_ids and not out.finished:
            return  # an intermediate prefill chunk has no client output
        state.num_completion_tokens += len(out.new_token_ids)
        text = state.detokenizer.decode(out.new_token_ids)
        if out.finished:
            text += state.detokenizer.flush()  # don't lose text held back behind a partial character
            self.states.pop(out.seq_id, None)
        state.queue.put_nowait(Delta(text, out.finished, out.finish_reason, state.num_completion_tokens))

    def fail_all(self, exc: BaseException):
        self.crash = exc
        for state in self.states.values():
            state.queue.put_nowait(exc)
        self.states.clear()

    def log(self, stats: Stats):
        shape = (
            stats.running,
            stats.waiting,
            stats.prefix_cache_hits,
            stats.cache_evictions,
            stats.kv_active_blocks,
            stats.kv_cached_blocks,
            stats.kv_valid_tokens,
            stats.peak_kv_valid_tokens,
            stats.executed_prefill_tokens,
            stats.peak_active_blocks,
            stats.peak_cached_blocks,
            stats.preemptions,
        )
        if not self.log_stats or shape == self.last_shape:
            return
        self.last_shape = shape
        phase = "prefill" if stats.is_prefill else "decode"
        print(
            f"[engine] running={stats.running} waiting={stats.waiting} "
            f"kv={stats.kv_used:.0%} active_blocks={stats.kv_active_blocks} "
            f"cached_blocks={stats.kv_cached_blocks} "
            f"valid_tokens={stats.kv_valid_tokens} "
            f"peak_valid_tokens={stats.peak_kv_valid_tokens} "
            f"prefix_hits={stats.prefix_cache_hits} "
            f"hit_requests={stats.prefix_cache_hit_requests} "
            f"hit_tokens={stats.prefix_cache_hit_tokens} "
            f"admitted_requests={stats.requests_admitted} "
            f"admitted_prompt_tokens={stats.prompt_tokens_admitted} "
            f"evictions={stats.cache_evictions} "
            f"preemptions={stats.preemptions} "
            f"step_input_tokens={stats.step_input_tokens} "
            f"executed_prefill_tokens={stats.executed_prefill_tokens} "
            f"peak_active_blocks={stats.peak_active_blocks} "
            f"peak_cached_blocks={stats.peak_cached_blocks} "
            f"phase={phase} batch={stats.batch}",
            flush=True,
        )

    # ---------------------------------------------------------------- engine thread side

    def step(self, new_seqs: list[Sequence], abort_ids: list[int]) -> tuple[list[RequestOutput], Stats]:
        """The only function ever run on the engine thread.

        It runs at a step boundary: the previous step's postprocess has returned and the next
        schedule() has not begun, so no forward pass is in flight. That is what makes it safe to
        add and cancel sequences here -- and it is why aborts are queued as data rather than
        applied from the HTTP handler. Freeing a slot while the model is still writing KV into
        it would hand that same storage to another user's sequence, silently.
        """
        # Adds before aborts: a request that is submitted and cancelled within the same window
        # appears in both lists, and must exist before it can be freed.
        for seq in new_seqs:
            self.engine.add_seq(seq)
        for seq_id in abort_ids:
            self.engine.abort_seq(seq_id)
        outputs, num_tokens = self.engine.step()
        scheduler = self.engine.scheduler
        block_manager = scheduler.block_manager
        if num_tokens > 0:
            self.executed_prefill_tokens += num_tokens
        self.peak_active_blocks = max(
            self.peak_active_blocks,
            block_manager.num_active_blocks,
        )
        self.peak_cached_blocks = max(
            self.peak_cached_blocks,
            block_manager.num_cached_blocks,
        )
        stats = Stats(
            is_prefill=num_tokens > 0,
            batch=len(outputs),
            running=len(scheduler.running),
            waiting=len(scheduler.waiting) + len(scheduler.preempted),
            kv_used=block_manager.utilization,
            kv_active_blocks=block_manager.num_active_blocks,
            kv_cached_blocks=block_manager.num_cached_blocks,
            kv_valid_tokens=block_manager.num_valid_tokens,
            peak_kv_valid_tokens=block_manager.peak_num_valid_tokens,
            prefix_cache_hits=block_manager.num_prefix_cache_hits,
            prefix_cache_hit_requests=block_manager.num_prefix_cache_hit_requests,
            prefix_cache_hit_tokens=block_manager.num_prefix_cache_hit_tokens,
            requests_admitted=block_manager.num_requests_admitted,
            prompt_tokens_admitted=block_manager.num_prompt_tokens_admitted,
            cache_evictions=block_manager.num_cache_evictions,
            step_input_tokens=abs(num_tokens),
            executed_prefill_tokens=self.executed_prefill_tokens,
            peak_active_blocks=self.peak_active_blocks,
            peak_cached_blocks=self.peak_cached_blocks,
            preemptions=block_manager.num_preemptions,
        )
        return outputs, stats
