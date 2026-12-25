"""Model execution and paged-KV metadata preparation."""

from dataclasses import replace
from typing import Protocol

import torch

from illm.config import Config
from illm.engine.cuda_graphs import DecodeGraphRunner, graph_sizes
from illm.engine.pipeline import PipelineGraphRunner, PipelineModel
from illm.engine.scheduler import ScheduledBatch
from illm.engine.sequence import Sequence
from illm.layers.moe import FusedMoE
from illm.layers.sampler import Sampler
from illm.models.qwen3 import (
    Qwen3ForCausalLM,
    Qwen3MoeForCausalLM,
    create_qwen3_model,
)
from illm.utils.context import Context, use_context
from illm.utils.loader import load_model


class SamplerLike(Protocol):
    """Specify the inputs and output required of a token sampler."""

    def __call__(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        """Choose one token from each row of model scores.

        Args:
            logits: A two-dimensional tensor with one row of vocabulary scores
                per request.
            temperatures: A one-dimensional tensor with one sampling
                temperature per row in ``logits``.

        Returns:
            A one-dimensional tensor containing one selected token ID per
            request.

        Side Effects:
            The sampler may modify a ``float32`` ``logits`` tensor in
            place and may advance PyTorch's random-number state.
        """
        ...


class ModelRunner:
    """Load a language model and run batches against a paged KV cache.

    The scheduler and block manager assign each sequence a logical-to-physical
    block table. This class converts that host-side ownership information into
    the CUDA tensors consumed by the model layers. Model calls must be
    serialized because all calls share the same model weights and cache.
    """

    def __init__(self, config: Config):
        """Build a model runner on CUDA device 0.

        Args:
            config: The validated engine configuration. It supplies the model
                checkpoint, model shape, block size, and physical block count.

        Returns:
            None.

        Raises:
            TypeError: If ``config.hf_config.dtype`` is not a
                ``torch.dtype``.
            RuntimeError: If the model is unavailable or fewer cache-bearing
                layers are found than the configured layer count. Errors from
                model creation, weight loading, and CUDA allocation are passed
                through unchanged.
            IndexError: If more cache-bearing layers are found than the
                configured layer count.

        Side Effects:
            Selects CUDA device 0, loads model weights onto that device,
            creates a sampler, and allocates the KV cache. During construction,
            it changes PyTorch's default dtype and device. It restores the
            previous dtype and leaves the default device set to CPU afterward.
        """
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.block_size
        self.model: Qwen3ForCausalLM | Qwen3MoeForCausalLM | None = None
        self.sampler: SamplerLike | None = None
        # Initialization replaces this placeholder with the physical paged cache.
        self.kv_cache: torch.Tensor | None = None
        self.pipeline = None
        self.decode_graphs = None

        torch.cuda.set_device(0)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self._model_dtype())
        torch.set_default_device("cuda")
        try:
            model = create_qwen3_model(hf_config)
            self.model = model
            load_model(model, config.model)
            self.sampler = Sampler()
            self.init_kv_cache()
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)
        if getattr(config, "expert_devices", 1) == 2:
            for layer in self.moe_layers():
                layer.split_experts(torch.device("cuda:1"))
            torch.cuda.empty_cache()
        if getattr(config, "pipeline_stages", 1) == 2:
            self.pipeline = PipelineModel(self)
        if not getattr(config, "cuda_graphs", False):
            return
        if self.pipeline is not None:
            self.decode_graphs = PipelineGraphRunner(self)
        else:
            self.decode_graphs = DecodeGraphRunner(self)

    def moe_layers(self):
        layers = []
        for module in self.model.modules():
            if isinstance(module, FusedMoE):
                layers.append(module)
        return layers

    def expert_rows(self):
        rows = []
        for layer in self.moe_layers():
            rows.append((layer.near_rows, layer.far_rows))
        return rows

    def _model_dtype(self) -> torch.dtype:
        """Read and validate the model's configured tensor dtype.

        Returns:
            The ``torch.dtype`` stored in ``config.hf_config.dtype``.

        Raises:
            TypeError: If the configured value is missing or is not a
                ``torch.dtype``.
        """
        dtype = getattr(self.config.hf_config, "dtype", None)
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f"model config has invalid dtype: {dtype!r}")
        return dtype

    def _require_model(self) -> Qwen3ForCausalLM | Qwen3MoeForCausalLM:
        """Return the initialized Qwen3 model.

        Returns:
            The dense or mixture-of-experts Qwen3 model owned by this runner.

        Raises:
            RuntimeError: If model initialization has not completed.
        """
        if self.model is None:
            raise RuntimeError("model runner is not initialized")
        return self.model

    def _require_sampler(self) -> SamplerLike:
        """Return the initialized token sampler.

        Returns:
            The callable sampler owned by this runner.

        Raises:
            RuntimeError: If runner initialization has not completed.
        """
        if self.sampler is None:
            raise RuntimeError("model runner is not initialized")
        return self.sampler

    def exit(self):
        """Wait for all queued work on the current CUDA device to finish.

        Returns:
            None.

        Raises:
            RuntimeError: If CUDA reports an error while synchronizing.

        Side Effects:
            Blocks the calling thread until pending CUDA work completes. This
            method does not unload the model or release the KV cache.
        """
        torch.cuda.synchronize()

    def init_kv_cache(self) -> None:
        """Paged allocation and installation of each layer's views.

        Shape: [2, layers, num_kv_blocks, block_size, kv_heads, head_dim].
        Use the model dtype. Each layer's views must share this storage.
        Check that the number of cache-bearing layers matches the config.
        """
        hf_config = self.config.hf_config
        dtype = self._model_dtype()
        num_kv_blocks = self.config.num_kv_blocks
        if num_kv_blocks is None:
            raise RuntimeError("Config did not resolve num_kv_blocks")
        head_dim = getattr(
            hf_config, "head_dim",
            hf_config.hidden_size // hf_config.num_attention_heads,
        )
        modules = [
            module for module in self._require_model().modules()
            if hasattr(module, "k_cache") and hasattr(module, "v_cache")
        ]
        if len(modules) != hf_config.num_hidden_layers:
            raise RuntimeError("cache-bearing layer count does not match the model config")
        if getattr(self.config, "cuda_graphs", False):
            num_kv_blocks += graph_sizes(self.config.max_num_seqs)[-1]  # padding pages
        self.kv_cache = torch.empty(
            2, hf_config.num_hidden_layers, num_kv_blocks, self.block_size,
            hf_config.num_key_value_heads, head_dim, dtype=dtype, device="cuda",
        )
        for layer_id, module in enumerate(modules):
            module.k_cache = self.kv_cache[0, layer_id]
            module.v_cache = self.kv_cache[1, layer_id]

    def _physical_address(self, seq: Sequence, position: int) -> int:
        """Translation of a logical position into a physical row.

        Check that the sequence owns the logical block and that its physical
        ID is in range. Return physical_block * block_size + offset.
        This helper does not change ownership or sequence progress.
        """
        logical_block, offset = divmod(position, self.block_size)
        if position < 0 or logical_block >= len(seq.block_table):
            raise RuntimeError(
                f"sequence {seq.seq_id} has no KV block for position {position}"
            )
        physical_block = seq.block_table[logical_block]
        num_kv_blocks = self.config.num_kv_blocks
        if num_kv_blocks is None or not 0 <= physical_block < num_kv_blocks:
            raise RuntimeError(
                f"sequence {seq.seq_id} has invalid physical block {physical_block}"
            )
        return physical_block * self.block_size + offset

    def _block_tables_tensor(self, seqs: list[Sequence]) -> torch.Tensor:
        """Host validation and padded int32 CUDA page tables.

        Shape: [len(seqs), max(len(seq.block_table))]. Pad with -1.
        Validate IDs here so attention layers need no host synchronization.
        Reject an empty batch or a sequence without allocated pages.
        """
        if not seqs or any(not seq.block_table for seq in seqs):
            raise RuntimeError("every scheduled sequence must own KV blocks")
        max_blocks = max(len(seq.block_table) for seq in seqs)
        num_kv_blocks = self.config.num_kv_blocks
        if num_kv_blocks is None or any(
            not 0 <= block_id < num_kv_blocks
            for seq in seqs for block_id in seq.block_table
        ):
            raise RuntimeError("a scheduled sequence has an invalid physical KV block")
        tables = [seq.block_table + [-1] * (max_blocks - len(seq.block_table)) for seq in seqs]
        return torch.tensor(
            tables, dtype=torch.int32, device="cpu", pin_memory=True,
        ).cuda(non_blocking=True)

    def prepare_prefill(
        self,
        seqs: list[Sequence],
        query_lengths: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, Context]:
        """Build packed int64 CUDA input IDs, positions, and a Context.

        Start at num_computed_tokens; end at start + query_lengths[i]. Read
        token_ids, including known output tokens during recompute replay.

        Use absolute positions and physical slot_mapping addresses. Store
        query_lengths and after-call sequence_lengths on the host, and
        int32 context_lengths/block_tables/slot_mapping/query_start_loc on CUDA.
        query_start_loc holds [0, q0, q0+q1, ...]. Include a packed row in int64
        sample_indices only if its chunk ends at num_prefill_tokens.
        The sample_indices tensor may be empty. All lengths must be positive
        and stay within the prefill/replay boundary. Do not advance progress here.
        """
        if len(seqs) != len(query_lengths):
            raise ValueError("query_lengths must contain one entry per sequence")
        ids: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        starts = [0]
        totals: list[int] = []
        samples: list[int] = []
        for index in range(len(seqs)):
            seq = seqs[index]
            count = query_lengths[index]
            start = seq.num_computed_tokens
            end = start + count
            if count <= 0:
                raise ValueError("every prefill chunk must be non-empty")
            if end > seq.num_prefill_tokens:
                raise ValueError("a prefill chunk runs past the prefill boundary")
            for pos in range(start, end):
                ids.append(seq.token_ids[pos])
                positions.append(pos)
                slots.append(self._physical_address(seq, pos))
            totals.append(end)
            starts.append(len(ids))
            if end == seq.num_prefill_tokens:
                samples.append(len(ids) - 1)  # last packed row
        input_ids = torch.tensor(ids, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True)
        position_ids = torch.tensor(positions, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True)
        context = Context(
            is_prefill=True,
            slot_mapping=torch.tensor(slots, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True),
            sample_indices=torch.tensor(samples, dtype=torch.int64, device="cpu", pin_memory=True).cuda(non_blocking=True),
            block_tables=self._block_tables_tensor(seqs),
            context_lengths=torch.tensor(totals, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True),
            query_start_loc=torch.tensor(starts, dtype=torch.int32, device="cpu", pin_memory=True).cuda(non_blocking=True),
            query_lengths=query_lengths,
            sequence_lengths=tuple(totals),
        )
        return input_ids, position_ids, context

    def prepare_decode(
        self,
        seqs: list[Sequence],
    ) -> tuple[torch.Tensor, torch.Tensor, Context]:
        """One-token counterpart of prepare_prefill.

        Each request contributes last_token at num_computed_tokens, which
        must equal len(seq) - 1 after prefill. Map writes through its block
        table. After-call lengths are position + 1; query lengths are one.
        Use int64 CUDA inputs/positions and int32 CUDA cache metadata.
        Do not mutate requests, activate Context, or write K/V here.
        """
        input_ids = [seq.last_token for seq in seqs]
        positions = [seq.num_computed_tokens for seq in seqs]
        for seq, position in zip(seqs, positions):
            if position < seq.num_prompt_tokens or position != len(seq) - 1:
                raise RuntimeError("decode requires exactly one uncomputed input token")
        slot_mapping = [
            self._physical_address(seq, position)
            for seq, position in zip(seqs, positions)
        ]
        sequence_lengths = tuple(position + 1 for position in positions)
        split_tokens = getattr(self.config, "split_kv_tokens", 0)
        if len(seqs) > 8 or max(sequence_lengths) < 1024:
            split_tokens = 0
        input_ids_tensor = torch.tensor(
            input_ids, dtype=torch.int64, device="cpu", pin_memory=True,
        ).cuda(non_blocking=True)
        positions_tensor = torch.tensor(
            positions, dtype=torch.int64, device="cpu", pin_memory=True,
        ).cuda(non_blocking=True)
        context = Context(
            is_prefill=False,
            slot_mapping=torch.tensor(
                slot_mapping, dtype=torch.int32, device="cpu", pin_memory=True,
            ).cuda(non_blocking=True),
            block_tables=self._block_tables_tensor(seqs),
            context_lengths=torch.tensor(
                sequence_lengths, dtype=torch.int32, device="cpu", pin_memory=True,
            ).cuda(non_blocking=True),
            query_lengths=(1,) * len(seqs),
            sequence_lengths=sequence_lengths,
            decode_split_tokens=split_tokens,
        )
        return input_ids_tensor, positions_tensor, context

    def run_rows(self, seq, count, num_sampled):
        num_prefill_tokens = seq.num_prefill_tokens
        seq.num_prefill_tokens = len(seq)
        input_ids, positions, context = self.prepare_prefill([seq], (count,))
        seq.num_prefill_tokens = num_prefill_tokens
        sampled_rows = torch.arange(count - num_sampled, count, device="cuda")
        with use_context(replace(context, sample_indices=sampled_rows)):
            logits = self.run_model(input_ids, positions)
        return logits.float().argmax(dim=-1).tolist()

    def prepare_sample(self, seqs: list[Sequence]) -> torch.Tensor:
        """Copy each request's sampling temperature to the GPU.

        Args:
            seqs: Sequences whose next tokens will be sampled, in the same
                order as the model's output rows.

        Returns:
            A one-dimensional ``float32`` CUDA tensor containing one
            temperature per sequence.

        Raises:
            RuntimeError: If PyTorch cannot create or transfer the tensor.

        Side Effects:
            Allocates a pinned CPU staging tensor, creates a CUDA tensor, and
            schedules a nonblocking CPU-to-CUDA copy. It does not change the
            sequences.
        """
        temperatures = torch.tensor(
            [seq.temperature for seq in seqs],
            dtype=torch.float32,
            device="cpu",
            pin_memory=True,
        )
        return temperatures.cuda(non_blocking=True)

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run the model and compute next-token scores for each request.

        The caller must activate the matching ``Context`` with
        ``use_context``. Attention layers read that context to find their cache
        write locations. During prefill, the language-model head keeps only the
        final prompt position only for sequences whose current chunks complete
        their prompts. Intermediate chunks contribute no logit row, so a
        prefill call may return fewer rows than requests or an empty tensor.
        During decode, each input row represents one sequence.

        Args:
            input_ids: A one-dimensional CUDA tensor of token IDs prepared by
                ``prepare_prefill`` or ``prepare_decode``.
            positions: A one-dimensional CUDA tensor giving the logical
                position of every token in ``input_ids``.

        Returns:
            A floating-point CUDA tensor with one row of vocabulary scores per
            sampling-eligible request. It may have zero rows for an
            intermediate-only prefill call.

        Raises:
            RuntimeError: If the model, active context, or layer KV-cache views
                are unavailable.
            ValueError: If the inputs, context metadata, and KV-cache layout do
                not satisfy the attention checks.

        Side Effects:
            Writes the new key and value rows into ``self.kv_cache`` at the
            addresses supplied by the active context. Autograd is disabled for
            this call.
        """
        if self.pipeline is not None:
            return self.pipeline.run(input_ids, positions)
        model = self._require_model()
        return model.compute_logits(model(input_ids, positions))

    def run(self, batch: ScheduledBatch) -> list[int]:
        """Prepare, execute, and sample one model step for a batch.

        Args:
            batch: Homogeneous scheduler result. Its sequences must own valid
                page tables and its query lengths must match their progress.

        Returns:
            Sampled token IDs for ``batch.sampled_seqs``. Intermediate prefill
            chunks return an empty list; a batch may also sample only the
            subset whose chunks finish their prompts.

        Raises:
            RuntimeError: If the runner is not initialized, page ownership is
                incomplete, CUDA tensor work fails, or required model-call
                metadata is unavailable.
            ValueError: If model inputs or cache metadata fail the attention
                checks. Other model and sampler errors are passed through.

        Side Effects:
            Allocates batch tensors, runs CUDA inference, writes new rows to
            the KV cache, and may advance PyTorch's random-number state while
            sampling. It makes the batch context visible to nested model layers
            only during the model call and restores the previous context even
            if that call fails. Converting sampled IDs to a list may wait for
            CUDA work to finish.
        """
        if not batch.seqs:
            raise ValueError("cannot run an empty scheduled batch")
        if batch.is_prefill:
            input_ids, positions, context = self.prepare_prefill(
                batch.seqs,
                batch.query_lengths,
            )
        elif self.decode_graphs is not None:
            return self.decode_graphs.run(batch.seqs)
        else:
            input_ids, positions, context = self.prepare_decode(batch.seqs)
        with use_context(context):
            logits = self.run_model(input_ids, positions)
        # Every chunk runs the model, but only prompt endings sample.
        sampled_seqs = batch.sampled_seqs
        if not sampled_seqs:
            return []
        temperatures = self.prepare_sample(sampled_seqs)
        token_ids = self._require_sampler()(logits, temperatures).tolist()
        return [int(token_id) for token_id in token_ids]
