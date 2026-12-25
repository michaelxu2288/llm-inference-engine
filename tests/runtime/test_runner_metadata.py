"""CPU-checkable model-runner metadata and context regressions."""

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch

from illm.engine.model_runner import ModelRunner
from illm.engine.scheduler import ScheduledBatch
from illm.engine.sequence import Sequence
from illm.utils.context import Context, get_context, use_context
from tests.runtime.helpers import CpuTensorMode


class RunnerMetadataPublicTests(unittest.TestCase):
    """Check metadata on CPU without requiring a specific tensor factory."""

    @staticmethod
    def bare_runner(*, block_size: int = 4, num_kv_blocks: int = 12) -> Any:
        runner = cast(Any, object.__new__(ModelRunner))
        runner.block_size = block_size
        runner.config = SimpleNamespace(num_kv_blocks=num_kv_blocks)
        return runner

    def test_init_requests_the_paged_cache(self):
        config = SimpleNamespace(
            hf_config=SimpleNamespace(dtype=torch.float32),
            block_size=16,
            num_kv_blocks=32,
            model="fake-model",
        )
        with (
            patch("illm.engine.model_runner.torch.cuda.set_device"),
            patch("illm.engine.model_runner.torch.set_default_device"),
            patch(
                "illm.engine.model_runner.create_qwen3_model",
                return_value=Mock(),
            ),
            patch("illm.engine.model_runner.load_model"),
            patch("illm.engine.model_runner.Sampler"),
            patch.object(ModelRunner, "init_kv_cache") as init_kv_cache,
        ):
            runner = ModelRunner(cast(Any, config))

        init_kv_cache.assert_called_once_with()
        self.assertEqual(runner.block_size, 16)
        self.assertIsNone(runner.kv_cache)

    def test_full_prefill_and_decode_metadata_follow_block_tables(self):
        runner = self.bare_runner()
        first, second = Sequence([10, 11, 12]), Sequence([20, 21])
        first.block_table = [2, 7]
        second.block_table = [5, 1]

        with CpuTensorMode():
            input_ids, positions, context = runner.prepare_prefill(
                [first, second],
                (3, 2),
            )
            self.assertEqual(input_ids.tolist(), [10, 11, 12, 20, 21])
            self.assertEqual(positions.tolist(), [0, 1, 2, 0, 1])
            self.assertEqual(context.sample_indices.tolist(), [2, 4])
            self.assertEqual(context.slot_mapping.tolist(), [8, 9, 10, 20, 21])
            self.assertEqual(context.query_lengths, (3, 2))
            self.assertEqual(context.sequence_lengths, (3, 2))
            self.assertEqual(context.context_lengths.tolist(), [3, 2])
            self.assertEqual(context.query_start_loc.tolist(), [0, 3, 5])
            self.assertEqual(context.block_tables.tolist(), [[2, 7], [5, 1]])

            first.num_computed_tokens = first.num_prompt_tokens
            second.num_computed_tokens = second.num_prompt_tokens
            first.append_token(99)
            second.append_token(98)
            input_ids, positions, context = runner.prepare_decode([first, second])
            self.assertEqual(input_ids.tolist(), [99, 98])
            self.assertEqual(positions.tolist(), [3, 2])
            self.assertEqual(context.slot_mapping.tolist(), [11, 22])
            self.assertEqual(context.query_lengths, (1, 1))
            self.assertEqual(context.sequence_lengths, (4, 3))
            self.assertEqual(context.context_lengths.tolist(), [4, 3])
            self.assertEqual(context.block_tables.tolist(), [[2, 7], [5, 1]])

        with self.assertRaisesRegex(RuntimeError, "no active model-call context"):
            get_context()

    def test_chunked_prefill_skips_computed_prefix_and_uses_absolute_positions(self):
        runner = self.bare_runner(block_size=2, num_kv_blocks=10)
        seq = Sequence([10, 11, 12, 13, 14])
        seq.block_table = [8, 3, 6]
        seq.num_computed_tokens = 2

        with CpuTensorMode():
            input_ids, positions, context = runner.prepare_prefill([seq], (2,))

        self.assertEqual(input_ids.tolist(), [12, 13])
        self.assertEqual(positions.tolist(), [2, 3])
        self.assertEqual(context.slot_mapping.tolist(), [6, 7])
        self.assertEqual(context.sequence_lengths, (4,))
        self.assertEqual(context.sample_indices.tolist(), [])

    def test_prefill_requires_allocated_physical_blocks(self):
        runner = self.bare_runner()
        seq = Sequence([1, 2, 3])
        with CpuTensorMode():
            with self.assertRaises(RuntimeError):
                runner.prepare_prefill([seq], (3,))

    def test_replay_metadata_reads_generated_history_and_samples_only_at_boundary(self):
        runner = self.bare_runner(block_size=2)
        seq = Sequence([10, 11])
        seq.append_token(12)
        seq.append_token(13)
        seq.append_token(14)
        seq.num_prefill_tokens = len(seq)
        seq.block_table = [8, 3, 6]
        seq.num_computed_tokens = 2
        with CpuTensorMode():
            ids, positions, ctx = runner.prepare_prefill([seq], (2,))
        self.assertEqual(ids.tolist(), [12, 13])
        self.assertEqual(positions.tolist(), [2, 3])
        self.assertEqual(ctx.query_start_loc.tolist(), [0, 2])
        self.assertEqual(ctx.sample_indices.tolist(), [])
        seq.num_computed_tokens = 4
        with CpuTensorMode():
            ids, positions, ctx = runner.prepare_prefill([seq], (1,))
        self.assertEqual(ids.tolist(), [14])
        self.assertEqual(positions.tolist(), [4])
        self.assertEqual(ctx.sample_indices.tolist(), [0])

    def test_prefix_hit_runs_only_the_remaining_prompt_suffix(self):
        runner = self.bare_runner(block_size=2)
        seq = Sequence([10, 11, 12, 13, 14])
        seq.block_table = [8, 3, 6]
        seq.num_cached_tokens = seq.num_computed_tokens = 4
        with CpuTensorMode():
            input_ids, positions, context = runner.prepare_prefill([seq], (1,))
        self.assertEqual(input_ids.tolist(), [14])
        self.assertEqual(positions.tolist(), [4])
        self.assertEqual(context.slot_mapping.tolist(), [12])
        self.assertEqual(context.context_lengths.tolist(), [5])
        self.assertEqual(context.sample_indices.tolist(), [0])
        self.assertEqual(seq.num_computed_tokens, 4)

    def test_mixed_chunks_sample_only_the_completed_prompt(self):
        runner = self.bare_runner()
        first, second = Sequence([1, 2]), Sequence([3, 4, 5, 6])
        first.block_table, second.block_table = [2], [5]
        batch = ScheduledBatch([first, second], True, (2, 2))
        runner.run_model = Mock(return_value=torch.tensor([[0.0, 1.0]]))
        runner.prepare_sample = Mock(return_value=torch.tensor([0.0]))
        runner.sampler = Mock(return_value=torch.tensor([1]))
        with CpuTensorMode():
            result = runner.run(batch)
        self.assertEqual(result, [1])
        runner.prepare_sample.assert_called_once_with([first])
        runner.sampler.assert_called_once()
        self.assertEqual(second.num_completion_tokens, 0)

    def test_intermediate_chunk_runs_body_without_sampling(self):
        runner = self.bare_runner()
        seq = Sequence([1, 2, 3])
        seq.block_table = [2]
        batch = ScheduledBatch([seq], True, (2,))
        runner.run_model = Mock(return_value=torch.empty(0, 4))
        runner.sampler = Mock(side_effect=AssertionError("unexpected sampling"))
        with CpuTensorMode():
            result = runner.run(batch)
        self.assertEqual(result, [])
        runner.run_model.assert_called_once()
        runner.sampler.assert_not_called()
        self.assertEqual(seq.num_computed_tokens, 0)

    def test_run_scopes_context_around_model_execution(self):
        runner = cast(Any, object.__new__(ModelRunner))
        input_ids = torch.tensor([1])
        positions = torch.tensor([0])
        context = Context(
            is_prefill=True,
            sample_indices=torch.tensor([0]),
            query_lengths=(1,),
            sequence_lengths=(1,),
        )
        runner.prepare_prefill = Mock(
            return_value=(input_ids, positions, context)
        )
        runner.prepare_sample = Mock(return_value=torch.tensor([0.0]))

        def run_model(actual_ids, actual_positions):
            self.assertIs(get_context(), context)
            self.assertIs(actual_ids, input_ids)
            self.assertIs(actual_positions, positions)
            return torch.tensor([[1.0]])

        runner.run_model = run_model

        def sample(logits, temperatures):
            with self.assertRaisesRegex(
                RuntimeError,
                "no active model-call context",
            ):
                get_context()
            return torch.tensor([7])

        runner.sampler = sample
        seq = Sequence([1])
        batch = ScheduledBatch([seq], True, (1,))

        self.assertEqual(runner.run(batch), [7])
        runner.prepare_prefill.assert_called_once_with([seq], (1,))
        with self.assertRaisesRegex(RuntimeError, "no active model-call context"):
            get_context()

    def test_run_restores_the_previous_context_when_the_model_fails(self):
        runner = cast(Any, object.__new__(ModelRunner))
        input_ids = torch.tensor([1])
        positions = torch.tensor([0])
        inner = Context(
            is_prefill=True,
            sample_indices=torch.tensor([0]),
            query_lengths=(1,),
            sequence_lengths=(1,),
        )
        outer = Context(
            is_prefill=False,
            query_lengths=(1,),
            sequence_lengths=(2,),
        )
        runner.prepare_prefill = Mock(
            return_value=(input_ids, positions, inner)
        )
        runner.prepare_sample = Mock(return_value=torch.tensor([0.0]))

        def fail_model(actual_ids, actual_positions):
            self.assertIs(get_context(), inner)
            self.assertIs(actual_ids, input_ids)
            self.assertIs(actual_positions, positions)
            raise ValueError("model failure")

        runner.run_model = fail_model
        runner.sampler = Mock()
        batch = ScheduledBatch([Sequence([1])], True, (1,))

        with use_context(outer):
            with self.assertRaisesRegex(ValueError, "model failure"):
                runner.run(batch)
            self.assertIs(get_context(), outer)
        runner.sampler.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "no active model-call context"):
            get_context()


if __name__ == "__main__":
    unittest.main()
