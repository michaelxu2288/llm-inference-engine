import asyncio
import unittest

import torch

from illm.layers.embed_head import LMHead
from illm.utils.context import Context, get_context, use_context


class ContextScopeTests(unittest.TestCase):

    def assert_no_active_context(self):
        with self.assertRaisesRegex(RuntimeError, "no active model-call context"):
            get_context()

    def test_context_exists_only_inside_its_scope(self):
        context = Context(is_prefill=True, sequence_lengths=(3, 2))
        self.assert_no_active_context()
        with use_context(context) as active:
            self.assertIs(active, context)
            self.assertIs(get_context(), context)
        self.assert_no_active_context()

    def test_nested_scope_is_restored_after_exception(self):
        outer = Context(is_prefill=True, sequence_lengths=(2,))
        inner = Context(is_prefill=False, sequence_lengths=(3,))

        with use_context(outer):
            self.assertIs(get_context(), outer)
            with self.assertRaisesRegex(ValueError, "model failure"):
                with use_context(inner):
                    self.assertIs(get_context(), inner)
                    raise ValueError("model failure")
            self.assertIs(get_context(), outer)
        self.assert_no_active_context()

    def test_lm_head_projects_only_rows_selected_by_prefill_context(self):
        head = LMHead(num_embeddings=3, embedding_dim=2)
        with torch.no_grad():
            head.weight.copy_(
                torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
            )
        hidden_states = torch.arange(10, dtype=torch.float32).reshape(5, 2)
        context = Context(
            is_prefill=True,
            sample_indices=torch.tensor([2, 4]),
            query_lengths=(3, 2),
            sequence_lengths=(3, 2),
        )

        with use_context(context):
            logits = head(hidden_states)

        expected = torch.nn.functional.linear(
            hidden_states[[2, 4]],
            head.weight,
        )
        self.assertTrue(torch.equal(logits, expected))

    def test_lm_head_returns_no_rows_for_an_intermediate_prefill_chunk(self):
        head = LMHead(num_embeddings=3, embedding_dim=2)
        hidden_states = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        context = Context(
            is_prefill=True,
            sample_indices=torch.tensor([], dtype=torch.int64),
            query_lengths=(3,),
            sequence_lengths=(3,),
        )

        with use_context(context):
            logits = head(hidden_states)

        self.assertEqual(tuple(logits.shape), (0, 3))

    def test_lm_head_projects_every_row_during_decode(self):
        head = LMHead(num_embeddings=3, embedding_dim=2)
        with torch.no_grad():
            head.weight.copy_(
                torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
            )
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        context = Context(
            is_prefill=False,
            query_lengths=(1, 1),
            sequence_lengths=(4, 3),
        )

        with use_context(context):
            logits = head(hidden_states)

        expected = torch.nn.functional.linear(hidden_states, head.weight)
        self.assertTrue(torch.equal(logits, expected))


class ContextTaskIsolationTests(unittest.IsolatedAsyncioTestCase):

    async def test_concurrent_tasks_have_independent_contexts(self):
        first = Context(is_prefill=True, sequence_lengths=(1,))
        second = Context(is_prefill=False, sequence_lengths=(2,))

        async def observe(context):
            with use_context(context):
                await asyncio.sleep(0)
                return get_context()

        observed = await asyncio.gather(observe(first), observe(second))
        self.assertIs(observed[0], first)
        self.assertIs(observed[1], second)


if __name__ == "__main__":
    unittest.main()
