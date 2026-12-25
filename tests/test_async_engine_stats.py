import contextlib
import io
import unittest
from types import SimpleNamespace
from typing import Any, cast
from queue import Queue
from unittest.mock import Mock

from illm.engine.llm_engine import RequestOutput
from illm.serve.async_engine import AsyncLLMEngine


class AsyncEngineValidTokenStatsTests(unittest.TestCase):
    def test_intermediate_prefill_does_not_emit_a_client_token(self):
        state = SimpleNamespace(
            num_completion_tokens=0,
            detokenizer=Mock(),
            queue=Queue(),
        )
        engine = object.__new__(AsyncLLMEngine)
        engine.states = {7: state}
        engine.emit(RequestOutput(7, [], False, None))
        self.assertTrue(state.queue.empty())
        self.assertEqual(state.num_completion_tokens, 0)
        state.detokenizer.decode.assert_not_called()
        self.assertIn(7, engine.states)

        state.detokenizer.decode.return_value = ""
        state.detokenizer.flush.return_value = "tail"
        engine.emit(RequestOutput(7, [], True, "length"))
        delta = state.queue.get_nowait()
        self.assertTrue(delta.finished)
        self.assertEqual(delta.text, "tail")
        self.assertNotIn(7, engine.states)

    def test_step_and_log_expose_current_and_true_lifetime_peak(self) -> None:
        block_manager = SimpleNamespace(
            utilization=0.5,
            num_active_blocks=2,
            num_cached_blocks=1,
            num_valid_tokens=7,
            peak_num_valid_tokens=11,
            num_prefix_cache_hits=3,
            num_prefix_cache_hit_requests=2,
            num_prefix_cache_hit_tokens=6,
            num_requests_admitted=4,
            num_prompt_tokens_admitted=20,
            num_cache_evictions=1,
            num_preemptions=2,
        )
        scheduler = SimpleNamespace(
            running=[object(), object()],
            waiting=[object()],
            preempted=[object()],
            block_manager=block_manager,
        )
        engine = SimpleNamespace(
            scheduler=scheduler,
            step=lambda: ([], 3),
        )
        async_engine = cast(Any, object.__new__(AsyncLLMEngine))
        async_engine.engine = engine
        async_engine.executed_prefill_tokens = 0
        async_engine.peak_active_blocks = 0
        async_engine.peak_cached_blocks = 0
        async_engine.log_stats = True
        async_engine.last_shape = None

        _, stats = AsyncLLMEngine.step(async_engine, [], [])

        self.assertEqual(stats.kv_valid_tokens, 7)
        self.assertEqual(stats.peak_kv_valid_tokens, 11)
        self.assertEqual(stats.waiting, 2)
        self.assertEqual(stats.preemptions, 2)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            async_engine.log(stats)
        line = output.getvalue()
        self.assertIn("valid_tokens=7", line)
        self.assertIn("peak_valid_tokens=11", line)
        self.assertIn("preemptions=2", line)


if __name__ == "__main__":
    unittest.main()
