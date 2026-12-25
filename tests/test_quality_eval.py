import types
import unittest

import torch

from eval.quality_eval import Candidate, _score_candidate_batch
from illm.utils.context import Context


class _Runner:
    def __init__(self) -> None:
        body = types.SimpleNamespace(
            model=self._run_body,
            lm_head=types.SimpleNamespace(weight=torch.eye(4)),
        )
        self.model = body
        self.block_size = 2
        self.config = types.SimpleNamespace(num_kv_blocks=4)
        self.block_tables: list[list[int]] = []
        self.calls: list[tuple[tuple[int, ...], list[list[int]]]] = []

    def prepare_prefill(self, seqs, query_lengths):
        self.block_tables = [list(seq.block_table) for seq in seqs]
        lengths = tuple(query_lengths)
        self.calls.append((lengths, self.block_tables))
        input_ids = torch.tensor(
            [
                token
                for seq, length in zip(seqs, lengths)
                for token in seq.token_ids[
                    seq.num_computed_tokens : seq.num_computed_tokens + length
                ]
            ],
            dtype=torch.int64,
        )
        positions = torch.cat([
            torch.arange(seq.num_computed_tokens, seq.num_computed_tokens + length)
            for seq, length in zip(seqs, lengths)
        ])
        context = Context(
            is_prefill=True,
            sample_indices=torch.tensor([sum(lengths[:i + 1]) - 1 for i in range(len(lengths))]),
            query_lengths=lengths,
            sequence_lengths=tuple(
                seq.num_computed_tokens + length
                for seq, length in zip(seqs, lengths)
            ),
        )
        return input_ids, positions, context

    @staticmethod
    def _run_body(input_ids, positions):
        del positions
        return torch.nn.functional.one_hot(input_ids, num_classes=4).float()


class QualityEvalTests(unittest.TestCase):
    def test_candidate_scoring_assigns_distinct_temporary_pages(self):
        runner = _Runner()
        llm = types.SimpleNamespace(model_runner=runner)
        candidates = [
            Candidate("first", 0, [0, 1], [1]),
            Candidate("second", 1, [2, 3], [3]),
        ]

        scores = _score_candidate_batch(
            llm,
            candidates,
            logit_chunk_size=2,
            max_prefill_tokens=4,
        )

        self.assertEqual(runner.calls, [((2, 2), [[0], [1]])])
        self.assertEqual(scores[("first", 0)]["tokens"], 1)
        self.assertEqual(scores[("second", 1)]["tokens"], 1)

    def test_candidate_scoring_chunks_one_long_candidate(self):
        runner = _Runner()
        runner.config.num_kv_blocks = 3
        llm = types.SimpleNamespace(model_runner=runner)
        candidate = Candidate("long", 0, [0, 1, 2, 3, 0], [3, 0])

        scores = _score_candidate_batch(
            llm,
            [candidate],
            logit_chunk_size=1,
            max_prefill_tokens=2,
        )

        self.assertEqual(
            runner.calls,
            [((2,), [[0, 1, 2]]), ((2,), [[0, 1, 2]]), ((1,), [[0, 1, 2]])],
        )
        self.assertEqual(scores[("long", 0)]["tokens"], 2)


if __name__ == "__main__":
    unittest.main()
