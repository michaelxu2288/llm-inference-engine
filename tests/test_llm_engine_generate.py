import unittest

from illm.engine.llm_engine import LLMEngine, RequestOutput
from illm.sampling_params import SamplingParams


class _Tokenizer:
    def __init__(self):
        self.encoded: list[str] = []

    def encode(self, prompt: str) -> list[int]:
        self.encoded.append(prompt)
        return [3, 1, 4]

    def decode(self, token_ids: list[int]) -> str:
        return ",".join(str(token_id) for token_id in token_ids)


class _OfflineHarness(LLMEngine):
    def __init__(self, batches: list[tuple[list[RequestOutput], int]]):
        self.tokenizer = _Tokenizer()
        self._batches = batches
        self._batch_index = 0
        self._request_ids = iter((41, 7))
        self.requests: list[tuple[str | list[int], SamplingParams]] = []

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
    ) -> int:
        self.requests.append((prompt, sampling_params))
        return next(self._request_ids)

    def step(self) -> tuple[list[RequestOutput], int]:
        batch = self._batches[self._batch_index]
        self._batch_index += 1
        return batch

    def is_finished(self) -> bool:
        return self._batch_index == len(self._batches)


class _AdmissionHarness(LLMEngine):
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.admitted = []

    def add_seq(self, seq):
        self.admitted.append(seq)


class AddRequestTests(unittest.TestCase):
    def test_text_prompt_is_tokenized_and_forwarded_to_add_seq(self):
        engine = _AdmissionHarness()
        params = SamplingParams(temperature=0, max_tokens=7)

        seq_id = engine.add_request("prompt", params)

        self.assertEqual(engine.tokenizer.encoded, ["prompt"])
        self.assertEqual(len(engine.admitted), 1)
        self.assertEqual(engine.admitted[0].prompt_token_ids, [3, 1, 4])
        self.assertEqual(seq_id, engine.admitted[0].seq_id)

    def test_token_ids_bypass_tokenizer(self):
        engine = _AdmissionHarness()

        seq_id = engine.add_request([8, 6], SamplingParams())

        self.assertEqual(engine.tokenizer.encoded, [])
        self.assertEqual(engine.admitted[0].prompt_token_ids, [8, 6])
        self.assertEqual(seq_id, engine.admitted[0].seq_id)


class OfflineGenerateTests(unittest.TestCase):
    def test_collects_step_deltas_and_preserves_input_order(self):
        first_params = SamplingParams(temperature=0, max_tokens=3)
        second_params = SamplingParams(temperature=0, max_tokens=2)
        engine = _OfflineHarness(
            [
                (
                    [
                        RequestOutput(7, [20], False, None),
                        RequestOutput(41, [10], False, None),
                    ],
                    5,
                ),
                (
                    [
                        RequestOutput(41, [11, 12], True, "length"),
                        RequestOutput(7, [21], True, "stop"),
                    ],
                    -3,
                ),
            ]
        )

        outputs = engine.generate(
            ["first", "second"],
            [first_params, second_params],
            use_tqdm=False,
        )

        self.assertEqual(
            outputs,
            [
                {"text": "10,11,12", "token_ids": [10, 11, 12]},
                {"text": "20,21", "token_ids": [20, 21]},
            ],
        )
        self.assertEqual(
            engine.requests,
            [("first", first_params), ("second", second_params)],
        )

    def test_empty_input_and_parameter_count_validation(self):
        engine = _OfflineHarness([])
        params = SamplingParams()

        self.assertEqual(engine.generate([], params, use_tqdm=False), [])
        with self.assertRaisesRegex(ValueError, "one entry per prompt"):
            engine.generate(["first", "second"], [params], use_tqdm=False)
        self.assertEqual(engine.requests, [])


if __name__ == "__main__":
    unittest.main()
