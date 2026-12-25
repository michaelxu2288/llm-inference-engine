import json
import unittest
from types import SimpleNamespace
from typing import cast

from fastapi import Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from illm.serve.api_server import completions
from illm.sampling_params import SamplingParams
from illm.serve.protocol import CompletionRequest, StreamOptions, to_sampling_params


class ProtocolTests(unittest.TestCase):
    def test_ignore_eos_and_stream_usage_are_accepted(self):
        request = CompletionRequest(
            model="test",
            prompt="meaningful prompt",
            max_tokens=7,
            stream=True,
            stream_options=StreamOptions(include_usage=True),
            ignore_eos=True,
        )

        params = to_sampling_params(request)

        self.assertEqual(params.max_tokens, 7)
        self.assertTrue(params.ignore_eos)
        self.assertIsNotNone(request.stream_options)
        assert request.stream_options is not None
        self.assertTrue(request.stream_options.include_usage)

    def test_completion_prompt_accepts_strict_token_ids(self):
        request = CompletionRequest(model="test", prompt=[3, 1, 4])
        self.assertEqual(request.prompt, [3, 1, 4])

        for invalid in ([1, True], [1, 2.5], [1, "2"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                CompletionRequest(model="test", prompt=invalid)


class StreamingUsageTests(unittest.IsolatedAsyncioTestCase):
    async def test_token_id_completion_bypasses_tokenizer_and_reports_exact_usage(self):
        class Tokenizer:
            def encode(self, prompt):
                raise AssertionError("token-ID prompts must not be retokenized")

            def __len__(self):
                return 100

        class Engine:
            healthy = True
            max_model_len = 32
            tokenizer = Tokenizer()
            sampling_params: SamplingParams | None = None
            prompt_token_ids: list[int] | None = None

            def generate(self, prompt_token_ids, sampling_params):
                self.prompt_token_ids = prompt_token_ids
                self.sampling_params = sampling_params

                async def output():
                    yield SimpleNamespace(
                        text="answer",
                        finished=True,
                        finish_reason="length",
                        num_completion_tokens=4,
                    )

                return output()

        engine = Engine()
        http_request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(engine=engine)),
        )
        request = CompletionRequest(
            model="test",
            prompt=[7, 8, 9],
            max_tokens=4,
            stream=True,
            stream_options=StreamOptions(include_usage=True),
            ignore_eos=True,
        )

        response = await completions(request, cast(Request, http_request))
        self.assertIsInstance(response, StreamingResponse)
        response = cast(StreamingResponse, response)
        chunks = []
        async for part in response.body_iterator:
            chunks.append(part.decode() if isinstance(part, bytes) else part)
        body = "".join(chunks)
        data = [
            line.removeprefix("data: ")
            for line in body.splitlines()
            if line.startswith("data: ")
        ]

        self.assertEqual(data[-1], "[DONE]")
        usage_event = json.loads(data[-2])
        self.assertEqual(usage_event["choices"], [])
        self.assertEqual(usage_event["usage"], {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
        })
        self.assertIsNotNone(engine.sampling_params)
        assert engine.sampling_params is not None
        self.assertTrue(engine.sampling_params.ignore_eos)
        self.assertEqual(engine.prompt_token_ids, [7, 8, 9])


if __name__ == "__main__":
    unittest.main()
