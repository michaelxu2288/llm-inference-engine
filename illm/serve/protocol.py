"""The OpenAI-compatible request schemas, and the mapping onto illm's SamplingParams."""
import math

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from illm.sampling_params import SamplingParams

DEFAULT_MAX_TOKENS = 512
MAX_TEMPERATURE = 2.0


class UnsupportedParam(ValueError):
    """A request asked for something this engine cannot do. Becomes a 400."""


class ChatMessage(BaseModel):
    role: str
    content: str


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    include_usage: bool = False


class CompletionRequestBase(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    temperature: float = 1.0
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    # Non-standard but widely used by serving benchmarks. It is opt-in so
    # normal API requests retain EOS stopping behavior.
    ignore_eos: bool = False

    # illm's sampler only implements temperature, so everything below is declared purely so
    # that we can *reject* it. Each default is the value that makes the knob a no-op, which is
    # also what OpenAI clients send when the caller omits it. Quietly ignoring top_p would change
    # the output distribution behind the client's back with no way for them to notice.
    top_p: float = 1.0
    n: int = 1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop: str | list[str] | None = None
    seed: int | None = None
    top_k: int | None = None
    logprobs: int | bool | None = None
    logit_bias: dict | None = None


class ChatCompletionRequest(CompletionRequestBase):
    messages: list[ChatMessage] = Field(min_length=1)  # apply_chat_template raises on []


class CompletionRequest(CompletionRequestBase):
    # The legacy completions API permits one prompt as either text or token
    # IDs. Token IDs let trace-driven benchmarks reproduce an exact input
    # length without a decode/encode round trip changing token boundaries.
    prompt: str | list[StrictInt]


# The values that mean "the caller does not want this knob". A field may have several: a client
# that serializes defaults rather than omitting them sends `logprobs: false` and `stop: []`, which
# ask for nothing and must not be rejected.
NOOP = {
    "top_p": (1.0,),
    "n": (1,),
    "presence_penalty": (0.0,),
    "frequency_penalty": (0.0,),
    "stop": (None, [], ""),
    "seed": (None,),
    "top_k": (None,),
    "logprobs": (None, False, 0),
    "logit_bias": (None, {}),
}


def to_sampling_params(req: CompletionRequestBase) -> SamplingParams:
    unsupported = sorted(k for k, noops in NOOP.items() if getattr(req, k) not in noops)
    if unsupported:
        raise UnsupportedParam(
            f"illm supports only temperature, max_tokens, and ignore_eos; got {unsupported}"
        )
    # NaN slips past a plain `< 0` test and then trips an assert deeper in the engine; inf makes
    # every logit equal, i.e. uniform-random tokens.
    if not math.isfinite(req.temperature) or not 0.0 <= req.temperature <= MAX_TEMPERATURE:
        raise UnsupportedParam(f"temperature must be between 0 and {MAX_TEMPERATURE}")
    # `or` would read an explicit 0 as "not provided" and quietly hand back the default.
    max_tokens = req.max_tokens if req.max_tokens is not None else req.max_completion_tokens
    if max_tokens is None:
        max_tokens = DEFAULT_MAX_TOKENS
    if max_tokens < 1:
        raise UnsupportedParam("max_tokens must be >= 1")
    return SamplingParams(
        temperature=req.temperature,
        max_tokens=max_tokens,
        ignore_eos=req.ignore_eos,
    )
