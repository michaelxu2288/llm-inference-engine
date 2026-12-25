"""An OpenAI-compatible HTTP server for illm.

    python serve.py --model Qwen/Qwen3-30B-A3B-FP8

Then point any OpenAI client at http://localhost:8000/v1. Requests that arrive while others are
already generating join the running batch -- watch the `[engine] running=` log to see it happen.
"""
import argparse
import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager, suppress

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from illm.config import parse_engine_options
from illm.serve.async_engine import AsyncLLMEngine
from illm.serve.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    UnsupportedParam,
    to_sampling_params,
)

args: argparse.Namespace | None = None  # set by main() before uvicorn starts
DEFAULT_MODEL_REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"


def get_server_args() -> argparse.Namespace:
    if args is None:
        raise RuntimeError("server arguments are not initialized")
    return args


@asynccontextmanager
async def lifespan(app: FastAPI):
    server_args = get_server_args()
    engine = await AsyncLLMEngine.launch(
        server_args.model,
        log_stats=not server_args.no_log_stats,
        max_num_seqs=server_args.max_num_seqs,
        max_num_batched_tokens=server_args.max_num_batched_tokens,
        max_model_len=server_args.max_model_len,
        block_size=server_args.block_size,
        num_kv_blocks=server_args.num_kv_blocks,
        enable_prefix_caching=not server_args.disable_prefix_caching,
        batching_policy=server_args.batching_policy,
        decode_iterations=server_args.decode_iterations,
        **parse_engine_options(server_args.engine_option),
    )
    engine.start()
    app.state.engine = engine
    yield
    await engine.shutdown()


app = FastAPI(lifespan=lifespan)


@app.exception_handler(UnsupportedParam)
async def unsupported_param(request: Request, exc: UnsupportedParam):
    return JSONResponse(status_code=400, content={"error": {"message": str(exc), "type": "invalid_request_error"}})


def admit(engine: AsyncLLMEngine, prompt_token_ids: list[int], max_tokens: int):
    """Reject requests the engine cannot serve. Each check here is a way it would otherwise die."""
    if not prompt_token_ids:
        raise UnsupportedParam("prompt is empty")  # Sequence reads token_ids[-1] on construction
    total = len(prompt_token_ids) + max_tokens
    if total > engine.max_model_len:
        # RoPE positions are sized to max_model_len, so overflowing it fails mid-decode, after
        # other requests in the batch have already committed tokens.
        raise UnsupportedParam(f"prompt + max_tokens = {total} exceeds max_model_len {engine.max_model_len}")


def get_engine(request: Request) -> AsyncLLMEngine:
    engine = request.app.state.engine
    if not engine.healthy:
        raise HTTPException(status_code=503, detail="engine is dead")
    return engine


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/health")
async def health(request: Request):
    healthy = request.app.state.engine.healthy
    return JSONResponse(status_code=200 if healthy else 503, content={"status": "ok" if healthy else "dead"})


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": get_server_args().served_model_name, "object": "model", "owned_by": "illm"}]}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    engine = get_engine(request)
    sampling_params = to_sampling_params(req)
    prompt_token_ids = engine.tokenizer.apply_chat_template(
        [m.model_dump() for m in req.messages], tokenize=True, add_generation_prompt=True,
    )
    admit(engine, prompt_token_ids, sampling_params.max_tokens)

    request_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    generator = engine.generate(prompt_token_ids, sampling_params)

    def chunk(delta: dict, finish_reason: str | None) -> dict:
        return {
            "id": request_id, "object": "chat.completion.chunk", "created": created, "model": req.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    if req.stream:
        async def stream():
            num_completion_tokens = 0
            try:
                yield sse(chunk({"role": "assistant"}, None))
                async for delta in generator:
                    num_completion_tokens = delta.num_completion_tokens
                    if delta.text:
                        yield sse(chunk({"content": delta.text}, None))
                    if delta.finished:
                        yield sse(chunk({}, delta.finish_reason))
                if req.stream_options is not None and req.stream_options.include_usage:
                    yield sse({
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [],
                        "usage": usage(len(prompt_token_ids), num_completion_tokens),
                    })
                yield "data: [DONE]\n\n"
            finally:
                await generator.aclose()  # a client disconnect lands here, and aborts the sequence
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    text, finish_reason, num_completion_tokens = await collect(generator, request)
    return {
        "id": request_id, "object": "chat.completion", "created": created, "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        "usage": usage(len(prompt_token_ids), num_completion_tokens),
    }


@app.post("/v1/completions")
async def completions(req: CompletionRequest, request: Request):
    engine = get_engine(request)
    sampling_params = to_sampling_params(req)
    if isinstance(req.prompt, str):
        prompt_token_ids = engine.tokenizer.encode(req.prompt)
    else:
        # Preserve caller-supplied token IDs exactly. In particular, do not
        # decode and retokenize them: that round trip is not guaranteed to keep
        # the same IDs for every tokenizer.
        prompt_token_ids = list(req.prompt)
        vocabulary_size = len(engine.tokenizer)
        if any(token_id < 0 or token_id >= vocabulary_size for token_id in prompt_token_ids):
            raise UnsupportedParam(
                f"prompt token IDs must be between 0 and {vocabulary_size - 1}"
            )
    admit(engine, prompt_token_ids, sampling_params.max_tokens)

    request_id = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    generator = engine.generate(prompt_token_ids, sampling_params)

    def chunk(text: str, finish_reason: str | None) -> dict:
        return {
            "id": request_id, "object": "text_completion", "created": created, "model": req.model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
        }

    if req.stream:
        async def stream():
            num_completion_tokens = 0
            try:
                async for delta in generator:
                    num_completion_tokens = delta.num_completion_tokens
                    if delta.text:
                        yield sse(chunk(delta.text, None))
                    if delta.finished:
                        yield sse(chunk("", delta.finish_reason))
                if req.stream_options is not None and req.stream_options.include_usage:
                    yield sse({
                        "id": request_id,
                        "object": "text_completion",
                        "created": created,
                        "model": req.model,
                        "choices": [],
                        "usage": usage(len(prompt_token_ids), num_completion_tokens),
                    })
                yield "data: [DONE]\n\n"
            finally:
                await generator.aclose()
        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    text, finish_reason, num_completion_tokens = await collect(generator, request)
    return {
        "id": request_id, "object": "text_completion", "created": created, "model": req.model,
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
        "usage": usage(len(prompt_token_ids), num_completion_tokens),
    }


async def collect(generator, request: Request) -> tuple[str, str, int]:
    """Drain the generator, but give up early if the client goes away.

    A streaming response notices a disconnect by itself -- the next write fails, the response task
    is cancelled, and closing the generator aborts the sequence. A plain response gets no such
    signal: Starlette runs the handler to completion regardless. So we poll, or a client that hangs
    up would leave its sequence decoding to max_tokens, holding KV blocks nobody will ever read.
    """
    parts, finish_reason, num_completion_tokens = [], "length", 0

    async def drain():
        nonlocal finish_reason, num_completion_tokens
        async for delta in generator:
            parts.append(delta.text)
            num_completion_tokens = delta.num_completion_tokens
            if delta.finished:
                finish_reason = delta.finish_reason

    async def until_disconnected():
        while not await request.is_disconnected():
            await asyncio.sleep(0.2)

    drain_task = asyncio.create_task(drain())
    watch_task = asyncio.create_task(until_disconnected())
    try:
        await asyncio.wait([drain_task, watch_task], return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Cancelling the drain throws into generate() at its yield, running the finally that aborts
        # the sequence. Await it before closing, or aclose() hits a still-running generator.
        for task in (drain_task, watch_task):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        await generator.aclose()
    if drain_task.done() and not drain_task.cancelled():
        error = drain_task.exception()
        if error is not None:
            raise error  # the engine died; surface it as a 500 rather than empty text
    return "".join(parts), finish_reason, num_completion_tokens


def usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def main():
    global args
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for illm")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-30B-A3B-FP8",
        help="HF repo id or local path",
    )
    parser.add_argument(
        "--model-revision",
        default=DEFAULT_MODEL_REVISION,
        help="immutable Hugging Face revision used when --model is an ID",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="resolve a model ID only from the local Hugging Face cache",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=16384,
        help="maximum input tokens in one chunked-prefill call",
    )
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="token rows in each physical KV-cache block",
    )
    parser.add_argument(
        "--num-kv-blocks",
        type=int,
        default=None,
        help="physical KV-cache blocks (default: enough for max_num_seqs full requests)",
    )
    parser.add_argument(
        "--disable-prefix-caching",
        action="store_true",
        help="free completed prompt blocks instead of retaining them for reuse",
    )
    parser.add_argument(
        "--batching-policy",
        choices=("fcfs", "sjf"),
        default="fcfs",
        help="order requests within a prefill or decode batch",
    )
    parser.add_argument(
        "--decode-iterations",
        type=int,
        default=1,
        help="decode model calls per scheduling decision (higher is less responsive)",
    )
    parser.add_argument("--engine-option", action="append", default=[])
    parser.add_argument("--no-log-stats", action="store_true")
    args = parser.parse_args()

    args.served_model_name = args.model
    if not os.path.isdir(args.model):
        # The engine needs a real directory; resolve the repo id against the HF cache.
        from huggingface_hub import snapshot_download
        args.model = snapshot_download(
            args.model,
            revision=args.model_revision,
            local_files_only=args.offline,
        )

    # The app object rather than an import string: one process, one engine, one GPU. --workers >1
    # or --reload would load a second copy of the model into the same GPU.
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
