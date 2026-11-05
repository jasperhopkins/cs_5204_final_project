"""Scripted OpenAI-compatible inference server: a deterministic stand-in for vLLM.

    regal-mock-llm --script scripts/mock/toy_primes.json --port 8100

Reply *i* of the script is returned to any request whose conversation already holds
*i* assistant messages, so a mini-SWE-agent session (text actions) replays the
script step by step, and concurrent sessions don't interfere. Each reply carries the
command the agent will run and the regime that command is known to have
(``expect``), which gives the mock deployment ground truth for every tool step.

Latency follows a simple vLLM-like model, prefill plus decode:

    TTFT  = ttft_ms + uncached_prompt_tokens * prefill_ms_per_1k / 1000
    decode = completion_tokens * tpot_ms * (1 + batch_slowdown * (in_flight - 1))

Token counts are estimated as chars/4. A prompt prefix (a run of leading messages)
seen in an earlier request counts as cached, mimicking vLLM's prefix cache, so
``prompt_tokens_details.cached_tokens`` behaves the way it does for real agent loops.
``--cache-tokens`` bounds the cache (least recently used prefixes are evicted, like
vLLM's KV blocks), and ``--max-num-seqs`` caps the requests decoded at once; the rest
wait in a queue, as in vLLM's scheduler. ``GET /metrics`` exports vLLM's load and
prefix-cache metrics under vLLM's names, so a pool of mock servers can stand in for
vLLM workers behind the router.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

ACTION_FENCE = "mswea_bash_command"  # mini-SWE-agent's text-action code fence


@dataclass(slots=True)
class LatencyModel:
    ttft_ms: float = 25.0
    prefill_ms_per_1k: float = 40.0
    tpot_ms: float = 12.0
    batch_slowdown: float = 0.15


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def render_reply(reply: dict[str, Any]) -> str:
    return f"THOUGHT: {reply.get('thought', '')}\n\n```{ACTION_FENCE}\n{reply['command']}\n```"


class PrefixCache:
    """Remembers message-prefix hashes of past prompts, LRU-bounded by tokens.

    Each prefix entry holds the tokens of its last message, so the cache's token count
    is what vLLM would hold in KV blocks for the same prompts.
    """

    def __init__(self, capacity_tokens: int = 0) -> None:
        self.capacity = capacity_tokens  # 0: unbounded
        self._seen: OrderedDict[str, int] = OrderedDict()
        self.tokens = 0
        self.queries = 0  # prompt tokens looked up (vllm:prefix_cache_queries)
        self.hits = 0  # of which served from the cache (vllm:prefix_cache_hits)

    def lookup_and_insert(self, messages: list[dict[str, Any]]) -> tuple[int, int]:
        """Returns (prompt_tokens, cached_tokens) and caches every prefix of this prompt."""
        h = hashlib.sha256()
        total = cached = 0
        prefix_hit = True
        for msg in messages:
            content = msg.get("content")
            text = content if isinstance(content, str) else json.dumps(content)
            h.update(f"{msg.get('role')}\0{text}\0".encode())
            tokens = estimate_tokens(text) + 4  # role and separator overhead
            total += tokens
            key = h.hexdigest()
            if prefix_hit and key in self._seen:
                cached += tokens
                self._seen.move_to_end(key)
            else:
                prefix_hit = False
                if key in self._seen:  # a later prefix survived an earlier one's eviction
                    self._seen.move_to_end(key)
                else:
                    self._seen[key] = tokens
                    self.tokens += tokens
        while self.capacity and self.tokens > self.capacity and self._seen:
            self.tokens -= self._seen.popitem(last=False)[1]
        self.queries += total
        self.hits += cached
        return total, cached

    def usage(self) -> float:
        return self.tokens / self.capacity if self.capacity else 0.0


def create_app(
    script: dict[str, Any],
    latency: LatencyModel,
    cache_tokens: int = 0,
    max_num_seqs: int = 0,
) -> Starlette:
    replies = script["replies"]
    model = script.get("model", "mock/scripted")
    cache = PrefixCache(cache_tokens)
    # in_flight: requests being decoded; waiting: queued for a decode slot.
    state = {"in_flight": 0, "waiting": 0, "requests": 0, "prompt_tokens": 0, "gen_tokens": 0}
    slots = asyncio.Semaphore(max_num_seqs) if max_num_seqs > 0 else None

    @asynccontextmanager
    async def decode_slot():
        if slots is not None:
            state["waiting"] += 1
            try:
                await slots.acquire()
            finally:
                state["waiting"] -= 1
        state["in_flight"] += 1
        try:
            yield
        finally:
            state["in_flight"] -= 1
            if slots is not None:
                slots.release()

    async def models(request: Request) -> JSONResponse:
        return JSONResponse(
            {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "regal"}]}
        )

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"ok": True, **state})

    async def metrics(request: Request) -> PlainTextResponse:
        lines = [
            f'vllm:num_requests_running{{model_name="{model}"}} {state["in_flight"]}',
            f'vllm:num_requests_waiting{{model_name="{model}"}} {state["waiting"]}',
            f'vllm:kv_cache_usage_perc{{model_name="{model}"}} {cache.usage()}',
            f'vllm:prefix_cache_queries_total{{model_name="{model}"}} {cache.queries}',
            f'vllm:prefix_cache_hits_total{{model_name="{model}"}} {cache.hits}',
            f'vllm:prompt_tokens_total{{model_name="{model}"}} {state["prompt_tokens"]}',
            f'vllm:generation_tokens_total{{model_name="{model}"}} {state["gen_tokens"]}',
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    async def chat(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        idx = sum(1 for m in messages if m.get("role") == "assistant")
        reply = replies[min(idx, len(replies) - 1)]
        content = render_reply(reply)
        prompt_tokens, cached = cache.lookup_and_insert(messages)
        completion = estimate_tokens(content)
        if body.get("max_tokens"):
            completion = min(completion, int(body["max_tokens"]))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
        }
        ttft_s = latency.ttft_ms + (prompt_tokens - cached) * latency.prefill_ms_per_1k / 1000
        ttft_s /= 1000
        rid = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        state["requests"] += 1
        state["prompt_tokens"] += prompt_tokens
        state["gen_tokens"] += completion

        def tpot_s() -> float:
            slow = 1 + latency.batch_slowdown * max(0, state["in_flight"] - 1)
            return latency.tpot_ms * slow / 1000

        def message_payload() -> dict[str, Any]:
            return {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            }

        if not body.get("stream"):
            async with decode_slot():
                await asyncio.sleep(ttft_s)
                await asyncio.sleep(completion * tpot_s())
            return JSONResponse(message_payload())

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        def chunk(delta: dict[str, Any], finish: str | None = None, **extra) -> bytes:
            payload = {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }
            return f"data: {json.dumps(payload)}\n\n".encode()

        async def stream():
            async with decode_slot():
                await asyncio.sleep(ttft_s)
                yield chunk({"role": "assistant", "content": ""})
                piece = 16  # characters per chunk, about 4 tokens
                for i in range(0, len(content), piece):
                    text = content[i : i + piece]
                    await asyncio.sleep(estimate_tokens(text) * tpot_s())
                    yield chunk({"content": text})
                yield chunk({}, "stop")
                if include_usage:
                    yield (
                        "data: "
                        + json.dumps({"id": rid, "object": "chat.completion.chunk",
                                      "created": created, "model": model, "choices": [],
                                      "usage": usage})
                        + "\n\n"
                    ).encode()  # fmt: skip
                yield b"data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return Starlette(
        routes=[
            Route("/v1/models", models),
            Route("/health", health),
            Route("/metrics", metrics),
            Route("/v1/chat/completions", chat, methods=["POST"]),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--script", required=True, type=Path, help="JSON: {model, replies: [...]}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    d = LatencyModel()  # slots dataclass: class attributes are descriptors, not defaults
    ap.add_argument("--ttft-ms", type=float, default=d.ttft_ms)
    ap.add_argument("--prefill-ms-per-1k", type=float, default=d.prefill_ms_per_1k)
    ap.add_argument("--tpot-ms", type=float, default=d.tpot_ms)
    ap.add_argument("--batch-slowdown", type=float, default=d.batch_slowdown)
    ap.add_argument("--cache-tokens", type=int, default=0, help="prefix-cache size; 0: unbounded")
    ap.add_argument("--max-num-seqs", type=int, default=0, help="decode slots; 0: unlimited")
    args = ap.parse_args()
    latency = LatencyModel(args.ttft_ms, args.prefill_ms_per_1k, args.tpot_ms, args.batch_slowdown)
    script = json.loads(args.script.read_text())
    app = create_app(script, latency, args.cache_tokens, args.max_num_seqs)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
