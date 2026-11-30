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

``--host-cpu-ms`` > 0 switches to an *engine* model of vLLM's engine core: one host
thread runs every step for the whole batch. A step first burns ``host_cpu_ms`` of real
CPU (scheduling, sampling, detokenizing), then "runs the GPU" (sleeps) for one decode
step plus the prefill of any request that joined. When the host's CPUs are contended
(e.g. tool sandboxes pinned to the same cores, ``--cpuset``), the CPU part stretches
and every request in the batch slows: the CPU-starves-GPU effect of Raj et al.
``/metrics`` then also reports ``regal:engine_host_stretch``, the host part's wall time
over its CPU time (1.0 = uncontended).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import threading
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
    host_cpu_ms: float = 0.0  # > 0: engine model (see module docstring)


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


class _Seq:
    __slots__ = ("prefill_s", "tokens", "done", "started", "loop", "queue")

    def __init__(self, prefill_s: float, tokens: int, loop: asyncio.AbstractEventLoop) -> None:
        self.prefill_s = prefill_s
        self.tokens = tokens
        self.done = 0
        self.started = False
        self.loop = loop
        self.queue: asyncio.Queue[int] = asyncio.Queue()  # tokens done so far; 0 = first byte


class Engine:
    """One host loop for all requests, as in vLLM's engine core (see module docstring)."""

    def __init__(self, latency: LatencyModel) -> None:
        self.latency = latency
        self._active: list[_Seq] = []
        self._cond = threading.Condition()
        self.steps = 0
        self.host_cpu_s = 0.0
        self.host_wall_s = 0.0
        self.busy_s = 0.0  # wall time spent in steps: the "GPU" is busy
        self._thread: threading.Thread | None = None

    def submit(self, prefill_s: float, tokens: int) -> _Seq:
        seq = _Seq(prefill_s, max(1, tokens), asyncio.get_running_loop())
        with self._cond:
            self._active.append(seq)
            self._cond.notify()
            # The loop thread exits when idle, so none outlives the work (a stray thread
            # makes a later fork() in the same process unsafe); restart it here.
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name="engine")
                self._thread.start()
        return seq

    def stretch(self) -> float:
        return self.host_wall_s / self.host_cpu_s if self.host_cpu_s else 1.0

    def _run(self) -> None:
        lat = self.latency
        while True:
            with self._cond:
                if not self._active:
                    self._cond.wait(timeout=0.2)
                if not self._active:
                    self._thread = None
                    return
                batch = list(self._active)
            # Host part: real CPU work, so it slows down when the cores are contended.
            step0 = w0 = time.monotonic()
            c0 = time.thread_time()
            end = c0 + lat.host_cpu_ms / 1000
            while time.thread_time() < end:
                pass
            self.host_wall_s += time.monotonic() - w0
            self.host_cpu_s += time.thread_time() - c0
            # GPU part: one decode step for the batch, plus prefill for newcomers.
            gpu_s = lat.tpot_ms * (1 + lat.batch_slowdown * (len(batch) - 1)) / 1000
            gpu_s += sum(s.prefill_s for s in batch if not s.started)
            time.sleep(gpu_s)
            self.steps += 1
            self.busy_s += time.monotonic() - step0
            finished = []
            for s in batch:
                if not s.started:
                    s.started = True
                else:
                    s.done += 1
                s.loop.call_soon_threadsafe(s.queue.put_nowait, s.done)
                if s.done >= s.tokens:
                    finished.append(s)
            if finished:
                with self._cond:
                    for s in finished:
                        self._active.remove(s)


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
    engine: Engine | None = None  # started on first use, inside the server's loop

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
        if engine is not None:
            lines += [
                f"regal:engine_steps_total {engine.steps}",
                f"regal:engine_host_cpu_seconds_total {engine.host_cpu_s:.6f}",
                f"regal:engine_host_wall_seconds_total {engine.host_wall_s:.6f}",
                f"regal:engine_host_stretch {engine.stretch():.4f}",
                f"regal:engine_busy_seconds_total {engine.busy_s:.6f}",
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

        nonlocal engine
        if latency.host_cpu_ms > 0 and engine is None:
            engine = Engine(latency)
        # Engine mode: TTFT's fixed part is the host step; the rest is GPU prefill.
        prefill_s = max(0.0, ttft_s - latency.ttft_ms / 1000)

        if engine is not None and not body.get("stream"):
            async with decode_slot():
                seq = engine.submit(prefill_s, completion)
                while await seq.queue.get() < seq.tokens:
                    pass
            return JSONResponse(message_payload())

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
                piece = 16  # characters per chunk, about 4 tokens
                if engine is not None:
                    seq = engine.submit(prefill_s, completion)
                    await seq.queue.get()  # prefill done
                    yield chunk({"role": "assistant", "content": ""})
                    sent = 0
                    while sent < len(content):
                        done = await seq.queue.get()
                        upto = len(content) if done >= seq.tokens else done * 4
                        if upto - sent >= piece or done >= seq.tokens:
                            yield chunk({"content": content[sent:upto]})
                            sent = upto
                    while seq.done < seq.tokens:  # content shorter than the token count
                        await seq.queue.get()
                else:
                    await asyncio.sleep(ttft_s)
                    yield chunk({"role": "assistant", "content": ""})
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
    ap.add_argument("--host-cpu-ms", type=float, default=0.0,
                    help="engine model: real CPU per engine step (0: off)")  # fmt: skip
    ap.add_argument("--cpuset", help="pin this server to these CPUs, e.g. 8-11")
    args = ap.parse_args()
    if args.cpuset:
        from regal.tools.node import parse_cpuset

        os.sched_setaffinity(0, parse_cpuset(args.cpuset))
    latency = LatencyModel(
        args.ttft_ms, args.prefill_ms_per_1k, args.tpot_ms, args.batch_slowdown, args.host_cpu_ms
    )
    script = json.loads(args.script.read_text())
    app = create_app(script, latency, args.cache_tokens, args.max_num_seqs)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
