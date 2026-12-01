"""REGAL inference router: one OpenAI-compatible endpoint in front of a pool of workers.

    regal-router --worker http://127.0.0.1:8000 --worker http://10.0.0.6:8000 \\
        --policy cache_aware --port 8080 --log traces/router.jsonl
    regal-router --discover dns://vllm.regal.svc.cluster.local:8000     # Kubernetes

Completion requests are routed by the policy (:mod:`regal.router.policy`) and relayed
unchanged, streaming included. Every response carries ``x-regal-worker`` (who served
it) and ``x-regal-route`` (``policy:reason``); the LLM proxy records the former in its
StepEvents. A worker that refuses the connection is marked down and the request is
retried once on another worker; nothing is retried once the worker has accepted the
request, since completions are not idempotent.

The session id (``x-regal-session``, which the LLM proxy forwards with
``--forward-session``) only matters to the ``session`` policy and the decision log;
``cache_aware`` routes on the prompt itself.

Each routed request appends one line to ``--log``: the decision (policy, reason, worker,
matched prefix, loads at decision time) and the outcome (status, TTFT, duration, prompt
and cached tokens), from which the evaluation computes cache reuse and redundant
prefill per policy.

Per session the router also keeps what its LLM calls cost (calls, prompt, cached and
completion tokens, seconds in flight) and serves it at ``GET /v1/sessions/{id}``; the
scheduler reads it when a session ends to learn the workload's GPU demand (D2). The
most recent ``SESSION_KEEP`` sessions are kept.

Other endpoints: ``GET /v1/models`` (union over healthy workers), ``GET /v1/router``
(pool and policy state as JSON), ``GET /metrics`` (Prometheus), ``GET /healthz``
(process up), ``GET /readyz`` (at least one healthy worker). Anything else is passed
through to a healthy worker.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from regal.events import LlmInfo
from regal.proxy.llm_proxy import (
    COMPLETION_PATHS,
    DROP_RESPONSE_HEADERS,
    parse_json,
    record_completion,
    record_sse_line,
)
from regal.router.policy import (
    POLICIES,
    CacheAware,
    CacheAwareConfig,
    Decision,
    Policy,
    RouteRequest,
)
from regal.router.pool import DnsSource, Worker, WorkerPool
from regal.sessions import session_id_from

# A session's scheduler-assigned worker (regal-scheduler's pairing), by URL or host:port.
# Honoured while that worker is a healthy candidate; otherwise the policy decides.
PIN_HEADER = "x-regal-pin"
_DROP_REQUEST_HEADERS = frozenset(
    {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "upgrade",
     PIN_HEADER}
)  # fmt: skip
WORKER_HEADER = "x-regal-worker"
ROUTE_HEADER = "x-regal-route"
SESSION_KEEP = 20_000


class SessionUsage:
    """LLM cost per session, most recently active ``keep`` sessions."""

    FIELDS = ("calls", "prompt_tokens", "cached_tokens", "completion_tokens", "llm_s")

    def __init__(self, keep: int = SESSION_KEEP) -> None:
        self.keep = keep
        self.sessions: OrderedDict[str, dict[str, float]] = OrderedDict()

    def add(self, session: str, info: LlmInfo, seconds: float, worker: str) -> None:
        u = self.sessions.pop(session, None) or dict.fromkeys(self.FIELDS, 0)
        u["calls"] += 1
        u["prompt_tokens"] += info.prompt_tokens or 0
        u["cached_tokens"] += info.cached_tokens or 0
        u["completion_tokens"] += info.completion_tokens or 0
        u["llm_s"] = round(u["llm_s"] + seconds, 6)
        u["worker"] = worker
        self.sessions[session] = u
        while len(self.sessions) > self.keep:
            self.sessions.popitem(last=False)

    def get(self, session: str) -> dict[str, float] | None:
        return self.sessions.get(session)


def routing_text(path: str, payload: Any) -> str:
    """The prompt as the router sees it: chat messages (and tool schemas, which the chat
    template puts in front) serialized so that a longer conversation extends a shorter
    one's text. Images and other non-text parts are left out."""
    if not isinstance(payload, dict):
        return ""
    if path == "v1/completions":
        prompt = payload.get("prompt")
        return prompt if isinstance(prompt, str) else json.dumps(prompt)
    parts = []
    if payload.get("tools"):
        parts.append(json.dumps(payload["tools"], sort_keys=True, separators=(",", ":")))
    for m in payload.get("messages") or []:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            )
        elif not isinstance(content, str):
            content = json.dumps(content) if content is not None else ""
        if m.get("tool_calls"):
            content += json.dumps(m["tool_calls"], sort_keys=True, separators=(",", ":"))
        parts.append(f"<|{m.get('role')}|>{content}")
    return "".join(parts)


@dataclass
class RouterStats:
    requests: Counter[tuple[str, str]] = field(default_factory=Counter)  # (worker, reason)
    errors: Counter[str] = field(default_factory=Counter)  # worker
    prompt_tokens: Counter[str] = field(default_factory=Counter)
    cached_tokens: Counter[str] = field(default_factory=Counter)
    retries: int = 0
    no_worker: int = 0


class DecisionLog:
    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        with self.path.open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")


def create_app(
    pool: WorkerPool,
    policy: Policy,
    log: DecisionLog | None = None,
    client: httpx.AsyncClient | None = None,
    poll: bool = True,
) -> Starlette:
    log = log or DecisionLog(None)
    stats = RouterStats()
    usage = SessionUsage()
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=None, write=60.0, pool=None),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
        )

    @asynccontextmanager
    async def lifespan(app: Starlette):
        task = None
        if poll:
            await pool.refresh()  # serve with a known pool from the first request
            task = asyncio.create_task(pool.run(policy.maintain))
        yield
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if owns_client:
            await client.aclose()

    async def complete(request: Request) -> Response:
        path = request.path_params["path"]
        if request.method != "POST" or path not in COMPLETION_PATHS:
            return await passthrough(request, path)
        body = await request.body()
        payload = parse_json(body)
        model = payload.get("model") if isinstance(payload, dict) else None
        req = RouteRequest(session_id_from(request.headers), model, routing_text(path, payload))
        headers = {k: v for k, v in request.headers.items() if k not in _DROP_REQUEST_HEADERS}
        stream = isinstance(payload, dict) and bool(payload.get("stream"))

        excluded: set[str] = set()
        for attempt in range(2):
            candidates = [w for w in pool.candidates(model) if w.name not in excluded]
            if not candidates:
                stats.no_worker += 1
                return JSONResponse(
                    {"error": {"message": "regal router: no healthy worker for this model"}},
                    status_code=503,
                )
            t0 = time.monotonic()
            pinned = _pinned(request.headers.get(PIN_HEADER), candidates)
            decision = Decision(pinned, "pinned") if pinned else policy.choose(req, candidates)
            loads = {w.name: w.inflight for w in candidates}
            w = decision.worker
            upstream_req = client.build_request(
                "POST", w.url + "/" + path, params=request.query_params,
                headers=headers, content=body,
            )  # fmt: skip
            w.inflight += 1
            try:
                upstream = await client.send(upstream_req, stream=True)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                w.inflight -= 1
                pool.mark_failed(w)
                policy.forget(w)
                stats.errors[w.name] += 1
                excluded.add(w.name)
                if attempt == 0:
                    stats.retries += 1
                    continue
                return JSONResponse(
                    {"error": {"message": f"regal router: worker unreachable: {exc!r}"}},
                    status_code=502,
                )
            except BaseException:
                w.inflight -= 1
                raise
            break

        w.served += 1
        stats.requests[(w.name, decision.reason)] += 1
        info = LlmInfo(model=model, stream=stream, status_code=upstream.status_code)
        record = {
            "wall_ns": time.time_ns(), "session_id": req.session_id, "model": model,
            "policy": policy.name, "reason": decision.reason, "worker": w.name,
            "match_chars": decision.match_chars, "text_chars": len(req.text),
            "loads": loads, "retried": bool(excluded), "status": upstream.status_code,
        }  # fmt: skip
        resp_headers = {k: v for k, v in upstream.headers.items() if k not in DROP_RESPONSE_HEADERS}
        resp_headers[WORKER_HEADER] = w.name
        resp_headers[ROUTE_HEADER] = f"{policy.name}:{decision.reason}"
        timing: dict[str, float] = {}
        finished = False

        def done() -> None:
            # Runs once per request, however it ends; a leaked in-flight count would
            # skew every later load-based decision.
            nonlocal finished
            if finished:
                return
            finished = True
            w.inflight -= 1
            if upstream.status_code >= 500:
                stats.errors[w.name] += 1
            if info.prompt_tokens:
                stats.prompt_tokens[w.name] += info.prompt_tokens
                stats.cached_tokens[w.name] += info.cached_tokens or 0
            end = time.monotonic()
            if req.session_id and upstream.status_code < 400:
                usage.add(req.session_id, info, end - t0, w.name)
            record.update(
                ttft_ms=round((timing.get("first", end) - t0) * 1000, 3),
                duration_ms=round((end - t0) * 1000, 3),
                prompt_tokens=info.prompt_tokens,
                cached_tokens=info.cached_tokens,
                completion_tokens=info.completion_tokens,
            )
            log.write(record)

        if stream and upstream.status_code == 200:

            async def cleanup() -> None:
                # Starlette runs this even when the client disconnects before the
                # stream starts, when the relay's own finally never runs.
                await upstream.aclose()
                done()

            return StreamingResponse(
                _relay(upstream, info, timing, done),
                status_code=upstream.status_code,
                headers=resp_headers,
                background=BackgroundTask(cleanup),
            )
        try:
            chunks = []
            async for chunk in upstream.aiter_bytes():
                timing.setdefault("first", time.monotonic())
                chunks.append(chunk)
        except BaseException:
            done()
            raise
        finally:
            await upstream.aclose()
        content = b"".join(chunks)
        record_completion(info, parse_json(content))
        return Response(
            content,
            status_code=upstream.status_code,
            headers=resp_headers,
            background=BackgroundTask(done),
        )

    def _pinned(pin: str | None, candidates: list[Worker]) -> Worker | None:
        if not pin:
            return None
        pin = pin.strip().rstrip("/")
        return next((w for w in candidates if pin in (w.url, w.name)), None)

    async def passthrough(request: Request, path: str) -> Response:
        candidates = pool.candidates(None)
        if not candidates:
            return JSONResponse({"error": {"message": "regal router: no healthy worker"}}, 503)
        w = min(candidates, key=lambda x: x.inflight)
        headers = {k: v for k, v in request.headers.items() if k not in _DROP_REQUEST_HEADERS}
        try:
            upstream = await client.request(
                request.method, w.url + "/" + path, params=request.query_params,
                headers=headers, content=await request.body(),
            )  # fmt: skip
        except httpx.HTTPError as exc:
            return JSONResponse({"error": {"message": f"regal router: {exc!r}"}}, 502)
        resp_headers = {k: v for k, v in upstream.headers.items() if k not in DROP_RESPONSE_HEADERS}
        resp_headers[WORKER_HEADER] = w.name
        return Response(upstream.content, upstream.status_code, headers=resp_headers)

    async def models(_: Request) -> JSONResponse:
        ids = sorted({m for w in pool.workers.values() if w.healthy for m in w.models})
        data = [{"id": m, "object": "model", "owned_by": "regal"} for m in ids]
        return JSONResponse({"object": "list", "data": data})

    async def state(_: Request) -> JSONResponse:
        out: dict[str, Any] = {
            "policy": policy.name,
            "workers": {n: w.state() for n, w in sorted(pool.workers.items())},
            "retries": stats.retries,
            "no_worker": stats.no_worker,
        }
        if isinstance(policy, CacheAware):
            out["tree_chars"] = dict(policy.tree.sizes)
        return JSONResponse(out)

    async def metrics(_: Request) -> PlainTextResponse:
        return PlainTextResponse(
            render_prometheus(pool, policy, stats), media_type="text/plain; version=0.0.4"
        )

    async def healthz(_: Request) -> PlainTextResponse:
        return PlainTextResponse("ok")

    async def session_usage(request: Request) -> JSONResponse:
        u = usage.get(request.path_params["session"])
        if u is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        return JSONResponse({"session": request.path_params["session"], **u})

    async def readyz(_: Request) -> PlainTextResponse:
        ready = any(w.healthy for w in pool.workers.values())
        return PlainTextResponse("ok" if ready else "no healthy worker", 200 if ready else 503)

    return Starlette(
        routes=[
            Route("/v1/models", models),
            Route("/v1/router", state),
            Route("/v1/sessions/{session}", session_usage, methods=["GET"]),
            Route("/metrics", metrics),
            Route("/healthz", healthz),
            Route("/readyz", readyz),
            Route("/{path:path}", complete, methods=["GET", "POST", "PUT", "DELETE", "PATCH"]),
        ],
        lifespan=lifespan,
    )


async def _relay(
    upstream: httpx.Response, info: LlmInfo, timing: dict[str, float], done
) -> AsyncIterator[bytes]:
    buf = b""
    try:
        async for chunk in upstream.aiter_raw():
            timing.setdefault("first", time.monotonic())
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                record_sse_line(info, line)
            yield chunk
        record_sse_line(info, buf)
    finally:
        await upstream.aclose()
        done()  # also on client disconnect


def render_prometheus(pool: WorkerPool, policy: Policy, stats: RouterStats) -> str:
    lines: list[str] = []

    def metric(name: str, kind: str, help_: str, samples: list[tuple[dict, float]]) -> None:
        lines.append(f"# HELP {name} {help_}")
        lines.append(f"# TYPE {name} {kind}")
        for labels, v in samples:
            lab = ",".join(f'{k}="{x}"' for k, x in labels.items())
            lines.append(f"{name}{{{lab}}} {v}" if lab else f"{name} {v}")

    ws = sorted(pool.workers.values(), key=lambda w: w.name)
    metric("regal_router_worker_healthy", "gauge", "1 if the worker passed its last check.",
           [({"worker": w.name}, int(w.healthy)) for w in ws])  # fmt: skip
    metric("regal_router_inflight", "gauge", "Requests in flight through this router.",
           [({"worker": w.name}, w.inflight) for w in ws])  # fmt: skip
    metric("regal_router_requests_total", "counter", "Routed requests by worker and reason.",
           [({"worker": n, "policy": policy.name, "reason": r}, v)
            for (n, r), v in sorted(stats.requests.items())])  # fmt: skip
    metric("regal_router_errors_total", "counter", "Failed connections and 5xx responses.",
           [({"worker": n}, v) for n, v in sorted(stats.errors.items())])  # fmt: skip
    metric("regal_router_prompt_tokens_total", "counter", "Prompt tokens of routed requests.",
           [({"worker": n}, v) for n, v in sorted(stats.prompt_tokens.items())])  # fmt: skip
    metric("regal_router_cached_tokens_total", "counter",
           "Prompt tokens the worker served from its prefix cache.",
           [({"worker": n}, v) for n, v in sorted(stats.cached_tokens.items())])  # fmt: skip
    metric("regal_router_retries_total", "counter", "Requests retried on another worker.",
           [({}, stats.retries)])  # fmt: skip
    if isinstance(policy, CacheAware):
        metric("regal_router_tree_chars", "gauge", "Prompt characters the router believes "
               "each worker caches.",
               [({"worker": n}, v) for n, v in sorted(policy.tree.sizes.items())])  # fmt: skip
    return "\n".join(lines) + "\n"


def build_policy(args: argparse.Namespace) -> Policy:
    if args.policy == "cache_aware":
        return CacheAware(
            CacheAwareConfig(
                cache_threshold=args.cache_threshold,
                balance_abs=args.balance_abs,
                balance_rel=args.balance_rel,
                max_chars=args.max_tree_chars,
                eviction_interval_s=args.eviction_interval,
            )
        )
    return POLICIES[args.policy]()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", action="append", default=[], help="worker base URL (repeat)")
    ap.add_argument("--discover", action="append", default=[], metavar="dns://HOST:PORT",
                    help="resolve HOST each poll; every address is a worker (repeat)")  # fmt: skip
    ap.add_argument("--policy", choices=sorted(POLICIES), default="cache_aware")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--log", help="decision log (JSONL)")
    ap.add_argument("--poll-interval", type=float, default=1.0, help="seconds between checks")
    d = CacheAwareConfig()
    g = ap.add_argument_group("cache_aware")
    g.add_argument("--cache-threshold", type=float, default=d.cache_threshold)
    g.add_argument("--balance-abs", type=int, default=d.balance_abs)
    g.add_argument("--balance-rel", type=float, default=d.balance_rel)
    g.add_argument("--max-tree-chars", type=int, default=d.max_chars)
    g.add_argument("--eviction-interval", type=float, default=d.eviction_interval_s)
    args = ap.parse_args()
    if not args.worker and not args.discover:
        ap.error("give at least one --worker or --discover")

    policy = build_policy(args)
    pool = WorkerPool(
        static=args.worker,
        dns=[DnsSource.parse(s) for s in args.discover],
        poll_interval_s=args.poll_interval,
        on_forget=policy.forget,
    )
    app = create_app(pool, policy, DecisionLog(args.log))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
