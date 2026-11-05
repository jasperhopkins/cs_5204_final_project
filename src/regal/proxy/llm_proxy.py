"""OpenAI-compatible LLM proxy that timestamps every inference call.

Sits between any agent harness and an inference server (vLLM or a remote API).
Completion endpoints become ``kind="llm"`` StepEvents; every other path is passed
through untouched.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from regal.classify.profile import ProfileStore, llm_key, refine
from regal.classify.rules import predict_llm
from regal.events import LlmInfo, LlmTarget, Phase, StepEvent
from regal.sessions import SESSION_HEADERS, SessionTracker, session_id_from
from regal.sinks import EventSink

COMPLETION_PATHS = frozenset({"v1/chat/completions", "v1/completions"})

# Hop-by-hop headers, plus ones httpx/starlette recompute.
_HOP_HEADERS = frozenset(
    {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "upgrade"}
)
# The session id stays here unless the upstream is REGAL's router (--forward-session).
_DROP_REQUEST_HEADERS = _HOP_HEADERS | set(SESSION_HEADERS)
WORKER_HEADER = "x-regal-worker"  # set by regal-router: the worker that served the call
DROP_RESPONSE_HEADERS = frozenset(
    {"content-length", "connection", "keep-alive", "transfer-encoding", "content-encoding"}
)


@dataclass(slots=True)
class ProxyConfig:
    upstream: str  # e.g. "http://localhost:8000"
    llm_target: LlmTarget = "local"
    node_id: str = "node0"
    # Adds stream_options.include_usage to streaming requests so token counts are
    # recorded. Off by default: it adds a final chunk with empty `choices`, which
    # naive clients may not expect.
    inject_stream_usage: bool = False
    # Pass the session header on to the upstream. On for REGAL's router, which uses it
    # for session affinity and its decision log; off for others (no ids leak to APIs).
    forward_session: bool = False


def create_app(
    config: ProxyConfig,
    sink: EventSink,
    client: httpx.AsyncClient | None = None,
    sessions: SessionTracker | None = None,
    profiles: ProfileStore | None = None,
) -> Starlette:
    sessions = sessions or SessionTracker()
    profiles = profiles or ProfileStore()
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            base_url=config.upstream,
            timeout=httpx.Timeout(connect=10.0, read=None, write=60.0, pool=None),
        )

    def finish(event: StepEvent) -> None:
        ret = event.mark(Phase.RETURN)
        sessions.end_step(event.session_id, ret)
        # Approach C: only completed, successful calls train the duration estimate.
        if event.llm.status_code == 200 and Phase.LAST_BYTE in event.stamps:
            profiles.record(event.profile_key, "llm", event.predicted.regime, event.duration_ms())
        sink.emit(event)

    async def handle(request: Request) -> Response:
        path = request.path_params["path"]
        body = await request.body()
        drop = _HOP_HEADERS if config.forward_session else _DROP_REQUEST_HEADERS
        headers = {k: v for k, v in request.headers.items() if k not in drop}

        if request.method != "POST" or path not in COMPLETION_PATHS:
            return await _passthrough(client, request, path, headers, body)

        session_id = session_id_from(request.headers)
        step_idx, prev_return = sessions.begin_step(session_id)
        event = StepEvent(
            session_id=session_id,
            step_idx=step_idx,
            node_id=config.node_id,
            kind="llm",
            name=path,
            llm_target=config.llm_target,
            prev_return=prev_return,
            llm=LlmInfo(),
        )
        event.mark(Phase.RECV)

        payload = parse_json(body)
        if isinstance(payload, dict):
            event.llm.model = payload.get("model")
            event.llm.stream = bool(payload.get("stream"))
            if event.llm.stream and config.inject_stream_usage:
                opts = dict(payload.get("stream_options") or {})
                opts.setdefault("include_usage", True)
                payload["stream_options"] = opts
                body = json.dumps(payload).encode()
        event.profile_key = llm_key(event.llm.model)
        event.predicted = refine(
            predict_llm(config.llm_target), profiles.predict(event.profile_key, "llm")
        )

        upstream_req = client.build_request(
            "POST", "/" + path, params=request.query_params, headers=headers, content=body
        )
        event.mark(Phase.FORWARD)
        try:
            upstream = await client.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            event.llm.status_code = 502
            return JSONResponse(
                {"error": {"message": f"regal proxy: upstream error: {exc!r}"}},
                status_code=502,
                background=BackgroundTask(finish, event),
            )
        event.llm.status_code = upstream.status_code
        event.llm.worker = upstream.headers.get(WORKER_HEADER)
        resp_headers = {k: v for k, v in upstream.headers.items() if k not in DROP_RESPONSE_HEADERS}

        if event.llm.stream and upstream.status_code == 200:
            return StreamingResponse(
                _relay_sse(upstream, event, finish),
                status_code=upstream.status_code,
                headers=resp_headers,
            )

        first = True
        chunks = []
        try:
            async for chunk in upstream.aiter_bytes():
                if first:
                    event.mark(Phase.FIRST_BYTE)
                    first = False
                chunks.append(chunk)
        finally:
            await upstream.aclose()
        event.mark(Phase.LAST_BYTE)
        content = b"".join(chunks)
        record_completion(event.llm, parse_json(content))
        return Response(
            content,
            status_code=upstream.status_code,
            headers=resp_headers,
            background=BackgroundTask(finish, event),
        )

    @asynccontextmanager
    async def lifespan(app: Starlette):
        yield
        if owns_client:
            await client.aclose()

    methods = ["GET", "POST", "PUT", "DELETE", "PATCH"]
    return Starlette(routes=[Route("/{path:path}", handle, methods=methods)], lifespan=lifespan)


async def _passthrough(
    client: httpx.AsyncClient, request: Request, path: str, headers: dict, body: bytes
) -> Response:
    try:
        upstream = await client.request(
            request.method, "/" + path, params=request.query_params, headers=headers, content=body
        )
    except httpx.HTTPError as exc:
        return JSONResponse({"error": {"message": f"regal proxy: {exc!r}"}}, status_code=502)
    resp_headers = {k: v for k, v in upstream.headers.items() if k not in DROP_RESPONSE_HEADERS}
    return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers)


async def _relay_sse(upstream: httpx.Response, event: StepEvent, finish) -> AsyncIterator[bytes]:
    """Forward SSE bytes unchanged while parsing them for usage and finish_reason."""
    buf = b""
    first = True
    try:
        async for chunk in upstream.aiter_raw():
            if first:
                event.mark(Phase.FIRST_BYTE)
                first = False
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                record_sse_line(event.llm, line)
            yield chunk
        record_sse_line(event.llm, buf)
        event.mark(Phase.LAST_BYTE)
    finally:
        await upstream.aclose()
        # Runs on normal completion and on client disconnect.
        finish(event)


def record_sse_line(info: LlmInfo, line: bytes) -> None:
    line = line.strip()
    if not line.startswith(b"data:"):
        return
    data = line[5:].strip()
    if not data or data == b"[DONE]":
        return
    record_completion(info, parse_json(data))


def record_completion(info: LlmInfo, payload: Any) -> None:
    """Pull token counts, finish_reason, and requested tool names from a response or chunk."""
    if not isinstance(payload, dict):
        return
    usage = payload.get("usage")
    if isinstance(usage, dict):
        info.prompt_tokens = usage.get("prompt_tokens", info.prompt_tokens)
        info.completion_tokens = usage.get("completion_tokens", info.completion_tokens)
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            info.cached_tokens = details["cached_tokens"]
    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason"):
            info.finish_reason = choice["finish_reason"]
        message = choice.get("message") or choice.get("delta") or {}
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name")
            if name:
                info.requested_tools.append(name)


def parse_json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
