import json

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from regal.events import Phase, Regime, StepEvent
from regal.proxy.llm_proxy import ProxyConfig, create_app
from regal.sinks import MemorySink

ORDER = [Phase.RECV, Phase.FORWARD, Phase.FIRST_BYTE, Phase.LAST_BYTE, Phase.RETURN]

COMPLETION = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "tool_calls": [{"id": "1", "function": {"name": "run_tests", "arguments": "{}"}}],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {
        "prompt_tokens": 120,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 64},
    },
}

SSE_CHUNKS = [
    {"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]},
    {"choices": [{"delta": {"content": "hi"}, "finish_reason": None}]},
    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
]


def make_upstream(seen: list[dict]) -> Starlette:
    async def chat(request: Request):
        body = await request.json()
        seen.append({"body": body, "headers": dict(request.headers)})
        if body.get("stream"):

            async def gen():
                for chunk in SSE_CHUNKS:
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")
        return JSONResponse(COMPLETION)

    async def models(request: Request):
        return JSONResponse({"data": [{"id": "test-model"}]})

    return Starlette(
        routes=[Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/models", models)]
    )


@pytest.fixture
def setup():
    seen: list[dict] = []
    sink = MemorySink()
    upstream = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=make_upstream(seen)), base_url="http://vllm"
    )
    app = create_app(ProxyConfig(upstream="http://vllm", inject_stream_usage=True), sink, upstream)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    return client, sink, seen


def assert_ordered(event: StepEvent) -> None:
    monos = [event.stamps[p].mono_ns for p in ORDER]
    assert monos == sorted(monos)


async def test_non_streaming_records_timestamps_and_usage(setup):
    client, sink, seen = setup
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "m", "messages": []},
        headers={"x-regal-session": "s1"},
    )
    assert r.status_code == 200
    assert r.json() == COMPLETION
    assert "x-regal-session" not in seen[0]["headers"]

    (ev,) = sink.events
    assert (ev.session_id, ev.step_idx, ev.kind, ev.llm_target) == ("s1", 0, "llm", "local")
    assert ev.predicted.regime == Regime.GPU_INFER
    assert_ordered(ev)
    assert ev.llm.model == "m"
    assert ev.llm.status_code == 200
    assert (ev.llm.prompt_tokens, ev.llm.cached_tokens, ev.llm.completion_tokens) == (120, 64, 7)
    assert ev.llm.finish_reason == "tool_calls"
    assert ev.llm.requested_tools == ["run_tests"]
    assert ev.prev_return is None


async def test_streaming_relays_bytes_and_parses_sse(setup):
    client, sink, seen = setup
    r = await client.post(
        "/v1/chat/completions", json={"model": "m", "stream": True, "messages": []}
    )
    assert r.status_code == 200
    assert r.text.endswith("data: [DONE]\n\n")
    assert seen[0]["body"]["stream_options"] == {"include_usage": True}

    (ev,) = sink.events
    assert ev.session_id == "anon"
    assert ev.llm.stream
    assert_ordered(ev)
    assert ev.llm.finish_reason == "stop"
    assert (ev.llm.prompt_tokens, ev.llm.completion_tokens) == (10, 2)


async def test_session_steps_and_gap(setup):
    client, sink, _ = setup
    for _ in range(3):
        await client.post(
            "/v1/chat/completions", json={"messages": []}, headers={"x-regal-session": "s"}
        )
    assert [e.step_idx for e in sink.events] == [0, 1, 2]
    second = sink.events[1]
    assert second.prev_return == sink.events[0].stamps[Phase.RETURN]
    assert second.gap_ms() >= 0


async def test_non_completion_paths_pass_through(setup):
    client, sink, _ = setup
    r = await client.get("/v1/models")
    assert r.json()["data"][0]["id"] == "test-model"
    assert sink.events == []


async def test_upstream_down_returns_502_and_emits_event():
    sink = MemorySink()

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(refuse), base_url="http://vllm")
    app = create_app(ProxyConfig(upstream="http://vllm", llm_target="remote"), sink, upstream)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    r = await client.post("/v1/chat/completions", json={"messages": []})
    assert r.status_code == 502
    (ev,) = sink.events
    assert ev.llm.status_code == 502
    assert ev.predicted.regime == Regime.IO_TOOL
    assert Phase.RETURN in ev.stamps


def test_event_json_roundtrip():
    ev = StepEvent(session_id="s", step_idx=0, node_id="n", kind="tool", name="grep")
    ev.mark(Phase.RECV)
    ev.mark(Phase.RETURN)
    back = StepEvent.from_dict(json.loads(json.dumps(ev.to_dict())))
    assert back == ev
    assert back.duration_ms() >= 0
