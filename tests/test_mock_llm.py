import json

import httpx

from regal.harness.mock_llm import LatencyModel, PrefixCache, create_app

SCRIPT = {
    "model": "mock/test",
    "replies": [
        {"thought": "look", "command": "ls", "expect": "IO_TOOL"},
        {"thought": "done", "command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"},
    ],
}
FAST = LatencyModel(ttft_ms=1, prefill_ms_per_1k=0, tpot_ms=0.1)


def client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(SCRIPT, FAST)), base_url="http://mock"
    )


async def test_replies_follow_the_conversation():
    msgs = [{"role": "system", "content": "s" * 400}, {"role": "user", "content": "task"}]
    async with client() as c:
        assert (await c.get("/v1/models")).json()["data"][0]["id"] == "mock/test"
        r1 = (await c.post("/v1/chat/completions", json={"messages": msgs})).json()
        text = r1["choices"][0]["message"]["content"]
        assert "```mswea_bash_command\nls\n```" in text
        assert r1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "out"}]
        r2 = (await c.post("/v1/chat/completions", json={"messages": msgs})).json()
        assert "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in r2["choices"][0]["message"]["content"]
        # The first two messages were seen before: the prefix is cached.
        assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] == r1["usage"]["prompt_tokens"]
        # Past the end of the script, the last reply repeats.
        msgs += [{"role": "assistant", "content": "x"}] * 3
        r3 = (await c.post("/v1/chat/completions", json={"messages": msgs})).json()
        assert "COMPLETE" in r3["choices"][0]["message"]["content"]


async def test_streaming_with_usage():
    body = {
        "messages": [{"role": "user", "content": "go"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with client() as c:
        r = await c.post("/v1/chat/completions", json=body)
    data = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert data[-1] == "[DONE]"
    chunks = [json.loads(d) for d in data[:-1]]
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks if ch["choices"])
    assert "```mswea_bash_command\nls\n```" in text
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] > 0


def test_prefix_cache_requires_a_matching_prefix():
    cache = PrefixCache()
    a = [{"role": "user", "content": "a" * 40}]
    total, cached = cache.lookup_and_insert(a)
    assert cached == 0
    assert cache.lookup_and_insert(a) == (total, total)
    # Same second message after a different first message: no hit.
    assert cache.lookup_and_insert([{"role": "user", "content": "b"}] + a)[1] == 0
