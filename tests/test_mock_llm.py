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


def test_bounded_cache_evicts_least_recently_used():
    cache = PrefixCache(capacity_tokens=30)
    a = [{"role": "user", "content": "a" * 40}]  # 14 tokens with overhead
    b = [{"role": "user", "content": "b" * 40}]
    c = [{"role": "user", "content": "c" * 40}]
    cache.lookup_and_insert(a)
    cache.lookup_and_insert(b)
    cache.lookup_and_insert(a)  # a is now the most recent
    cache.lookup_and_insert(c)  # over capacity: b goes
    assert cache.tokens <= 30
    assert cache.lookup_and_insert(a)[1] == 14
    assert cache.lookup_and_insert(b)[1] == 0
    assert 0 < cache.usage() <= 1


async def test_decode_slots_queue_requests_and_metrics_report_them():
    import asyncio

    slow = LatencyModel(ttft_ms=50, prefill_ms_per_1k=0, tpot_ms=0)
    app = create_app(SCRIPT, slow, cache_tokens=10_000, max_num_seqs=1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://m") as c:
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        reqs = [asyncio.create_task(c.post("/v1/chat/completions", json=body)) for _ in range(3)]
        await asyncio.sleep(0.02)
        metrics = (await c.get("/metrics")).text
        assert 'vllm:num_requests_running{model_name="mock/test"} 1' in metrics
        assert 'vllm:num_requests_waiting{model_name="mock/test"} 2' in metrics
        t0 = asyncio.get_running_loop().time()
        await asyncio.gather(*reqs)
        assert asyncio.get_running_loop().time() - t0 >= 0.09  # served one at a time
        from regal.node.vllm_metrics import parse_prometheus, snapshot_from

        snap = snapshot_from(parse_prometheus((await c.get("/metrics")).text))
        assert (snap.running, snap.waiting) == (0, 0)
        assert snap.prefix_hits > 0 and snap.prefix_queries > snap.prefix_hits
        assert 0 < snap.kv_cache_usage < 1


async def test_engine_mode_burns_host_cpu_per_step_and_reports_it():
    engine = LatencyModel(ttft_ms=1, prefill_ms_per_1k=0, tpot_ms=1, host_cpu_ms=2)
    app = create_app(SCRIPT, engine)
    msgs = [{"role": "user", "content": "task"}]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://mock"
    ) as c:
        plain = (await c.post("/v1/chat/completions", json={"messages": msgs})).json()
        assert "```mswea_bash_command\nls\n```" in plain["choices"][0]["message"]["content"]
        r = await c.post("/v1/chat/completions",
                         json={"messages": msgs, "stream": True,
                               "stream_options": {"include_usage": True}})  # fmt: skip
        chunks = [json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")]
        text = "".join(ch["choices"][0]["delta"].get("content", "")
                       for ch in chunks if ch["choices"])  # fmt: skip
        assert text == plain["choices"][0]["message"]["content"]
        metrics = (await c.get("/metrics")).text
    values = dict(line.rsplit(" ", 1) for line in metrics.splitlines() if line.startswith("regal:"))
    tokens = plain["usage"]["completion_tokens"]
    # One step per token plus a prefill step, for each of the two requests (they may batch).
    assert float(values["regal:engine_steps_total"]) >= tokens + 1
    assert float(values["regal:engine_host_cpu_seconds_total"]) >= 0.002 * (tokens + 1) * 0.9
    assert float(values["regal:engine_host_stretch"]) >= 1.0
    assert float(values["regal:engine_busy_seconds_total"]) > 0
